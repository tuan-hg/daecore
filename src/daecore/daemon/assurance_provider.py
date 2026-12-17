"""Feature-owned providers for daemon and transport continuity."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.assurance.campaign import SubjectWatch
from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import validate_opaque_ref
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.observability.rotate import decode_line, read_rotated_lines
from daecore.time_utils import parse_time, utc_now

_EVENT_LOG = "mcp_events.jsonl"
_EVENT_TAIL_LIMIT = 4_096
# A daemon that is warming models or finishing other work can take seconds to
# answer even its health route, so the authenticated read waits this long
# before the probe judges the service.
_HEALTH_READ_SECONDS = 5.0
# The public tier computes no private diagnostics, so a short read of it tells
# a busy daemon from one that does not answer at all.
_PUBLIC_HEALTH_SECONDS = 1.0
_KINDS = frozenset({
    "mcp_continuity.detached",
    "mcp_continuity.outage",
    "mcp_continuity.planned",
    "mcp_continuity.recovered",
})
_BASE_FIELDS = frozenset({"timestamp", "kind", "level", "correlation_id"})
# Each way the home fails control-write custody, as its own Doctor finding.
_HOME_REFUSALS = {
    "write": "home_unsafe",
    "owner": "home_foreign_owner",
    "linked": "home_linked",
    "ancestor": "home_ancestor_unsafe",
    "unopenable": "home_unopenable",
}


@dataclass(frozen=True, slots=True)
class ServiceProbe:
    """One bounded reading of the running service."""

    listening: bool
    health_valid: bool = False
    pidfile_valid: bool = False
    version_current: bool = True
    # The pidfile published a secret but the listener did not prove it, so
    # only the public health tier could be read: its private blocks are
    # unknown, not clean.
    credential_unproven: bool = False
    # The authenticated tier did not answer in time, but the public tier
    # answered with this daemon's identity: the service is alive and busy,
    # so a restart is not the remedy.
    busy: bool = False
    # The health document of a service that answered as this installation.
    report: Mapping[str, Any] | None = None

    @property
    def readable(self) -> bool:
        """Whether the report's private blocks were read: authenticated, not the public tier alone."""
        return self.report is not None and not self.credential_unproven


@dataclass(frozen=True, slots=True)
class BackgroundStateInspection:
    """Durable background state: the scheduler's tasks and live updates' saved pauses."""

    scheduler_tasks: int = 0
    failed_tasks: int = 0
    task_faults: int = 0
    paused_scopes: int = 0
    pause_faults: int = 0


def _task_state(home: Path) -> BackgroundStateInspection:
    from daecore.daemon.scheduler import read_status

    scheduler = read_status(home / 'scheduler_state.json')
    return BackgroundStateInspection(
        scheduler_tasks=scheduler['tasks'] or 0,
        failed_tasks=len(scheduler['failed_tasks']),
        task_faults=int(scheduler['error'] is not None),
    )


def inspect_background_state(home: Path | str) -> BackgroundStateInspection:
    """Validate durable watcher and scheduler state without repairing either."""
    from daecore.corpus_pause import inspect_pause_file

    root = Path(home)
    faults = 0
    paused = 0
    try:
        # Serving's own reader, so Doctor faults exactly the state serving cannot read.
        paused = inspect_pause_file(root / "watcher-state.json")
    except (OSError, ValueError):
        faults += 1
    return replace(_task_state(root), paused_scopes=paused, pause_faults=faults)


def _live_update_faults(payload: object) -> int:
    if not isinstance(payload, dict):
        return 1
    faults = 0
    for key in ("corpus", "native_memory"):
        section = payload.get(key)
        if not isinstance(section, dict):
            faults += 1
            continue
        requested = section.get("requested_watch_count")
        watched = section.get("watch_count")
        if not isinstance(requested, int) or not isinstance(watched, int):
            faults += 1
            continue
        if watched < requested:
            faults += 1
        if section.get("state") in {"paused", "policy_error"}:
            faults += 1
        blocked = section.get("blocked_scopes", 0)
        depth = section.get("queue_depth", 0)
        inflight = section.get("inflight", 0)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (blocked, depth, inflight)
        ):
            faults += 1
            continue
        if blocked > 0:
            faults += 1
        pending = depth + inflight
        if pending and section.get("worker_running") is not True:
            faults += 1
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("valid") is not True:
        faults += 1
    return faults


def _native_sync_failures(live_updates: object) -> tuple[tuple[str, ...], int] | None:
    """What the running service's latest agent memory sync could not import, from the health ``live_updates``:
    the failures shown and how many there are. No agent memory block means none; one without a readable failure
    list is ``None``."""
    native = live_updates.get("native_memory") if isinstance(live_updates, Mapping) else None
    if not isinstance(native, Mapping):
        return (), 0
    failures, count = native.get("failures"), native.get("failure_count")
    if (not isinstance(failures, list) or not all(isinstance(item, str) for item in failures)
            or type(count) is not int or count < len(failures)):
        return None
    return tuple(failures), count


def _native_items_skipped(live_updates: object) -> tuple[tuple[str, ...], int]:
    """The agent memory files the running service skipped until they change, from the health ``live_updates``:
    those shown, each naming its file and why, and how many there are."""
    native = live_updates.get("native_memory") if isinstance(live_updates, Mapping) else None
    count = native.get("skipped_count") if isinstance(native, Mapping) else None
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        return (), 0
    shown = native.get("skipped")
    return tuple(item for item in shown if isinstance(item, str)) if isinstance(shown, list) else (), count


def _read_health(
    host: str,
    port: int,
    headers: Mapping[str, str],
    *,
    timeout: float,
    certificate: str,
) -> tuple[object, bool]:
    """Read one health document as ``(payload, timed_out)``.

    The payload is ``None`` when the read fails; ``timed_out`` separates a
    listener that did not answer in time from one that answered badly.
    """
    from urllib.error import URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen
    from daecore.relay_support.protocol import HEALTH_ROUTE, http_url

    request = Request(http_url(host, port, HEALTH_ROUTE), headers=dict(headers))
    try:
        with urlopen(request, timeout=timeout, certificate=certificate) as response:
            return json.loads(response.read(65_536).decode("utf-8")), False
    except TimeoutError:
        return None, True
    except URLError as exc:
        return None, isinstance(exc.reason, TimeoutError)
    except (OSError, UnicodeError, ValueError):
        return None, False


def _unanswered_probe(host: str, port: int, record, certificate: str) -> ServiceProbe:
    """Classify a listener whose authenticated tier did not answer in time."""
    from daecore.relay_support.identity import health_identifies_daecore

    payload, _timed_out = _read_health(host, port, {}, timeout=_PUBLIC_HEALTH_SECONDS, certificate=certificate)
    busy = (
        isinstance(payload, dict)
        and health_identifies_daecore(payload)
        and record is not None
        and payload.get('pid') == record.pid
    )
    return ServiceProbe(listening=True, busy=busy)


def _valid_pidfile(path: Path) -> bool:
    from daecore.daemon.pidfile import read_pidfile

    record = read_pidfile(path)
    if record is None or record.pid is None or record.pid <= 0:
        return False
    if record.kind != 'current':
        # A promotion-handoff reader may replace a legacy daemon, but a
        # current background-service observation must not call that
        # transitional identity healthy.
        return False
    return (
        record.complete_current_identity
        and record.state != 'shutdown-incomplete'
    )


def probe_local_service(home: Path) -> ServiceProbe:
    """Read the running service through its authenticated health, as one bounded probe."""
    from daecore import __version__
    from daecore.relay_support.identity import (
        credential_header_detail,
        health_identifies_daecore,
    )
    from daecore.relay_support.protocol import TICKET_TIMED_OUT, TICKET_UNREACHABLE

    host = '127.0.0.1'
    record = None
    certificate = ''
    try:
        raw_port = os.environ.get("DAECORE_DAEMON_PORT", "").strip()
        port = int(raw_port) if raw_port else _settings_port(home)
    except (OSError, ValueError):
        port = 7424
    try:
        from daecore.daemon.pidfile import read_pidfile

        record = read_pidfile(home / 'daemon.pid')
        if (
            record is not None
            and record.complete_current_identity
            and record.state != 'shutdown-incomplete'
        ):
            candidate = str(record.fields['host']).strip().strip('[]')
            try:
                local = ipaddress.ip_address(candidate).is_loopback
            except ValueError:
                local = candidate.casefold() == 'localhost'
            if local:
                host = candidate
                port = int(record.fields['port'])
                certificate = record.fields.get('tls_certificate', '')
    except (KeyError, OSError, TypeError, ValueError):
        pass
    try:
        with socket.create_connection((host, port), timeout=0.2):
            pass
    except OSError:
        return ServiceProbe(listening=False)

    # The pidfile's attach secret unlocks the authenticated health tier,
    # where the transport refusal tallies and the posture report live. A
    # listener that fails the challenge is probed on its public tier only
    # and the probe says so, because the blocks it could not read are
    # unknown rather than clean.
    token = record.fields.get("attach_token") if record is not None else None
    headers: dict[str, str] = {}
    credential_unproven = False
    if isinstance(token, str) and token:
        minted, reason = credential_header_detail(
            host, port, token, timeout=_HEALTH_READ_SECONDS, certificate=certificate,
        )
        if minted is not None:
            headers = minted
        elif reason in (TICKET_TIMED_OUT, TICKET_UNREACHABLE):
            # No answer to the challenge is the same question as no answer
            # to the health read: busy or not answering at all.
            return _unanswered_probe(host, port, record, certificate)
        else:
            credential_unproven = True
    payload, timed_out = _read_health(host, port, headers, timeout=_HEALTH_READ_SECONDS, certificate=certificate)
    if payload is None:
        if timed_out:
            return _unanswered_probe(host, port, record, certificate)
        return ServiceProbe(listening=True)
    health_valid = health_identifies_daecore(
        payload if isinstance(payload, dict) else None
    )
    pidfile_valid = _valid_pidfile(home / "daemon.pid")
    if health_valid and pidfile_valid and record is not None:
        health_valid = payload.get('pid') == record.pid
    return ServiceProbe(
        listening=True,
        health_valid=health_valid,
        pidfile_valid=pidfile_valid,
        version_current=(
            not health_valid or str(payload.get("version")) == str(__version__)
        ),
        credential_unproven=credential_unproven,
        report=payload if health_valid else None,
    )


class ServiceReading:
    """One reading of the running service, shared by the checks that judge it.

    Those checks run back to back in a Doctor run and a monitor pass, so a
    reading that finished moments ago is reused instead of repeating the
    authenticated health read for each check. The window starts when the
    reading finishes: a busy service can take several seconds to answer,
    and a window from its start would have each check wait out its own read.
    """

    # Longer than the monitor's wait between passes, so the checks a slow
    # reading pushed into the next pass still share it.
    REUSE_SECONDS = 10.0

    def __init__(
        self,
        home: Path,
        *,
        probe: Callable[[], ServiceProbe] | None = None,
        clock=time.monotonic,
    ) -> None:
        self._probe = probe or (lambda: probe_local_service(Path(home)))
        self._clock = clock
        self._lock = threading.Lock()
        self._taken: tuple[float, ServiceProbe | Exception] | None = None

    def __call__(self) -> ServiceProbe:
        with self._lock:
            if self._taken is None or self._clock() - self._taken[0] >= self.REUSE_SECONDS:
                outcome: ServiceProbe | Exception
                try:
                    outcome = self._probe()
                except Exception as exc:  # noqa: BLE001 - each check reading the service judges the failure
                    outcome = exc
                self._taken = (self._clock(), outcome)
            outcome = self._taken[1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _result(provider_id: str, clock, verdict: ObservationVerdict, reason: str,
            counts: Mapping[str, int], details: tuple[str, ...] = ()) -> ProviderResult:
    return ProviderResult(
        verdict,
        digest_evidence(provider_id, verdict, reason, counts),
        reason_code=reason,
        counts=counts,
        observed_at=clock(),
        # Which items, for the reader; the counts are the health facts.
        details=tuple(row[:512] for row in details[:20] if row.isprintable()),
    )


class BackgroundServicesProvider:
    """Whether the running Daecore answers as this installation's current service."""

    provider_id = "background.services.provider"
    provider_version = "5"

    def __init__(
        self,
        home: Path,
        *,
        reading: Callable[[], ServiceProbe] | None = None,
        startup_blocked: Callable[[], bool] | None = None,
        clock=utc_now,
    ) -> None:
        self._reading = reading or ServiceReading(home)
        if startup_blocked is None:
            from daecore.daemon.uninstall_transaction import (
                uninstall_blocks_startup as startup_blocked,
            )
        self._startup_blocked = startup_blocked
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("background provider received the wrong health contract")
        try:
            probe = self._reading()
        except Exception:  # noqa: BLE001 - service transport is health evidence
            return self._result(ObservationVerdict.WARN, "service_probe_failed", ServiceProbe(listening=False))
        if not probe.listening and self._startup_blocked():
            # Attention, never a failure: a reinstall runs Doctor while its block still stands.
            return self._result(ObservationVerdict.WARN, "service_start_blocked", probe)
        return self._result(*self._judge(probe), probe)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self.observe(health)

    @staticmethod
    def _judge(probe: ServiceProbe) -> tuple[ObservationVerdict, str]:
        if not probe.listening:
            return ObservationVerdict.PASS, "service_on_demand"
        if not probe.health_valid:
            return ObservationVerdict.WARN, "service_busy" if probe.busy else "service_unresponsive"
        if not probe.version_current:
            return ObservationVerdict.FAIL, "service_runtime_stale"
        if not probe.pidfile_valid:
            return ObservationVerdict.WARN, "service_identity_missing"
        if probe.credential_unproven:
            return ObservationVerdict.WARN, "transport_credential_unproven"
        return ObservationVerdict.PASS, "service_continuity_verified"

    def _result(self, verdict: ObservationVerdict, reason: str, probe: ServiceProbe) -> ProviderResult:
        counts = {"listeners": int(probe.listening), "responsive_services": int(probe.health_valid)}
        return _result(self.provider_id, self._clock, verdict, reason, counts)


class _ServiceCheck:
    """A check that judges one block of the running service's health report.

    With no service running there is nothing live at fault. While it is busy
    or answers only in part, the block is not checked: attention, never a
    pass and never a failed diagnosis.
    """

    provider_id: str
    provider_version: str
    block: str

    def __init__(
        self,
        home: Path,
        *,
        reading: Callable[[], ServiceProbe] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._reading = reading or ServiceReading(self._home)
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        return self._observe(health, campaign=False)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self._observe(health, campaign=True)

    def _observe(self, health: HealthContract, *, campaign: bool) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError(f"{self.provider_id} received the wrong health contract")
        try:
            probe = self._reading()
        except Exception:  # noqa: BLE001 - an unreadable service leaves this block unknown
            return self._result(ObservationVerdict.WARN, "service_not_checked", {})
        if not probe.listening:
            return self._offline(campaign=campaign)
        if not probe.readable:
            return self._result(ObservationVerdict.WARN, "service_not_checked", {})
        if self.block not in probe.report:
            return self._absent()
        block = probe.report[self.block]
        if not isinstance(block, Mapping):
            # A block the service could not build reads as not checked, never as clean.
            return self._result(ObservationVerdict.WARN, "service_not_checked", {})
        return self._judge(block, campaign=campaign)

    def _offline(self, *, campaign: bool) -> ProviderResult:
        return self._result(ObservationVerdict.PASS, "service_on_demand", {})

    def _absent(self) -> ProviderResult:
        """A full report without this block: an older or partial service."""
        return self._result(ObservationVerdict.WARN, "service_not_checked", {})

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        raise NotImplementedError

    def _result(self, verdict: ObservationVerdict, reason: str, counts: Mapping[str, int],
                details: tuple[str, ...] = ()) -> ProviderResult:
        return _result(self.provider_id, self._clock, verdict, reason, counts, details)


class RunningModelsProvider(_ServiceCheck):
    """The running service's models, as its health reports them now."""

    provider_id = "background.models.provider"
    provider_version = "2"
    block = "models"

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        from daecore.daemon.status import not_serving_models

        rows = not_serving_models(dict(block))
        counts = {"models_not_serving": len(rows)}
        if rows:
            return self._result(ObservationVerdict.WARN, "service_models_not_serving", counts, rows)
        return self._result(ObservationVerdict.PASS, "service_models_serving", counts)


# Each private file the posture governs, as a person would name it.
_PRIVATE_FILES = {"home": "Daecore folder", "relay": "relay folder", "pidfile": "daemon.pid"}


class FolderPrivacyProvider(_ServiceCheck):
    """Who else can open Daecore's private files.

    A running service's own judgment is read, with the agent-app sandboxes it
    has already planned; with no service running, Doctor makes the same
    judgment itself through ``inspect``.
    """

    provider_id = "background.privacy.provider"
    provider_version = "1"
    block = "posture"

    def __init__(
        self,
        home: Path,
        *,
        inspect: Callable[[], Any],
        reading: Callable[[], ServiceProbe] | None = None,
        clock=utc_now,
    ) -> None:
        super().__init__(home, reading=reading, clock=clock)
        self._inspect = inspect

    def _offline(self, *, campaign: bool) -> ProviderResult:
        try:
            report = self._inspect().as_dict()
        except Exception as exc:  # noqa: BLE001 - an uninspectable posture is not proven private
            report = {"error": exception_text.error_kind(exc)}
        return self._judge(report, campaign=campaign)

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        items = block.get("items")
        if not isinstance(items, list):
            # A posture the service or Doctor could not inspect is not proven private.
            return self._result(ObservationVerdict.WARN, "home_posture_unverified",
                                {"posture_exposed": 0, "posture_unverified": 1})
        flagged = {state: [item for item in items if isinstance(item, Mapping) and item.get("state") == state]
                   for state in ("exposed", "unverified")}
        counts = {"posture_exposed": len(flagged["exposed"]), "posture_unverified": len(flagged["unverified"])}
        details = tuple(
            f"{_PRIVATE_FILES.get(str(item.get('label')), str(item.get('label')))}: "
            f"{item.get('detail') or item.get('state')}"
            for item in (*flagged["exposed"], *flagged["unverified"])
        )
        if flagged["exposed"]:
            return self._result(ObservationVerdict.WARN, "home_posture_exposed", counts, details)
        if flagged["unverified"]:
            return self._result(ObservationVerdict.WARN, "home_posture_unverified", counts, details)
        return self._result(ObservationVerdict.PASS, "home_posture_private", counts)


class LiveUpdatesProvider(_ServiceCheck):
    """Whether file changes keep reaching search.

    The monitor reads the running service's live updates; Doctor also
    validates the saved pauses serving reads.
    """

    provider_id = "background.live-updates.provider"
    provider_version = "1"
    block = "live_updates"

    def __init__(
        self,
        home: Path,
        *,
        pauses: Callable[[], BackgroundStateInspection] | None = None,
        reading: Callable[[], ServiceProbe] | None = None,
        clock=utc_now,
    ) -> None:
        super().__init__(home, reading=reading, clock=clock)
        self._pauses = pauses or (lambda: inspect_background_state(self._home))

    def _offline(self, *, campaign: bool) -> ProviderResult:
        return self._with_pauses(0, campaign=campaign)

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        return self._with_pauses(_live_update_faults(dict(block)), campaign=campaign)

    def _with_pauses(self, faults: int, *, campaign: bool) -> ProviderResult:
        paused = pause_faults = 0
        if campaign:
            try:
                state = self._pauses()
            except Exception:  # noqa: BLE001 - an unreadable pause record is this check's failure
                return self._result(ObservationVerdict.FAIL, "live_updates_state_invalid", {"pause_faults": 1})
            paused, pause_faults = state.paused_scopes, state.pause_faults
        counts = {"live_update_faults": faults, "paused_scopes": paused, "pause_faults": pause_faults}
        if pause_faults:
            return self._result(ObservationVerdict.FAIL, "live_updates_state_invalid", counts)
        if faults or paused:
            return self._result(ObservationVerdict.WARN, "live_updates_degraded", counts)
        return self._result(ObservationVerdict.PASS, "live_updates_current", counts)


class LabelingProvider(_ServiceCheck):
    """Background labeling of saved text; not applicable without the classifier."""

    provider_id = "background.labeling.provider"
    provider_version = "1"
    block = "labeling"

    def __init__(
        self,
        home: Path,
        *,
        reading: Callable[[], ServiceProbe] | None = None,
        clock=utc_now,
    ) -> None:
        super().__init__(home, reading=reading, clock=clock)
        # Installing or removing the classifier is re-checked on the next pass.
        self._watch = SubjectWatch(clock)
        self.evidence_changed_at = self._watch.evidence_changed_at

    def observe(self, health: HealthContract) -> ProviderResult:
        self._watch.look((self._home / "classifier-installation.json",))
        return super().observe(health)

    def _observe(self, health: HealthContract, *, campaign: bool) -> ProviderResult:
        from daecore.classifier.installation import ClassifierInstallationError, installed

        if health.provider_id != self.provider_id:
            raise ValueError(f"{self.provider_id} received the wrong health contract")
        try:
            present = installed(self._home)
        except (OSError, ClassifierInstallationError):
            # A damaged record is not proof the classifier is absent: labeling's own state decides.
            present = True
        if not present:
            return self._result(ObservationVerdict.NOT_APPLICABLE, "labeling_not_installed", {})
        return super()._observe(health, campaign=campaign)

    def _absent(self) -> ProviderResult:
        # The labeler starts with the memory store, so a service that has not
        # prepared it yet reports no labeling: nothing is owed or failing.
        return self._result(ObservationVerdict.PASS, "labeling_not_started", {})

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        owed = block.get("owed") if isinstance(block.get("owed"), Mapping) else {}
        counts = {f"labeling_{key}": value for key in ("inputs", "retrying")
                  if type(value := owed.get(key)) is int}
        if block.get("state") in {"failed", "unavailable"} or counts.get("labeling_retrying", 0):
            return self._result(ObservationVerdict.WARN, "labeling_incomplete", counts)
        return self._result(ObservationVerdict.PASS, "labeling_current", counts)


class SearchTimeoutsProvider(_ServiceCheck):
    """Searches, by agents or the search command, that keep running out of time in the running service."""

    provider_id = "background.search-timeouts.provider"
    provider_version = "1"
    block = "search_timeouts"

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        from daecore.observability.rolling import describe_search_timeouts, search_timeouts_block

        window = search_timeouts_block(block)
        if window is None:
            return self._result(ObservationVerdict.WARN, "service_not_checked", {})
        counts = {"search_timeouts": window["count"]}
        if window["repeating"]:
            return self._result(ObservationVerdict.WARN, "search_timeouts_repeating", counts,
                                (describe_search_timeouts(window),))
        return self._result(ObservationVerdict.PASS, "searches_answering", counts)


class MemoryImportsProvider(_ServiceCheck):
    """What the running service's agent memory sync could not import, and files it skipped until they change."""

    provider_id = "background.memory-imports.provider"
    # 3: the skipped count covers every file skipped until it changes, not only one too large.
    provider_version = "3"
    block = "live_updates"

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        skipped_shown, skipped = _native_items_skipped(block)
        failures = _native_sync_failures(block)
        if failures is None:
            # A service that reports its agent memory sync but not what failed has not been checked for it.
            return self._result(ObservationVerdict.WARN, "service_not_checked", {})
        shown, count = failures
        counts = {"native_items_skipped": skipped, "native_sync_failures": count}
        if count:
            return self._result(ObservationVerdict.WARN, "native_memory_sync_failed", counts, shown)
        if skipped:
            return self._result(ObservationVerdict.WARN, "native_memory_items_skipped", counts, skipped_shown)
        return self._result(ObservationVerdict.PASS, "memory_imports_current", counts)


class BackgroundTasksProvider:
    """Scheduled maintenance tasks, from the scheduler's saved state; no running service needed."""

    provider_id = "background.tasks.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        inspect: Callable[[], BackgroundStateInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._inspect = inspect or (lambda: _task_state(self._home))
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("background tasks provider received the wrong health contract")
        try:
            state = self._inspect()
        except Exception:  # noqa: BLE001 - unreadable state is this check's failure
            return _result(self.provider_id, self._clock, ObservationVerdict.FAIL, "background_state_unavailable",
                           {"task_faults": 1})
        counts = {"scheduler_tasks": state.scheduler_tasks, "failed_tasks": state.failed_tasks,
                  "task_faults": state.task_faults}
        if state.task_faults:
            verdict, reason = ObservationVerdict.FAIL, "background_state_invalid"
        elif state.failed_tasks:
            verdict, reason = ObservationVerdict.WARN, "background_tasks_failed"
        else:
            verdict, reason = ObservationVerdict.PASS, "background_tasks_current"
        return _result(self.provider_id, self._clock, verdict, reason, counts)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self.observe(health)


class ContinuityEvidenceError(ValueError):
    """The persisted continuity stream cannot support a health claim."""


class McpContinuityProvider:
    """Project raw proxy lifecycle facts into content-free shadow evidence."""

    provider_id = "background.mcp-continuity.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        event_source: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._event_source = event_source or self._read_events
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("continuity provider received the wrong health contract")
        try:
            counts = self._summarize(tuple(self._event_source()))
        except ContinuityEvidenceError:
            return self._result(
                ObservationVerdict.FAIL,
                "continuity_evidence_invalid",
                {"invalid_records": 1},
            )
        except (OSError, TimeoutError, UnicodeError):
            return self._result(
                ObservationVerdict.FAIL,
                "continuity_evidence_unavailable",
                {"unavailable_sources": 1},
            )

        if counts["pending_episodes"]:
            reason = "continuity_shadow_pending"
        elif counts["continuity_events"]:
            reason = "continuity_correlated"
        else:
            reason = "continuity_idle"
        # Pending episodes remain measurement-only until a separately governed
        # false-positive review authorizes an enforcement policy.
        return self._result(ObservationVerdict.PASS, reason, counts)

    def _read_events(self) -> tuple[Mapping[str, Any], ...]:
        rows: list[Mapping[str, Any]] = []
        for _path, _line_number, line in read_rotated_lines(
            self._home / _EVENT_LOG,
            tail=_EVENT_TAIL_LIMIT,
            errors="strict",
        ):
            try:
                row = decode_line(line)
            except ValueError as exc:
                raise ContinuityEvidenceError("continuity log contains invalid JSON") from exc
            if not isinstance(row, dict):
                raise ContinuityEvidenceError("continuity log row must be an object")
            rows.append(row)
        return tuple(rows)

    @staticmethod
    def _summarize(rows: tuple[Mapping[str, Any], ...]) -> dict[str, int]:
        detached_sessions = 0
        raw_close_events = 0
        planned: dict[str, str] = {}
        outages: set[str] = set()
        recovered: set[str] = set()
        abandoned: set[str] = set()

        for row in rows:
            if not isinstance(row, Mapping):
                raise ContinuityEvidenceError("continuity source row must be a mapping")
            kind = row.get("kind")
            if kind not in _KINDS:
                continue
            if parse_time(row.get("timestamp")) is None or row.get("level") != "info":
                raise ContinuityEvidenceError("continuity source has an invalid event base")

            allowed = set(_BASE_FIELDS)
            if kind in {"mcp_continuity.outage", "mcp_continuity.planned"}:
                allowed.add("reason")
            if kind == "mcp_continuity.planned":
                allowed.add("maintenance_correlation_id")
            if set(row) - allowed:
                raise ContinuityEvidenceError("continuity event contains undeclared evidence")

            correlation = row.get("correlation_id")
            if kind == "mcp_continuity.detached":
                detached_sessions += 1
                if correlation is not None:
                    abandoned.add(_identity(correlation, "continuity correlation"))
                continue

            episode_id = _identity(correlation, "continuity correlation")
            if kind == "mcp_continuity.recovered":
                recovered.add(episode_id)
                continue

            reason = row.get("reason")
            if not isinstance(reason, str) or not reason:
                raise ContinuityEvidenceError("continuity close is missing its reason")
            raw_close_events += 1
            if kind == "mcp_continuity.outage":
                if episode_id in planned:
                    raise ContinuityEvidenceError("continuity episode changed classification")
                outages.add(episode_id)
                continue

            maintenance_id = _identity(
                row.get("maintenance_correlation_id"),
                "maintenance correlation",
            )
            if episode_id in outages:
                raise ContinuityEvidenceError("continuity episode changed classification")
            prior = planned.setdefault(episode_id, maintenance_id)
            if prior != maintenance_id:
                raise ContinuityEvidenceError("planned episode changed maintenance identity")

        episodes = set(planned) | outages
        correlated_recoveries = recovered & episodes
        abandoned_episodes = abandoned & episodes
        pending = episodes - correlated_recoveries - abandoned_episodes
        return {
            "abandoned_episodes": len(abandoned_episodes),
            "continuity_events": sum(
                (detached_sessions, raw_close_events, len(recovered))
            ),
            "detached_sessions": detached_sessions,
            "orphan_recoveries": len(recovered - episodes),
            "outage_episodes": len(outages),
            "pending_episodes": len(pending),
            "planned_episodes": len(planned),
            "raw_close_events": raw_close_events,
            "recovered_episodes": len(correlated_recoveries),
        }

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


def _identity(value: object, field: str) -> str:
    try:
        return validate_opaque_ref(value, field=field)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ContinuityEvidenceError(f"{field} is invalid") from exc


MAX_STANDARD_CONFIG_BYTES = 1_048_576


def _settings_port(home: Path) -> int:
    """The ``[setup.daemon] port`` of the settings file in ``home``."""
    from daecore.config import build_setup_config, load_authority_document

    document = load_authority_document(home / "daecore.toml")
    return build_setup_config(document.raw.get("setup") or {}).daemon_port


def _load_settings_document(path: Path):
    """Parse the settings file and check each value as runtime readers will."""
    from daecore.config import load_authority_document, resolve_authority_values
    from daecore.workspace.registry import Registry

    document = load_authority_document(path)
    resolve_authority_values(document, Registry())
    return document


def _invalid_setting(exc: Exception, path: Path) -> tuple[str, ...]:
    """The file, key and rule a settings error names, as a Doctor detail.

    The full path and the echoed value stay out: a value is always the
    message's trailing `` (got ...)``, so the rule before it is structure. A
    TOML syntax error keeps only its position, since the decoder may quote
    what was written.
    """
    import re

    from daecore import exception_text
    from daecore.config import AuthorityConfigError

    prefix = ' '.join(str(path).split()) + ': '
    text = exception_text.reason(exc)
    if not isinstance(exc, AuthorityConfigError) or not text.startswith(prefix):
        return ()
    rule = text[len(prefix):].split(' (got ', 1)[0]
    if rule.startswith('invalid TOML'):
        position = re.search(r'\((at line \d+, column \d+|at end of document)\)$', rule)
        rule = 'invalid TOML' + (f' {position.group(0)}' if position else '')
    rule = ''.join(char if char.isprintable() else '?' for char in rule)
    return (f'{path.name}: {rule}'[:512],)


class HomeFolderProvider:
    """The Daecore folder: whether Daecore may write there, and the record of where it lives.

    It applies the custody check every control write makes, then compares the
    record of the home's location with ``DAECORE_HOME``: a damaged record fails,
    and a variable naming another folder needs attention, because it outranks
    the record in every program that inherits it.
    """

    provider_id = "runtime.folder.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        location: Callable[[], object] | None = None,
        clock=utc_now,
    ) -> None:
        if location is None:
            from daecore.home_pointer import inspect_location as location
        self._home = Path(home)
        self._location = location
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("folder provider received the wrong health contract")
        from daecore.private_files import control_refusal

        # The same check every control write makes before writing here.
        refusal = control_refusal(self._home) if file_probe.path_is_dir(self._home) else None
        if refusal is not None:
            return _result(self.provider_id, self._clock, ObservationVerdict.FAIL, _HOME_REFUSALS[refusal.kind], {})
        # Every program without DAECORE_HOME stops on a damaged record, so it outranks a disagreeing variable.
        location = self._location()
        if location.damaged is not None:
            return _result(self.provider_id, self._clock, ObservationVerdict.FAIL, "home_location_record_damaged",
                           {}, location.details())
        if location.disagreeing:
            return _result(self.provider_id, self._clock, ObservationVerdict.WARN, "home_location_override_disagrees",
                           {"disagreeing_overrides": len(location.disagreeing)}, location.details())
        return _result(self.provider_id, self._clock, ObservationVerdict.PASS, "home_folder_verified", {})


class SettingsFileProvider:
    """The settings file: present, readable, valid, and holding only keys this release reads.

    The workspace registry's file name is checked first: a registry still
    under its retired name needs a manual rename before settings are read.
    """

    provider_id = "runtime.settings.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        document_loader: Callable[[Path], object] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._document_loader = document_loader or _load_settings_document
        self._clock = clock
        # A saved settings file is re-checked on the background service's next pass.
        self._watch = SubjectWatch(clock)
        self.evidence_changed_at = self._watch.evidence_changed_at

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("settings provider received the wrong health contract")
        self._watch.look((self._home / "daecore.toml",))
        from daecore.workspace.registry import (
            RegistryRenameRequiredError,
            require_current_registry_name,
        )

        try:
            require_current_registry_name(self._home)
        except RegistryRenameRequiredError:
            return self._result(ObservationVerdict.FAIL, "workspace_registry_rename_required", 0)
        config_path = self._home / "daecore.toml"
        try:
            stat = config_path.stat()
        except FileNotFoundError:
            return self._result(ObservationVerdict.FAIL, "configuration_authority_missing", 0)
        except OSError:
            return self._result(ObservationVerdict.FAIL, "configuration_authority_unreadable", 0)
        if not file_probe.path_is_file(config_path) or stat.st_size > MAX_STANDARD_CONFIG_BYTES:
            reason = (
                "configuration_authority_oversized"
                if stat.st_size > MAX_STANDARD_CONFIG_BYTES
                else "configuration_authority_invalid"
            )
            return self._result(ObservationVerdict.FAIL, reason, 1)
        try:
            ignored_keys = self._document_loader(config_path).unknown_keys
        except Exception as exc:  # noqa: BLE001 - invalid authority is the evidence
            return self._result(ObservationVerdict.FAIL, "configuration_authority_invalid", 1,
                                details=_invalid_setting(exc, config_path))
        if ignored_keys:
            # Names only, never values: a key path is structure, not content.
            shown = ignored_keys if len(ignored_keys) <= 20 else (
                *ignored_keys[:19], f"and {len(ignored_keys) - 19} more"
            )
            return self._result(ObservationVerdict.WARN, "configuration_keys_ignored", 1,
                                {"ignored_keys": len(ignored_keys)}, details=tuple(shown))
        return self._result(ObservationVerdict.PASS, "settings_file_verified", 1)

    def _result(self, verdict: ObservationVerdict, reason: str, files: int,
                extra: Mapping[str, int] | None = None, *, details: tuple[str, ...] = ()) -> ProviderResult:
        return _result(self.provider_id, self._clock, verdict, reason,
                       {"configuration_files": files, **(extra or {})}, details)


class RuntimeConfigurationProvider:
    """The installed program: the selected runtime and the copies that start it.

    It reads the pointer and asks runtime custody whether the selected runtime
    carries a relay and whether the stable relay copy and the pipx launcher
    still match it. Missing artifacts in a structurally valid runtime are
    report-only failures; they cannot enter the pointer-only repair. A stale
    artifact is reported for attention and names ``daecore update`` as the fix;
    nothing here repairs it. The custody verdict is reused while the files it
    was read from are unchanged, so the periodic monitor stats a handful of
    paths instead of re-reading the relays.
    """

    provider_id = "runtime.configuration.provider"
    provider_version = "2"

    def __init__(self, home: Path, *, clock=utc_now) -> None:
        self._home = Path(home)
        self._clock = clock
        # (runtime root, stat signature of the files custody read, verdict)
        self._artifacts_memo: tuple[Path, tuple, object] | None = None

    def _artifacts(self, target: Path, artifact_currency):
        """Custody's currency verdict for ``target``, reused while unchanged.

        The verdict names the files it was read from; when every one of them
        still has the same identity, size, and modification time and the
        selection is the same root, the previous verdict stands.
        """
        memo = self._artifacts_memo
        if memo is None or memo[0] != target:
            # First sight of this selection: one read to learn which files the
            # verdict depends on; nothing is vouched for yet.
            artifacts = artifact_currency(target)
            self._artifacts_memo = (target, None, artifacts)
            return artifacts
        _target, signature, known = memo
        if signature is not None and self._signature(known.inputs) == signature:
            return known
        # The signature is taken BEFORE the one read it vouches for. A file
        # replaced between the two is older than its signature, so the next
        # observation sees a mismatch and reads again; a signature taken after
        # the read could describe the replacement while the verdict described
        # the original, and that stale verdict would then be reused. Never more
        # than one read per observation.
        signature = self._signature(known.inputs)
        artifacts = artifact_currency(target)
        vouched = signature if tuple(artifacts.inputs) == tuple(known.inputs) else None
        self._artifacts_memo = (target, vouched, artifacts)
        return artifacts

    @staticmethod
    def _signature(paths) -> tuple:
        signature = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                signature.append((str(path), None))
                continue
            signature.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return tuple(signature)

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("runtime provider received the wrong health contract")
        from daecore.relay_support.runtime_selection import select_runtime

        pointer = self._home / "runtime" / "current"
        pointer_present = file_probe.path_exists(pointer, follow_symlinks=False)
        if not select_runtime(self._home).managed:
            # A direct package has no enrolled reader and cannot establish a sandbox receipt.
            return self._result(ObservationVerdict.WARN, "decoder_level_unmanaged",
                                {"runtime_pointer": int(pointer_present)})
        from daecore.daemon.runtime import (
            artifact_currency,
            is_managed_runtime,
            pointer_target,
        )

        target = pointer_target(pointer.parent)
        if target is None or not is_managed_runtime(target, runtime_root=pointer.parent):
            return self._result(ObservationVerdict.FAIL, "runtime_pointer_broken",
                                {"runtime_pointer": int(pointer_present)})
        artifacts = self._artifacts(target, artifact_currency)
        stale = () if artifacts.unassessable else artifacts.stale
        from daecore.document_extraction.level import installation_observation

        level = installation_observation(self._home, target)
        if level.state != 'held':
            actions = {'read': 'read outside files', 'write': 'write outside files', 'network': 'connect to the network',
                       'process': 'start another process', 'storage': 'write to its container storage',
                       'memory': 'exceed its memory limit', 'parent': 'keep running after its parent exits'}
            details = ()
            if level.allowed:
                details += ('The document reader can ' + ', '.join(actions[key] for key in level.allowed) + '.',)
            if level.unsupported:
                details += ("This system could not apply the document reader's sandbox.",)
            if artifacts.unassessable:
                details += ('The selected runtime also has unreadable host integration files.',)
            elif stale:
                details += ('Installed launch files also need updating.',)
            severity = ObservationVerdict.FAIL if artifacts.unassessable else ObservationVerdict.WARN
            reason = 'decoder_level_below' if level.state == 'below' else 'decoder_level_unverified'
            return _result(self.provider_id, self._clock, severity, reason,
                           {'runtime_pointer': 1, 'stale_artifacts': len(stale),
                            **{'decoder_allowed_' + key: 1 for key in level.allowed},
                            **{'decoder_unsupported_' + key: 1 for key in level.unsupported}}, details)
        if artifacts.unassessable:
            # Host artifacts remain separate from structural launch
            # validity and cannot enter the pointer-only repair.
            return self._result(ObservationVerdict.FAIL, "runtime_artifacts_unavailable", {"runtime_pointer": 1})
        if stale:
            checked = sum(state.applicable for state in (artifacts.relay, artifacts.launcher))
            return self._result(ObservationVerdict.WARN, "runtime_artifacts_stale", {
                "runtime_pointer": 1, "stale_artifacts": len(stale), "checked_artifacts": checked,
            })
        return self._result(ObservationVerdict.PASS, "runtime_verified", {"runtime_pointer": 1})

    def _result(self, verdict: ObservationVerdict, reason: str, counts: dict[str, int]) -> ProviderResult:
        return _result(self.provider_id, self._clock, verdict, reason, counts)


__all__ = [
    "BackgroundServicesProvider",
    "BackgroundStateInspection",
    "BackgroundTasksProvider",
    "ContinuityEvidenceError",
    "FolderPrivacyProvider",
    "HomeFolderProvider",
    "LabelingProvider",
    "LiveUpdatesProvider",
    "MAX_STANDARD_CONFIG_BYTES",
    "McpContinuityProvider",
    "MemoryImportsProvider",
    "RunningModelsProvider",
    "RuntimeConfigurationProvider",
    "SearchTimeoutsProvider",
    "ServiceProbe",
    "ServiceReading",
    "SettingsFileProvider",
    "inspect_background_state",
    "probe_local_service",
]
