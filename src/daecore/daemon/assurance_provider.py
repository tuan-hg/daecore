"""Feature-owned providers for daemon and transport continuity."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import validate_opaque_ref
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.observability.rotate import read_rotated_lines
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
    listening: bool
    health_valid: bool = False
    pidfile_valid: bool = False
    version_current: bool = True
    live_update_faults: int = 0
    # Native-memory items the daemon found too large to mirror: a warning, not a fault.
    native_items_skipped: int = 0
    # Content-free counts from the authenticated health tier: governed paths
    # whose posture exposes the secret.
    posture_exposed: int = 0
    posture_unverified: int = 0
    # Each model the service reports not serving, as status names it; None
    # when the service did not report its models.
    models_not_serving: tuple[str, ...] | None = None
    # The pidfile published a secret but the listener did not prove it, so
    # only the public health tier could be read: the authenticated blocks
    # above are unknown, not clean.
    credential_unproven: bool = False
    # The authenticated tier did not answer in time, but the public tier
    # answered with this daemon's identity: the service is alive and busy,
    # so a restart is not the remedy.
    busy: bool = False
    labeling: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class BackgroundStateInspection:
    scheduler_tasks: int = 0
    paused_scopes: int = 0
    state_faults: int = 0
    failed_tasks: int = 0


def _task_state(home: Path) -> BackgroundStateInspection:
    from daecore.daemon.scheduler import read_status

    scheduler = read_status(home / 'scheduler_state.json')
    return BackgroundStateInspection(
        scheduler_tasks=scheduler['tasks'] or 0,
        state_faults=int(scheduler['error'] is not None),
        failed_tasks=len(scheduler['failed_tasks']),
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

    state = _task_state(root)
    return replace(state, paused_scopes=paused, state_faults=state.state_faults + faults)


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
        given_up = section.get("given_up_count", 0)
        if (isinstance(given_up, int) and not isinstance(given_up, bool) and given_up > 0) or (
            section.get("given_up_record_unreadable") is True
        ):
            faults += 1
        pending = depth + inflight
        if pending and section.get("worker_running") is not True:
            faults += 1
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("valid") is not True:
        faults += 1
    return faults


def _native_items_skipped(live_updates: object) -> int:
    """Native-memory size refusals from the health ``live_updates`` block."""
    native = live_updates.get("native_memory") if isinstance(live_updates, Mapping) else None
    count = native.get("skipped_count") if isinstance(native, Mapping) else None
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


def _posture_items_in(posture: object, state: str) -> int:
    """Governed paths the health ``posture`` block reports in ``state``."""
    if not isinstance(posture, Mapping):
        return 0
    items = posture.get("items")
    if not isinstance(items, list):
        return 0
    return sum(
        1 for item in items
        if isinstance(item, Mapping) and item.get("state") == state
    )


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
    from daecore.daemon.status import not_serving_models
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
        live_update_faults=(
            _live_update_faults(payload.get("live_updates"))
            if health_valid
            else 0
        ),
        native_items_skipped=(
            _native_items_skipped(payload.get("live_updates")) if health_valid else 0
        ),
        posture_exposed=(
            _posture_items_in(payload.get("posture"), "exposed") if health_valid else 0
        ),
        posture_unverified=(
            _posture_items_in(payload.get("posture"), "unverified") if health_valid else 0
        ),
        models_not_serving=(
            not_serving_models(payload["models"])
            if health_valid and isinstance(payload.get("models"), dict) else None
        ),
        credential_unproven=credential_unproven,
        labeling=payload.get('labeling') if health_valid else None,
    )


class BackgroundServicesProvider:
    """Localhost/pidfile service check: bounded for monitoring, complete for Doctor."""

    provider_id = "background.services.provider"
    provider_version = "3"

    def __init__(
        self,
        home: Path,
        *,
        probe: Callable[[], ServiceProbe] | None = None,
        state_inspector: Callable[[], BackgroundStateInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._probe = probe or (lambda: probe_local_service(self._home))
        self._state_inspector = state_inspector or (
            lambda: inspect_background_state(self._home)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        return self._observe(health, lambda: _task_state(self._home))

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self._observe(health, self._state_inspector)

    def _observe(self, health: HealthContract, inspect: Callable[[], BackgroundStateInspection]) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("background provider received the wrong health contract")
        try:
            probe = self._probe()
        except Exception:  # noqa: BLE001 - service transport is health evidence
            return self._result(
                ObservationVerdict.WARN,
                "service_probe_failed",
                {"listeners": 0, "responsive_services": 0},
            )
        try:
            state = inspect()
        except Exception:  # noqa: BLE001 - unreadable state is this provider's FAIL verdict
            return self._result(
                ObservationVerdict.FAIL,
                "background_state_unavailable",
                {"state_faults": 1},
            )
        base = self._result_for(probe)
        counts = dict(base.counts)
        counts.update(
            {
                "paused_scopes": state.paused_scopes,
                "scheduler_tasks": state.scheduler_tasks,
                "state_faults": state.state_faults,
                "failed_tasks": state.failed_tasks,
            }
        )
        if state.state_faults:
            return self._result(
                ObservationVerdict.FAIL,
                "background_state_invalid",
                counts,
            )
        if base.verdict is ObservationVerdict.FAIL:
            return self._result(base.verdict, base.reason_code, counts)
        if state.failed_tasks:
            return self._result(ObservationVerdict.WARN, 'background_tasks_failed', counts)
        if state.paused_scopes or probe.live_update_faults:
            return self._result(
                ObservationVerdict.WARN,
                "background_work_degraded",
                counts,
            )
        return self._result(base.verdict, base.reason_code, counts)

    def _result_for(self, probe: ServiceProbe) -> ProviderResult:
        counts = {
            "live_update_faults": probe.live_update_faults,
            "native_items_skipped": probe.native_items_skipped,
            "listeners": int(probe.listening),
            "posture_exposed": probe.posture_exposed,
            "posture_unverified": probe.posture_unverified,
            "responsive_services": int(probe.health_valid),
        }
        if probe.labeling is not None:
            owed = probe.labeling.get('owed') or {}
            counts.update({f'labeling_{key}': value for key in ('inputs', 'retrying')
                           if type(value := owed.get(key)) is int})
        if not probe.listening:
            return self._result(ObservationVerdict.PASS, "service_on_demand", counts)
        if not probe.health_valid:
            reason = "service_busy" if probe.busy else "service_unresponsive"
            return self._result(ObservationVerdict.WARN, reason, counts)
        if not probe.version_current:
            return self._result(ObservationVerdict.FAIL, "service_runtime_stale", counts)
        if not probe.pidfile_valid:
            return self._result(ObservationVerdict.WARN, "service_identity_missing", counts)
        if probe.credential_unproven:
            return self._result(
                ObservationVerdict.WARN, "transport_credential_unproven", counts,
            )
        if probe.posture_exposed:
            return self._result(ObservationVerdict.WARN, "home_posture_exposed", counts)
        if probe.posture_unverified:
            return self._result(ObservationVerdict.WARN, "home_posture_unverified", counts)
        if probe.live_update_faults:
            return self._result(ObservationVerdict.WARN, "background_work_degraded", counts)
        if probe.native_items_skipped:
            return self._result(ObservationVerdict.WARN, "native_memory_items_skipped", counts)
        if probe.labeling is not None and (
            probe.labeling.get('state') in {'failed', 'unavailable'} or counts.get('labeling_retrying', 0)
        ):
            return self._result(ObservationVerdict.WARN, 'labeling_incomplete', counts)
        return self._result(ObservationVerdict.PASS, "service_continuity_verified", counts)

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


class RunningModelsProvider:
    """The running service's models, as its authenticated health reports them now."""

    provider_id = "background.models.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        probe: Callable[[], ServiceProbe] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._probe = probe or (lambda: probe_local_service(self._home))
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("running-models provider received the wrong health contract")
        try:
            probe = self._probe()
        except Exception:  # noqa: BLE001 - an unreadable service leaves its models unknown
            probe = ServiceProbe(listening=True)
        if not probe.listening:
            # Daecore starts on demand; with no service running, no model is in use.
            return self._result(ObservationVerdict.PASS, "service_on_demand", ())
        if probe.models_not_serving is None:
            # Busy, unproven, another process or no model report: unknown is attention, as the
            # background check treats a busy service, never a pass or a failed diagnosis.
            return self._result(ObservationVerdict.WARN, "service_models_unverified", ())
        if probe.models_not_serving:
            return self._result(ObservationVerdict.WARN, "service_models_not_serving", probe.models_not_serving)
        return self._result(ObservationVerdict.PASS, "service_models_serving", ())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self.observe(health)

    def _result(self, verdict: ObservationVerdict, reason: str, rows: tuple[str, ...]) -> ProviderResult:
        counts = {"models_not_serving": len(rows)}
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            # Which models, for the reader; the count is the health fact.
            details=tuple(row[:512] for row in rows[:20] if row.isprintable()),
        )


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
                row = json.loads(line)
            except json.JSONDecodeError as exc:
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


class RuntimeConfigurationProvider:
    """Runtime and configuration identity.

    The runtime half reads the pointer and asks runtime custody whether the
    selected runtime carries a relay and whether the stable relay copy and the
    pipx launcher still match it. Missing artifacts in a structurally valid
    runtime are report-only failures; they cannot enter the pointer-only repair.
    A stale artifact is reported for attention and names ``daecore update`` as
    the fix; nothing here repairs it. The custody verdict is reused while the
    files it was read from are unchanged, so the periodic monitor stats a
    handful of paths instead of re-reading the relays.

    It also compares the record of the home's location with ``DAECORE_HOME``: a
    damaged record fails, and a variable naming another folder needs attention,
    because it outranks the record in every program that inherits it.
    """

    provider_id = "runtime.configuration.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        document_loader: Callable[[Path], object] | None = None,
        location: Callable[[], object] | None = None,
        clock=utc_now,
    ) -> None:
        if document_loader is None:
            document_loader = _load_settings_document
        if location is None:
            from daecore.home_pointer import inspect_location as location
        self._home = Path(home)
        self._document_loader = document_loader
        self._location = location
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
        from daecore.private_files import control_refusal
        from daecore.workspace.registry import (
            RegistryRenameRequiredError,
            require_current_registry_name,
        )

        # The same check every control write makes before writing here.
        refusal = control_refusal(self._home) if file_probe.path_is_dir(self._home) else None
        if refusal is not None:
            return self._result(
                ObservationVerdict.FAIL,
                _HOME_REFUSALS[refusal.kind],
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        # This process resolved its home past the record, through DAECORE_HOME. Every program
        # without that variable stops on a damaged record, so it outranks what follows.
        location = self._location()
        if location.damaged is not None:
            return self._result(
                ObservationVerdict.FAIL,
                "home_location_record_damaged",
                {"configuration_files": 0, "runtime_pointer": 0},
                details=location.details(),
            )
        try:
            require_current_registry_name(self._home)
        except RegistryRenameRequiredError:
            return self._result(
                ObservationVerdict.FAIL,
                "workspace_registry_rename_required",
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        config_path = self._home / "daecore.toml"
        try:
            stat = config_path.stat()
        except FileNotFoundError:
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_missing",
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        except OSError:
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_unreadable",
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        if not file_probe.path_is_file(config_path) or stat.st_size > MAX_STANDARD_CONFIG_BYTES:
            reason = (
                "configuration_authority_oversized"
                if stat.st_size > MAX_STANDARD_CONFIG_BYTES
                else "configuration_authority_invalid"
            )
            return self._result(
                ObservationVerdict.FAIL,
                reason,
                {"configuration_files": 1, "runtime_pointer": 0},
            )
        try:
            ignored_keys = self._document_loader(config_path).unknown_keys
        except Exception as exc:  # noqa: BLE001 - invalid authority is the evidence
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_invalid",
                {"configuration_files": 1, "runtime_pointer": 0},
                details=_invalid_setting(exc, config_path),
            )

        pointer = self._home / "runtime" / "current"
        pointer_present = file_probe.path_exists(pointer, follow_symlinks=False)
        from daecore.relay_support.runtime_selection import select_runtime

        if select_runtime(self._home).managed:
            from daecore.daemon.runtime import (
                artifact_currency,
                is_managed_runtime,
                pointer_target,
            )

            target = pointer_target(pointer.parent)
            if target is None or not is_managed_runtime(target, runtime_root=pointer.parent):
                return self._result(
                    ObservationVerdict.FAIL,
                    "runtime_pointer_broken",
                    {"configuration_files": 1, "runtime_pointer": int(pointer_present)},
                )
            artifacts = self._artifacts(target, artifact_currency)
            if artifacts.unassessable:
                # Host artifacts remain separate from structural launch
                # validity and cannot enter the pointer-only repair.
                return self._result(
                    ObservationVerdict.FAIL,
                    "runtime_artifacts_unavailable",
                    {"configuration_files": 1, "runtime_pointer": 1},
                )
            stale = artifacts.stale
            if stale:
                checked = sum(
                    state.applicable
                    for state in (artifacts.relay, artifacts.launcher)
                )
                return self._result(
                    ObservationVerdict.WARN,
                    "runtime_artifacts_stale",
                    {
                        "configuration_files": 1,
                        "runtime_pointer": 1,
                        "stale_artifacts": len(stale),
                        "checked_artifacts": checked,
                    },
                )
        counts = {"configuration_files": 1, "runtime_pointer": int(pointer_present)}
        if location.disagreeing:
            return self._result(
                ObservationVerdict.WARN,
                "home_location_override_disagrees",
                {**counts, "disagreeing_overrides": len(location.disagreeing)},
                details=location.details(),
            )
        if ignored_keys:
            # Names only, never values: a key path is structure, not content.
            shown = ignored_keys if len(ignored_keys) <= 20 else (
                *ignored_keys[:19], f"and {len(ignored_keys) - 19} more"
            )
            return self._result(
                ObservationVerdict.WARN,
                "configuration_keys_ignored",
                {**counts, "ignored_keys": len(ignored_keys)},
                details=tuple(shown),
            )
        return self._result(
            ObservationVerdict.PASS, "runtime_configuration_verified", counts,
        )

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
        *,
        details: tuple[str, ...] = (),
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            details=details,
        )


__all__ = [
    "BackgroundServicesProvider",
    "BackgroundStateInspection",
    "ContinuityEvidenceError",
    "MAX_STANDARD_CONFIG_BYTES",
    "McpContinuityProvider",
    "RunningModelsProvider",
    "RuntimeConfigurationProvider",
    "ServiceProbe",
    "inspect_background_state",
    "probe_local_service",
]
