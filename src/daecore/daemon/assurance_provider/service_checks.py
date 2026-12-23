"""The checks that judge the running service from one shared reading of it."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.daemon.assurance_provider.check import Check
from daecore.daemon.assurance_provider.saved_state import (
    BackgroundStateInspection,
    inspect_background_state,
)
from daecore.daemon.assurance_provider.service_reading import ServiceProbe, ServiceReading
from daecore.time_utils import utc_now


class BackgroundServicesProvider(Check):
    """Whether the running Daecore answers as this installation's current service."""

    provider_id = "background.services.provider"
    provider_version = "5"

    def __init__(self, home: Path, *, reading: Callable[[], ServiceProbe] | None = None,
                 startup_blocked: Callable[[], bool] | None = None, clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._reading = reading or ServiceReading(home)
        if startup_blocked is None:
            from daecore.daemon.uninstall_transaction import (
                uninstall_blocks_startup as startup_blocked,
            )
        self._startup_blocked = startup_blocked

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        try:
            probe = self._reading()
        except Exception:  # noqa: BLE001 - service transport is health evidence
            return self._answer(ServiceProbe(listening=False), ObservationVerdict.WARN, "service_probe_failed")
        if not probe.listening and self._startup_blocked():
            # Attention, never a failure: a reinstall runs Doctor while its block still stands.
            return self._answer(probe, ObservationVerdict.WARN, "service_start_blocked")
        return self._answer(probe, *self._judge(probe))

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

    def _answer(self, probe: ServiceProbe, verdict: ObservationVerdict, reason: str) -> ProviderResult:
        return self._result(verdict, reason, {
            "listeners": int(probe.listening), "responsive_services": int(probe.health_valid)})


class _ServiceCheck(Check):
    """A check that judges one block of the running service's health report.

    With no service running there is nothing live at fault. While it is busy or answers only in part, the block
    is not checked: attention, never a pass and never a failed diagnosis.
    """

    block: str

    def __init__(self, home: Path, *, reading: Callable[[], ServiceProbe] | None = None, clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._home = Path(home)
        self._reading = reading or ServiceReading(self._home)

    def observe(self, health: HealthContract) -> ProviderResult:
        return self._observe(health, campaign=False)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self._observe(health, campaign=True)

    def _observe(self, health: HealthContract, *, campaign: bool) -> ProviderResult:
        self._require_own(health)
        try:
            probe = self._reading()
        except Exception:  # noqa: BLE001 - an unreadable service leaves this block unknown
            return self._not_checked()
        if not probe.listening:
            return self._offline(campaign=campaign)
        # An older or partial service lacks the block, and one it could not build is no mapping: never clean.
        block = probe.report.get(self.block) if probe.readable else None
        return self._judge(block, campaign=campaign) if isinstance(block, Mapping) else self._not_checked()

    def _not_checked(self) -> ProviderResult:
        return self._result(ObservationVerdict.WARN, "service_not_checked", {})

    def _offline(self, *, campaign: bool) -> ProviderResult:
        return self._result(ObservationVerdict.PASS, "service_on_demand", {})

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        raise NotImplementedError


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


def _exposure(item: Mapping[str, Any]) -> str:
    """Which private file is open to others or could not be checked, and why."""
    label = str(item.get('label'))
    return f"{_PRIVATE_FILES.get(label, label)}: {item.get('detail') or item.get('state')}"


class FolderPrivacyProvider(_ServiceCheck):
    """Who else can open Daecore's private files.

    A running service's own judgment is read, with the agent-app sandboxes it has already planned; with no
    service running, Doctor makes the same judgment itself through ``inspect``.
    """

    provider_id = "background.privacy.provider"
    provider_version = "1"
    block = "posture"

    def __init__(self, home: Path, *, inspect: Callable[[], Any], reading: Callable[[], ServiceProbe] | None = None,
                 clock=utc_now) -> None:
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
        exposed, unverified = ([item for item in items if isinstance(item, Mapping) and item.get("state") == state]
                               for state in ("exposed", "unverified"))
        counts = {"posture_exposed": len(exposed), "posture_unverified": len(unverified)}
        if not exposed and not unverified:
            return self._result(ObservationVerdict.PASS, "home_posture_private", counts)
        return self._result(ObservationVerdict.WARN, "home_posture_exposed" if exposed else "home_posture_unverified",
                            counts, tuple(_exposure(item) for item in (*exposed, *unverified)))


def _section_faults(section: object) -> int:
    """The problems one kind of live updates reports: unwatched folders, a pause, blocked or stranded work."""
    if not isinstance(section, dict):
        return 1
    requested, watched = section.get("requested_watch_count"), section.get("watch_count")
    if not isinstance(requested, int) or not isinstance(watched, int):
        return 1
    faults = int(watched < requested) + int(section.get("state") in {"paused", "policy_error"})
    work = [section.get(key, 0) for key in ("blocked_scopes", "queue_depth", "inflight")]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in work):
        return faults + 1
    blocked, depth, inflight = work
    stranded = bool(depth + inflight) and section.get("worker_running") is not True
    return faults + int(blocked > 0) + int(stranded)


def _live_update_faults(payload: Mapping[str, Any]) -> int:
    configuration = payload.get("configuration")
    settled = isinstance(configuration, dict) and configuration.get("valid") is True
    return _section_faults(payload.get("corpus")) + _section_faults(payload.get("native_memory")) + int(not settled)


class LiveUpdatesProvider(_ServiceCheck):
    """Whether file changes keep reaching search.

    The monitor reads the running service's live updates; Doctor also validates the saved pauses serving reads.
    """

    provider_id = "background.live-updates.provider"
    provider_version = "1"
    block = "live_updates"

    def __init__(self, home: Path, *, pauses: Callable[[], BackgroundStateInspection] | None = None,
                 reading: Callable[[], ServiceProbe] | None = None, clock=utc_now) -> None:
        super().__init__(home, reading=reading, clock=clock)
        self._pauses = pauses or (lambda: inspect_background_state(self._home))

    def _offline(self, *, campaign: bool) -> ProviderResult:
        return self._with_pauses(0, campaign=campaign)

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        return self._with_pauses(_live_update_faults(block), campaign=campaign)

    def _with_pauses(self, faults: int, *, campaign: bool) -> ProviderResult:
        try:
            state = self._pauses() if campaign else BackgroundStateInspection()
        except Exception:  # noqa: BLE001 - an unreadable pause record is this check's failure
            return self._result(ObservationVerdict.FAIL, "live_updates_state_invalid", {"pause_faults": 1})
        counts = {"live_update_faults": faults, "paused_scopes": state.paused_scopes, "pause_faults": state.pause_faults}
        if state.pause_faults:
            return self._result(ObservationVerdict.FAIL, "live_updates_state_invalid", counts)
        if faults or state.paused_scopes:
            return self._result(ObservationVerdict.WARN, "live_updates_degraded", counts)
        return self._result(ObservationVerdict.PASS, "live_updates_current", counts)


class SearchTimeoutsProvider(_ServiceCheck):
    """Searches, by agents or the search command, that keep running out of time in the running service."""

    provider_id = "background.search-timeouts.provider"
    provider_version = "1"
    block = "search_timeouts"

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        from daecore.observability.rolling import describe_search_timeouts, search_timeouts_block

        window = search_timeouts_block(block)
        if window is None:
            return self._not_checked()
        counts = {"search_timeouts": window["count"]}
        if window["repeating"]:
            return self._result(ObservationVerdict.WARN, "search_timeouts_repeating", counts,
                                (describe_search_timeouts(window),))
        return self._result(ObservationVerdict.PASS, "searches_answering", counts)


def _sync_failures(native: object) -> tuple[tuple[str, ...], int] | None:
    """What the latest agent memory sync could not import: the failures shown and how many there are. No agent
    memory block means none; one without a readable failure list is None."""
    if not isinstance(native, Mapping):
        return (), 0
    failures, count = native.get("failures"), native.get("failure_count")
    readable = isinstance(failures, list) and all(isinstance(item, str) for item in failures)
    if not readable or type(count) is not int or count < len(failures):
        return None
    return tuple(failures), count


def _skipped_items(native: object) -> tuple[tuple[str, ...], int]:
    """The agent memory files skipped until they change: those shown, each with why, and how many there are."""
    count = native.get("skipped_count") if isinstance(native, Mapping) else None
    if type(count) is not int or count <= 0:
        return (), 0
    shown = native.get("skipped")
    return tuple(item for item in shown if isinstance(item, str)) if isinstance(shown, list) else (), count


class MemoryImportsProvider(_ServiceCheck):
    """What the running service's agent memory sync could not import, and files it skipped until they change."""

    provider_id = "background.memory-imports.provider"
    # 3: the skipped count covers every file skipped until it changes, not only one too large.
    provider_version = "3"
    block = "live_updates"

    def _judge(self, block: Mapping[str, Any], *, campaign: bool) -> ProviderResult:
        native = block.get("native_memory")
        failures = _sync_failures(native)
        if failures is None:
            # A service that reports its agent memory sync but not what failed has not been checked for it.
            return self._not_checked()
        (shown, count), (skipped_shown, skipped) = failures, _skipped_items(native)
        counts = {"native_items_skipped": skipped, "native_sync_failures": count}
        if count:
            return self._result(ObservationVerdict.WARN, "native_memory_sync_failed", counts, shown)
        if skipped:
            return self._result(ObservationVerdict.WARN, "native_memory_items_skipped", counts, skipped_shown)
        return self._result(ObservationVerdict.PASS, "memory_imports_current", counts)


__all__ = [
    "BackgroundServicesProvider",
    "FolderPrivacyProvider",
    "LiveUpdatesProvider",
    "MemoryImportsProvider",
    "RunningModelsProvider",
    "SearchTimeoutsProvider",
]
