"""Background state kept on disk: the scheduler's tasks and live updates' saved pauses."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.daemon.assurance_provider.check import Check
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class BackgroundStateInspection:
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
    """Validate the saved watcher and scheduler state without repairing either."""
    from daecore.corpus_pause import inspect_pause_file

    root = Path(home)
    faults = paused = 0
    try:
        # Serving's own reader, so Doctor faults exactly the state serving cannot read.
        paused = inspect_pause_file(root / "watcher-state.json")
    except (OSError, ValueError):
        faults = 1
    return replace(_task_state(root), paused_scopes=paused, pause_faults=faults)


class BackgroundTasksProvider(Check):
    """Scheduled maintenance tasks, from the scheduler's saved state; no running service needed."""

    provider_id = "background.tasks.provider"
    provider_version = "1"

    def __init__(self, home: Path, *, inspect: Callable[[], BackgroundStateInspection] | None = None,
                 clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._inspect = inspect or (lambda: _task_state(Path(home)))

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        try:
            state = self._inspect()
        except Exception:  # noqa: BLE001 - unreadable state is this check's failure
            return self._result(ObservationVerdict.FAIL, "background_state_unavailable", {"task_faults": 1})
        counts = {"scheduler_tasks": state.scheduler_tasks, "failed_tasks": state.failed_tasks,
                  "task_faults": state.task_faults}
        if state.task_faults:
            return self._result(ObservationVerdict.FAIL, "background_state_invalid", counts)
        if state.failed_tasks:
            return self._result(ObservationVerdict.WARN, "background_tasks_failed", counts)
        return self._result(ObservationVerdict.PASS, "background_tasks_current", counts)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self.observe(health)


__all__ = ["BackgroundStateInspection", "BackgroundTasksProvider", "inspect_background_state"]
