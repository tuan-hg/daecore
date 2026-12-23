"""Doctor's live row while its checks run, and how long each part took."""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

from daecore import term

ANALYZING = 'Analyzing'


@dataclass(frozen=True, slots=True)
class DoctorTimes:
    """How long a Doctor run took, in seconds.

    ``spans`` holds when each check began and ended, by health id, on one
    clock, so checks that ran at the same time overlap. ``preparing`` runs
    from the command's start to the first check, and ``saving`` from the last
    check to the saved results.
    """

    spans: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    preparing: float | None = None
    saving: float | None = None


class CheckTimer:
    """One running check: it fills that check's share of the bar and keeps when it began and ended."""

    def __init__(self, progress: CheckProgress, health_id: str, work_units: int) -> None:
        self._progress = progress
        self._health_id = health_id
        self._work_units = work_units
        self._started = time.monotonic()
        progress._fill(health_id, 0)

    def update(self, done: int) -> None:
        self._progress._fill(self._health_id, done * CheckProgress._SHARE // self._work_units)

    def end(self) -> None:
        self._progress._end(self._health_id, self._started)


class CheckProgress:
    """Doctor's live row: ``Analyzing...``, then a bar of its checks.

    The command shows the loader while the checks are prepared. The runner then
    fills one bar, which shows only its percentage: each check is an equal
    share, and a check that measures its own work fills its share as it goes.
    The results are saved after the last check. Checks may run at the same
    time, each through its own :class:`CheckTimer`, and :meth:`times` reports
    when each ran and how long preparing and saving took.
    """

    # Steps in each check's share of the bar, so a share fills smoothly.
    _SHARE = 100

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout
        # Analyzing counts from here, through the loader and the bar after it.
        self._began = time.monotonic()
        self._lock = threading.Lock()
        self._task = None
        self._bar = None
        self._checks = 0
        self._ended = 0
        # The filled steps of each check still running, by health id.
        self._running: dict[str, int] = {}
        self._spans: dict[str, tuple[float, float]] = {}
        self._preparing: float | None = None
        self._saving_from: float | None = None
        self._saving: float | None = None

    def __call__(self, checks: int) -> CheckProgress:
        # The runner's progress factory, told how many checks will run.
        self._checks = checks
        return self

    def __enter__(self) -> CheckProgress:
        self.phase(None)
        self._preparing = time.monotonic() - self._began
        self._bar = term.Progress(ANALYZING, self._checks * self._SHARE, stream=self._stream,
                                  counts=False, show_eta=False, started=self._began)
        self._bar.__enter__()
        # The bar takes the loader's place at once, at 0%, not at the first check's end.
        self._bar.update(0)
        return self

    def __exit__(self, *_exc) -> None:
        with self._lock:
            bar, self._bar = self._bar, None
        # The command reports any failure itself, so the bar only clears.
        bar.close()
        self.phase('Saving the results')
        self._saving_from = time.monotonic()

    def phase(self, label: str | None) -> None:
        """Show ``label`` on the loader in place of what it showed; None clears it."""
        if self._task is not None:
            task, self._task = self._task, None
            task.stop()
        if self._saving_from is not None:
            self._saving, self._saving_from = time.monotonic() - self._saving_from, None
        if label is not None:
            self._task = term.task(label, stream=self._stream)
            self._task.__enter__()

    def begin(self, health, plan) -> CheckTimer:
        """Start timing one check; its timer fills the check's share as it reports work."""
        return CheckTimer(self, health.health_id, plan.work_units)

    def times(self) -> DoctorTimes:
        with self._lock:
            return DoctorTimes(dict(self._spans), self._preparing, self._saving)

    def _fill(self, health_id: str, steps: int) -> None:
        with self._lock:
            self._running[health_id] = steps
            self._draw()

    def _end(self, health_id: str, started: float) -> None:
        with self._lock:
            self._spans[health_id] = (started, time.monotonic())
            self._running.pop(health_id, None)
            self._ended += 1
            self._draw()

    def _draw(self) -> None:
        if self._bar is not None:
            self._bar.update(self._ended * self._SHARE + sum(self._running.values()))


__all__ = ['ANALYZING', 'CheckProgress', 'CheckTimer', 'DoctorTimes']
