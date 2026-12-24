"""Doctor's live row while it works, and how long each part took."""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

from daecore import term

# What Doctor does around its checks, by the name its times use.
_PHASES = {'reading': 'Reading the installation', 'comparing': 'Making sure nothing changed',
           'saving': 'Saving the results'}


@dataclass(frozen=True, slots=True)
class DoctorTimes:
    """How long a Doctor run took, in seconds.

    ``spans`` holds when each check began and ended, by health id, on one
    clock, so checks that ran at the same time overlap. ``phases`` holds
    the work around the checks: ``reading`` before them, then ``comparing``
    and ``saving``.
    """

    spans: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    phases: Mapping[str, float] = field(default_factory=dict)


class CheckTimer:
    """One running check: it moves the bar by its share of the work it planned, and keeps when it began and ended."""

    def __init__(self, progress: CheckProgress, health, work_units: int) -> None:
        self.health, self.share = health, 0.0
        self._progress, self._work_units, self._started = progress, work_units, time.monotonic()

    def update(self, done: int) -> None:
        self.share = done / self._work_units
        self._progress._draw()

    def end(self) -> None:
        self._progress._ended(self, self._started)


class CheckProgress:
    """Doctor's live row: what it does before its checks, one bar that counts them, and what it does after them.

    The bar counts finished checks, and its fill includes the measured work of
    checks that still run, so a long check moves it. Beneath it stand the areas
    that still run. Checks may run at the same time, each through its own
    :class:`CheckTimer`. The runner calls :meth:`checks` and :meth:`saving`;
    the command calls the rest.
    """

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout
        self._lock = threading.Lock()
        self._task = None
        self._phase: tuple[str, float] | None = None
        self._phases: dict[str, float] = {}
        self._bar = None
        self._running: list[CheckTimer] = []
        self._spans: dict[str, tuple[float, float]] = {}

    def reading(self) -> None:
        """Show that Doctor reads the installation and plans its checks."""
        self._show('reading')

    def saving(self) -> None:
        """Show that the results count and are being kept."""
        self._show('saving')

    def stop(self) -> None:
        """Clear the row: the command has its result, or its failure."""
        self._show(None)

    @contextmanager
    def checks(self, count: int) -> Iterator[CheckProgress]:
        """Count this many checks as they end. The comparison follows them at once."""
        bar = self._bar = term.Progress('Running the checks', count, tally='checks', stream=self._stream, settle=False)
        bar.__enter__()
        self._show(None)
        try:
            yield self
            self._show('comparing')
        finally:
            with self._lock:
                self._bar = None
            # The command reports any failure itself, so the bar only clears.
            bar.close()

    def begin(self, health, plan) -> CheckTimer:
        """Start timing one check, which reports its own work to the timer."""
        timer = CheckTimer(self, health, plan.work_units)
        with self._lock:
            self._running.append(timer)
        self._draw()
        return timer

    def times(self) -> DoctorTimes:
        with self._lock:
            return DoctorTimes(dict(self._spans), dict(self._phases))

    def _show(self, phase: str | None) -> None:
        """Name ``phase`` on the row, or leave it to the bar, and keep how long the phase before it took."""
        before, self._task = self._task, term.task(_PHASES[phase], stream=self._stream) if phase else None
        now = time.monotonic()
        # The next row stands before this one goes, so the screen is never without one.
        if self._task is not None:
            self._task.__enter__()
        if before is not None:
            before.stop()
        if self._phase is not None:
            name, began = self._phase
            self._phases[name] = now - began
        self._phase = (phase, now) if phase else None

    def _ended(self, timer: CheckTimer, started: float) -> None:
        with self._lock:
            self._spans[timer.health.health_id] = (started, time.monotonic())
            self._running.remove(timer)
        self._draw()

    def _draw(self) -> None:
        with self._lock:
            if self._bar is None:
                return
            ended = len(self._spans)
            areas = dict.fromkeys(timer.health.area.value for timer in self._running)
            self._bar.set_place(' · '.join(areas))
            self._bar.update(ended, filled=ended + sum(timer.share for timer in self._running))


__all__ = ['CheckProgress', 'CheckTimer', 'DoctorTimes']
