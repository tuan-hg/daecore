"""How long each part of a Doctor run takes, and the live row that shows it."""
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
    """One running check: it says how much of its planned work is done, and keeps when it began and ended."""

    def __init__(self, run: CheckTimes, health, work_units: int) -> None:
        self.health, self.share = health, 0.0
        self._run, self._work_units, self._started = run, work_units, time.monotonic()

    def update(self, done: int) -> None:
        self.share = done / self._work_units
        self._run._draw()

    def end(self) -> None:
        self._run._ended(self, self._started)


class CheckTimes:
    """How long each part of a run takes, for its log entry. Nothing is shown.

    Checks may run at the same time, each through its own :class:`CheckTimer`. The runner calls :meth:`checks`
    and :meth:`saving`; whoever starts the run calls the rest.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phase: tuple[str, float] | None = None
        self._phases: dict[str, float] = {}
        self._running: list[CheckTimer] = []
        self._spans: dict[str, tuple[float, float]] = {}

    def reading(self) -> None:
        """Doctor reads the installation and plans its checks."""
        self._enter('reading')

    def saving(self) -> None:
        """The results count and are being kept."""
        self._enter('saving')

    def stop(self) -> None:
        """The run has its result, or its failure."""
        self._enter(None)

    @contextmanager
    def checks(self, _count: int) -> Iterator[CheckTimes]:
        """Run the checks inside. The comparison follows them at once."""
        self._enter(None)
        yield self
        self._enter('comparing')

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

    def _enter(self, phase: str | None) -> None:
        """Begin ``phase``, or none, and keep how long the one before it took."""
        now = time.monotonic()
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
        """A check began, moved or ended; a display shows it here."""


class CheckProgress(CheckTimes):
    """Doctor's live row: what it does before its checks, one bar that counts them, and what it does after them.

    The bar counts finished checks, and its fill includes the measured work of
    checks that still run, so a long check moves it. Beneath it stand the areas
    that still run.
    """

    def __init__(self, stream=None) -> None:
        super().__init__()
        self._stream = stream or sys.stdout
        self._task = None
        self._bar = None

    @contextmanager
    def checks(self, count: int) -> Iterator[CheckProgress]:
        """Count this many checks as they end."""
        bar = self._bar = term.Progress('Running the checks', count, tally='checks', stream=self._stream, settle=False)
        bar.__enter__()
        try:
            with super().checks(count):
                yield self
        finally:
            with self._lock:
                self._bar = None
            # The command reports any failure itself, so the bar only clears.
            bar.close()

    def _enter(self, phase: str | None) -> None:
        """Name ``phase`` on the row, or leave it to the bar."""
        before, self._task = self._task, term.task(_PHASES[phase], stream=self._stream) if phase else None
        # The next row stands before this one goes, so the screen is never without one.
        if self._task is not None:
            self._task.__enter__()
        if before is not None:
            before.stop()
        super()._enter(phase)

    def _draw(self) -> None:
        with self._lock:
            if self._bar is None:
                return
            ended = len(self._spans)
            areas = dict.fromkeys(timer.health.area.value for timer in self._running)
            self._bar.set_place(' · '.join(areas))
            self._bar.update(ended, filled=ended + sum(timer.share for timer in self._running))


__all__ = ['CheckProgress', 'CheckTimer', 'CheckTimes', 'DoctorTimes']
