"""Estimate remaining time from weighted work within a stable period."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Estimate:
    total: int
    min_elapsed: float = 8.0
    min_updates: int = 3
    seconds: float | None = None
    epochs: int = 0
    _start: float = 0.0
    _baseline: int = 0
    _last_done: int = 0
    _finish: float | None = None
    _hidden: bool = False
    _predictions: list[float] = field(default_factory=list)

    def restart(self, elapsed: float, done: int) -> None:
        self._start = elapsed
        self._baseline = done
        self._predictions.clear()
        self._finish = None
        self._hidden = False
        self.seconds = None
        self.epochs += 1

    def update(self, elapsed: float, done: int, *, complete: bool) -> float | None:
        self.seconds = None
        advanced = done > self._last_done
        if advanced:
            self._last_done = done
        if complete:
            return None
        if advanced:
            self._sample(elapsed, done)
        if self._finish is None:
            self._finish = self._stable_finish(elapsed)
        if self._finish is None:
            return None
        # A hidden deadline can still expire. Start a fresh estimate before checking visibility.
        if elapsed >= self._finish:
            self.restart(elapsed, done)
        elif not self._hidden:
            self.seconds = self._finish - elapsed
        return self.seconds

    def _sample(self, elapsed: float, done: int) -> None:
        if elapsed <= self._start or done <= self._baseline:
            return
        span = (self.total - self._baseline) / (done - self._baseline)
        projected = self._start + (elapsed - self._start) * span
        self._predictions.append(projected)
        del self._predictions[: -max(4, self.min_updates + 1)]
        if self._finish is None:
            return
        self._finish = min(self._finish, projected)
        if projected > self._finish * 1.25:
            self._hidden = True
        elif projected <= self._finish * 1.10:
            self._hidden = False

    def _stable_finish(self, elapsed: float) -> float | None:
        if elapsed - self._start < self.min_elapsed or len(self._predictions) <= self.min_updates:
            return None
        recent = self._predictions[-self.min_updates :]
        low, high = min(recent), max(recent)
        return high if low > 0 and high / low <= 1.35 else None
