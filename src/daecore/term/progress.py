"""Measured work: one event for its row and its observers, then one settled row."""
from __future__ import annotations

import sys
import time

from daecore.term.eta import Estimate
from daecore.term.events import (
    _OBSERVER,
    _OUTPUT,
    ProgressEvent,
    _notify,
    observe_progress,
    progress_output,
)
from daecore.term.formatting import fmt_secs, measured
from daecore.term.live_region import _active_lifecycle_flow
from daecore.term.live_row import RowUse, Shown
from daecore.term.rendering import step
from daecore.term.running import Running
from daecore.term.safety import safe_text
from daecore.term.tasks import CANCELLED, _Task
from daecore.term.verdicts import _mark_interrupt_receipt

__all__ = ['Progress', 'ProgressEvent', 'observe_progress', 'progress_output', 'task']


def task(label: str, *, stream=None) -> _Task:
    """Show a transient loader for a blocking step and settle its result once."""
    return _Task(label, stream=stream, bar_factory=Progress)


class Progress:
    """Report physical counts, and the time that remains once they arrive steadily."""

    def __init__(
        self,
        label: str,
        total: int | None,
        *,
        stream=None,
        eta_min_elapsed: float = 8.0,
        eta_min_updates: int = 3,
        show_eta: bool = True,
        counts: bool = True,
        unit: str | None = None,
        tally: str | None = None,
        heading: tuple[str, str | None] | None = None,
        settle: bool = True,
        started: float | None = None,
    ) -> None:
        if (total is None) != (tally is not None):
            raise ValueError('a running count needs total=None and its tally word')
        self.label = safe_text(label).strip()
        self.tally = safe_text(tally) if tally is not None else None
        self.heading = (safe_text(heading[0]), safe_text(heading[1]) if heading[1] else None) if heading else None
        self.total = 0 if total is None else max(0, int(total))
        self.stream = _OUTPUT.get() or (stream if stream is not None else sys.stderr)
        self.show_eta = bool(show_eta) and tally is None
        self.counts, self.unit = bool(counts), unit
        self._settle = bool(settle)
        # A bar that takes over a loader's wait under the same label keeps its time.
        self._start = time.monotonic() if started is None else started
        self._done = 0
        self._place = self._note = ''
        self._estimate = Estimate(self.total, max(0.0, float(eta_min_elapsed)), max(1, int(eta_min_updates)))
        self._closed = False
        self._in_flow = False
        self._use: RowUse | None = None
        self._shown: Shown | None = None
        self._observer = _OBSERVER.get()

    @property
    def _has_work(self) -> bool:
        return self.total > 0 or self.tally is not None

    @property
    def _eta_seconds(self) -> float | None:
        return self._estimate.seconds

    @property
    def _eta_epochs(self) -> int:
        return self._estimate.epochs

    def _event(self) -> ProgressEvent:
        return ProgressEvent(self.label, self._done, None if self.tally is not None else self.total, self._note, self.unit,
                             self.tally, self._place, self.heading, self._estimate.seconds,
                             self.counts)

    def _show(self) -> None:
        """Give the row its first event, whether or not the bar was entered as a context."""
        self._in_flow = _active_lifecycle_flow(self.stream) is not None
        self._use = RowUse(self.stream, began=self._start)
        self._shown = Shown(self._use.row, Running(self._event(), began=self._start))
        try:
            self._shown.__enter__()
        except BaseException:
            self._leave_row()
            raise

    def _leave_row(self) -> None:
        shown, self._shown = self._shown, None
        try:
            if shown is not None:
                shown.__exit__()
        finally:
            if self._use is not None:
                self._use.close()

    def _publish(self) -> None:
        """Deliver the same event to the observer and to the row."""
        event = self._event()
        _notify(self._observer, event)
        if not self._closed and self._shown is not None:
            self._shown.update(event)

    def set_note(self, text: str) -> None:
        """Change or clear the transient note without writing it into a captured log."""
        text = safe_text(text or '').strip()
        if not self._closed and text != self._note:
            self._note = text
            self._publish()

    def set_place(self, text: str) -> None:
        """Show the current location on the same row as the measured work."""
        text = safe_text(text or '').strip()
        if not self._closed and text != self._place:
            self._place = text
            self._publish()

    def update(self, done: int) -> None:
        if self._closed or not self._has_work:
            return
        self._done = max(0, int(done)) if self.tally is not None else min(int(done), self.total)
        if self.show_eta:
            self._estimate.update(time.monotonic() - self._start, self._done, complete=self._done >= self.total)
        if self._shown is None:
            self._show()
        self._publish()

    def _settled_detail(self) -> str | None:
        if self.tally is not None:
            return f'{self._done:,} {self.tally}'
        return measured(self._done, self.total, unit=self.unit) if self.counts else None

    def close(self, status: str = 'ok') -> None:
        if self._closed:
            return
        self._closed = True
        self._leave_row()
        if self._has_work:
            self._report(status, fmt_secs(time.monotonic() - self._start))

    def _report(self, status: str, elapsed: str) -> None:
        """The settled row. Inside a flow only a failure gets one."""
        failed = {'fail': 'failed'}.get(status)
        if status in CANCELLED:
            if not self._in_flow:
                step('skip', self.label, detail='cancelled', elapsed=elapsed, stream=self.stream)
                _mark_interrupt_receipt()
        elif status != 'ok':
            step(status, self.label, detail=failed or (None if self._in_flow else self._settled_detail()),
                 elapsed=elapsed, stream=self.stream)
        elif self._settle and not self._in_flow:
            step(status, self.label, detail=self._settled_detail(), elapsed=elapsed, stream=self.stream)

    def __enter__(self) -> Progress:
        if self._has_work:
            self._show()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        try:
            self.close('interrupted' if interrupted else 'fail' if exc_type else 'ok')
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
