"""One blocking step: the shared loader while it runs, then its result once."""
from __future__ import annotations

import time

from daecore.term.capabilities import _resolve
from daecore.term.events import _OBSERVER, _OUTPUT, ProgressEvent, _notify
from daecore.term.formatting import fmt_secs, measured
from daecore.term.live_region import _active_lifecycle_flow
from daecore.term.live_row import RowUse, Shown
from daecore.term.rendering import step
from daecore.term.running import Running
from daecore.term.safety import safe_text
from daecore.term.verdicts import _mark_interrupt_receipt

CANCELLED = frozenset({'cancel', 'cancelled', 'interrupted'})


class _Task:
    """A transient loader for one blocking step with a single settled result."""

    def __init__(self, label: str, *, bar_factory, stream=None) -> None:
        self.label = safe_text(label)
        self._s = _OUTPUT.get() or _resolve(stream)
        self._t0 = 0.0
        self._done = False
        self._in_flow = False
        self._use: RowUse | None = None
        self._shown: Shown | None = None
        self._note = ''
        self._bar_factory = bar_factory
        self._bar = None
        self._observer = _OBSERVER.get()

    def __enter__(self) -> _Task:
        self._t0 = time.monotonic()
        event = ProgressEvent(self.label)
        _notify(self._observer, event)
        self._in_flow = _active_lifecycle_flow(self._s) is not None
        self._use = RowUse(self._s, began=self._t0)
        self._shown = Shown(self._use.row, Running(event, began=self._t0))
        try:
            self._shown.__enter__()
        except BaseException:
            # An interrupted entry never reaches __exit__, so the row ends here.
            self._use.close()
            raise
        return self

    def _leave_row(self) -> None:
        self._end_measure()
        try:
            self._shown.__exit__()
        finally:
            self._use.close()

    def stop(
        self,
        status: str = 'ok',
        *,
        detail: str | None = None,
        path: str | None = None,
        fix: str | None = None,
    ) -> None:
        """End the loader and report its result once. Inside a flow only a problem gets a row."""
        if self._done:
            return
        self._done = True
        elapsed = fmt_secs(time.monotonic() - self._t0) if status != 'skip' else None
        self._leave_row()
        if status in CANCELLED:
            if not self._in_flow:
                step('skip', self.label, detail=detail or 'cancelled', elapsed=elapsed, path=path, fix=fix, stream=self._s)
                _mark_interrupt_receipt()
        elif status != 'ok' or not self._in_flow:
            step(status, self.label, detail=detail, elapsed=elapsed, path=path, fix=fix, stream=self._s)

    def measure(self, done: int, total: int, *, unit: str | None = None) -> None:
        """Show a known amount of work as a bar while some of it remains."""
        if self._done:
            return
        if total <= 0 or done >= total:
            self._end_measure()
            return
        if not self._in_flow:
            self.set_note(measured(done, total, unit=unit))
            return
        if self._bar is None:
            self._bar = self._bar_factory(self.label, total, stream=self._s, unit=unit, started=self._t0)
            self._bar.__enter__()
        self._bar.update(done)

    def _end_measure(self) -> None:
        bar, self._bar = self._bar, None
        if bar is not None:
            bar.close()

    def set_note(self, text: str) -> None:
        """Update transient detail within the existing live row."""
        text = safe_text(text or '').strip()
        if text == self._note or self._done:
            return
        if self._in_flow:
            self._end_measure()
        self._note = text
        event = ProgressEvent(self.label, note=text)
        _notify(self._observer, event)
        if self._shown is not None:
            self._shown.update(event)

    def __exit__(self, exc_type, exc, tb) -> None:
        interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        try:
            self.stop(
                'interrupted' if interrupted else 'fail' if exc_type else 'ok',
                detail='failed' if exc_type is not None and not interrupted else None,
            )
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
