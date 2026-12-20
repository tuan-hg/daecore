"""Report blocking steps and lend their live row to measured work."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from daecore.term.capabilities import _resolve, use_color, use_unicode
from daecore.term.lifecycle import _mark_interrupt_receipt, _start_state_line
from daecore.term.live_region import (
    _acquire_live,
    _active_lifecycle_flow,
    _release_live,
    _stop_renderer,
)
from daecore.term.loader import Hold, appear_at, plain_line
from daecore.term.rendering import (
    fmt_secs,
    measured,
    step,
)
from daecore.term.safety import safe_text

from .events import _OBSERVER, _OUTPUT, ProgressEvent, _is_tty, _notify

if TYPE_CHECKING:
    from . import Progress


class _Task:
    """A transient loader for one blocking step with a single settled result."""

    def __init__(self, label: str, *, stream=None) -> None:
        self.label = safe_text(label)
        self._s = _OUTPUT.get() or _resolve(stream)
        self._t0 = 0.0
        self._done = False
        self._animate = use_color(self._s) and use_unicode(self._s)
        self._rich = None
        self._flow = None
        self._hold = None
        self._note = ''
        self._bar: Progress | None = None
        self._observer = _OBSERVER.get()

    def __enter__(self) -> _Task:
        self._t0 = time.monotonic()
        _notify(self._observer, ProgressEvent(self.label))
        self._flow = _active_lifecycle_flow(self._s)
        if self._flow is not None:
            self._flow._begin_activity(self.label)
            return self
        self._start_loader()
        return self

    def _start_loader(self) -> None:
        if self._animate and _acquire_live(self._s):
            try:
                self._rich = _start_state_line(
                    self._s, label=self.label, appear_at=appear_at(self._t0)
                )
            except BaseException as exc:
                _release_live(self._s)
                if not isinstance(exc, Exception):
                    raise
        if self._rich is None and _is_tty(self._s):
            # An interactive reader needs a sign of life once the step passes
            # its first second; a log receives only the settled row.
            self._hold = Hold(
                self._s, plain_line(self.label, None, self._s), at=appear_at(self._t0)
            )
            try:
                self._hold.start()
            except BaseException:
                # An interrupted entry never reaches __exit__, so the hold ends here.
                self._hold.cancel()
                raise

    def stop(
        self,
        status: str = 'ok',
        *,
        detail: str | None = None,
        path: str | None = None,
        fix: str | None = None,
    ) -> None:
        """End the spinner and report its result once."""
        if self._done:
            return
        self._end_measure()
        self._done = True
        if self._hold is not None:
            self._hold.cancel()
            self._hold = None
        elapsed = fmt_secs(time.monotonic() - self._t0)
        interrupted = status in {'cancel', 'cancelled', 'interrupted'}
        if self._flow is not None:
            flow = self._flow
            self._flow = None
            flow._end_activity()
            if status != 'ok' and not interrupted:
                step(
                    status,
                    self.label,
                    detail=detail,
                    elapsed=(elapsed if status != 'skip' else None),
                    path=path,
                    fix=fix,
                    stream=self._s,
                )
            return
        if self._rich is not None:
            rp, _ = self._rich
            try:
                _stop_renderer(self._s, rp)
            finally:
                _release_live(self._s)
                self._rich = None
        step(
            'skip' if interrupted else status,
            self.label,
            detail=(detail or 'cancelled' if interrupted else detail),
            elapsed=(elapsed if status != 'skip' else None),
            path=path,
            fix=fix,
            stream=self._s,
        )
        if interrupted:
            _mark_interrupt_receipt()

    def measure(self, done: int, total: int, *, unit: str | None = None) -> None:
        """A lifecycle row can loan its place to a bar while a known amount of work remains."""
        from . import Progress

        if self._done:
            return
        if total <= 0 or done >= total:
            self._end_measure()
            return
        if self._flow is None:
            self.set_note(measured(done, total, unit=unit))
            return
        if self._bar is None:
            self._bar = Progress(self.label, total, stream=self._s, unit=unit, started=self._t0)
            self._bar.__enter__()
        self._bar.update(done)

    def _end_measure(self) -> None:
        if self._bar is not None:
            bar, self._bar = self._bar, None
            bar.close()

    def set_note(self, text: str) -> None:
        """Update transient detail within the existing live region."""
        text = safe_text(text or '').strip()
        if text == self._note or self._done:
            return
        if self._flow is not None:
            self._end_measure()
        self._note = text
        _notify(self._observer, ProgressEvent(self.label, note=text))
        if self._flow is not None:
            self._flow._update_activity(text or None)
        elif self._rich is not None:
            rp, task_id = self._rich
            try:
                rp.update(task_id, detail=text or None)
                rp.refresh()
            except Exception:  # noqa: BLE001 - a note cannot break the work
                pass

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


def task(label: str, *, stream=None) -> _Task:
    """Show a transient loader for a blocking step and settle its result once."""
    return _Task(label, stream=stream)
