"""Report work through one progress event and one active terminal display."""

from __future__ import annotations

import sys
import threading
import time
from contextlib import suppress

from daecore.term.capabilities import LiveDimensions, use_color, use_unicode
from daecore.term.lifecycle import _mark_interrupt_receipt
from daecore.term.live_region import (
    _LIVE_RENDERERS,
    _acquire_live,
    _active_lifecycle_flow,
    _release_live,
    _resume_lifecycle_flow,
    _stop_renderer,
    _suspend_lifecycle_flow,
)
from daecore.term.loader import Hold, appear_at
from daecore.term.rendering import (
    _fmt_eta_coarse,
    fmt_secs,
    measured,
    step,
)
from daecore.term.safety import safe_text

from .eta import Estimate
from .events import (
    _OBSERVER,
    _OUTPUT,
    ProgressEvent,
    _is_tty,
    _notify,
    observe_progress,
    progress_output,
)
from .rows import _bar_row, _count_row, _start_rich_bar
from .tasks import _Task

__all__ = ['Progress', 'ProgressEvent', 'observe_progress', 'progress_output', 'task']


def task(label: str, *, stream=None) -> _Task:
    """Show a transient loader for a blocking step and settle its result once."""
    return _Task(label, stream=stream, bar_factory=Progress)


class Progress:
    """Report physical counts and optionally estimate remaining time from weighted work."""

    def __init__(
        self,
        label: str,
        total: int | None,
        *,
        stream=None,
        width: int = 24,
        min_interval: float = 0.2,
        eta_min_elapsed: float = 8.0,
        eta_min_updates: int = 3,
        show_eta: bool = True,
        work_total: int | None = None,
        counts: bool = True,
        unit: str | None = None,
        tally: str | None = None,
        heading: tuple[str, str | None] | None = None,
        settle: bool = True,
        started: float | None = None,
    ) -> None:
        self.label = safe_text(label).strip()
        if (total is None) != (tally is not None):
            raise ValueError('a running count needs total=None and its tally word')
        self.tally = safe_text(tally) if tally is not None else None
        self.heading = (
            (safe_text(heading[0]), safe_text(heading[1]) if heading[1] else None)
            if heading is not None
            else None
        )
        self._place = ''
        self._repaint: threading.Timer | None = None
        self._last_note_render = 0.0
        self._settle = bool(settle)
        self.total = 0 if total is None else max(0, int(total))
        # Display physical items; optionally estimate time from their unequal costs.
        self._work_total = self.total if work_total is None else max(0, int(work_total))
        self._work_done = 0
        self.stream = _OUTPUT.get() or (stream if stream is not None else sys.stderr)
        # Each frame fits the current width; all text remains available on resize.
        self._width = LiveDimensions(self.stream)
        self._requested_width = width
        self.width = max(6, width)
        self.min_interval = min_interval
        self.eta_min_elapsed = max(0.0, float(eta_min_elapsed))
        self.eta_min_updates = max(1, int(eta_min_updates))
        self.show_eta = bool(show_eta)
        self.counts = bool(counts)
        self.unit = unit
        # A bar that takes over a loader's wait under the same label keeps its time.
        self._start = time.monotonic() if started is None else started
        self._last_render = 0.0
        self._last_frame_key: tuple[int, str, int] | None = None
        self._done = 0
        self._estimate = Estimate(self._work_total, self.eta_min_elapsed, self.eta_min_updates)
        self._note = ''
        self._closed = False
        self._tty = _is_tty(self.stream)
        self._color_tty = self._tty and use_color(self.stream) and use_unicode(self.stream)
        self._rich = None
        self._flow = None
        self._borrowed_live = False
        self._plain_flow = None
        self._reveal = None
        self._hold = None
        self._observer = _OBSERVER.get()

    @property
    def _eta_seconds(self) -> float | None:
        return self._estimate.seconds

    @property
    def _eta_epochs(self) -> int:
        return self._estimate.epochs

    def rebaseline_eta(self) -> None:
        """Discard earlier throughput when the work or its cost changes."""
        self._estimate.restart(time.monotonic() - self._start, self._work_done)

    def _eta(self, elapsed: float) -> str:
        if not self.show_eta or self.tally is not None:
            return ''
        remaining = self._estimate.update(
            elapsed, self._work_done, complete=self._done >= self.total
        )
        return '' if remaining is None else _fmt_eta_coarse(remaining)

    def _appear_at(self) -> float:
        """When the bar may first draw: once its wait has run a second, or at
        once inside a flow whose live row already shows."""
        if self._flow is not None and self._plain_flow is None:
            return self._flow._appear_at()
        return appear_at(self._start)

    def _render_line(self, eta: str) -> str:
        """Static (plain-TTY) frame of the shared bar row, without animation."""
        elapsed = fmt_secs(time.monotonic() - self._start)
        if self.tally is not None:
            return _count_row(
                self.label,
                self._done,
                self.tally,
                width=self._width.read(),
                mark='',
                elapsed=elapsed,
                place=self._place,
                note=self._note,
                heading=self.heading,
                stream=self.stream,
            )
        return _bar_row(
            self.label,
            self._done,
            self.total,
            width=self._width.read(),
            cells=self._requested_width,
            eta=eta,
            note=self._note,
            place=self._place,
            heading=self.heading,
            elapsed=elapsed,
            counts=self.counts,
            unit=self.unit,
            stream=self.stream,
        )

    def _frame_key(self) -> tuple[int, str, int]:
        """What a plain frame changes with: its tenth of the work, its note and the width."""
        tenth = self._done * 100 // self.total // 10 if self.total else 0
        return tenth, self._note, self._width.read()

    def _held_frame(self) -> str:
        """The plain frame written when the bar's first second ends."""
        self._last_render = time.monotonic()
        self._last_frame_key = self._frame_key()
        return self._render_line('') + '\n'

    def _event(self) -> ProgressEvent:
        return ProgressEvent(
            self.label,
            self._done,
            None if self.tally is not None else self.total,
            self._note,
            self.unit,
            self.tally,
            self._place,
            self.heading,
        )

    def _needs_renderer(self) -> bool:
        if self._rich is not None:
            renderer, _ = self._rich
            # A stopped but registered renderer is paused. A failed resume still owns its slot.
            if renderer.live.is_started or _LIVE_RENDERERS.get(id(self.stream)) is renderer:
                return False
            self._rich = None
            return True
        if self._flow is not None or _acquire_live(self.stream):
            return True
        self._color_tty = self._tty = False
        return False

    def _abandon_renderer(self):
        self._rich = None
        if self._borrowed_live:
            self._borrowed_live = False
            with suppress(BaseException):
                self._flow._reclaim_live_region()
        else:
            _release_live(self.stream)
        if self._flow is None:
            self._color_tty = self._tty = False

    def _ensure_rich(self) -> None:
        if self._closed or not self._needs_renderer():
            return
        try:
            if self._flow is not None:
                self._borrowed_live = True
                if not self._flow._lend_live_region():
                    self._borrowed_live = False
                    return
            shown_at = self._appear_at()
            self._rich = _start_rich_bar(
                self.stream,
                self.label,
                self.total,
                self.width,
                started=self._start,
                appear_at=shown_at,
                counts=self.counts,
                unit=self.unit,
                tally=self.tally,
                heading=self.heading,
            )
            self._schedule_reveal(shown_at)
        except BaseException as exc:
            self._abandon_renderer()
            if not isinstance(exc, Exception):
                raise

    def _refresh_active(self) -> None:
        if self._closed or self._rich is None:
            return
        renderer, _ = self._rich
        if renderer.live.is_started:
            with suppress(Exception):
                renderer.refresh()

    def _schedule_reveal(self, at: float) -> None:
        """Reveal a slow first batch without waiting for the next update."""
        delay = at - time.monotonic()
        if delay <= 0 or self._reveal is not None:
            return

        def reveal() -> None:
            # A timer can wake just before the clock the row reads reaches `at`; a repaint then
            # draws the row blank, and no later repaint comes until the next update.
            while (left := at - time.monotonic()) > 0:
                time.sleep(left)
            self._refresh_active()

        self._reveal = threading.Timer(delay, reveal)
        self._reveal.daemon = True
        self._reveal.start()

    def _publish(self) -> bool:
        """Deliver the same event to observers and any flow that owns the display."""
        event = self._event()
        _notify(self._observer, event)
        if self._closed:
            return True
        return self._flow is not None and self._flow._update_progress(event)

    def set_note(self, text: str) -> None:
        """Change or clear the transient note without writing it into a captured log."""
        text = safe_text(text or '').strip()
        if self._closed or text == self._note:
            return
        self._note = text
        self._detail_changed()

    def set_place(self, text: str) -> None:
        """Show the current location on the same row as the measured work."""
        text = safe_text(text or '').strip()
        if self._closed or text == self._place:
            return
        self._place = text
        self._detail_changed()

    def _detail_changed(self) -> None:
        if self._publish() or self._rich is None:
            return
        renderer, task_id = self._rich
        with suppress(Exception):
            renderer.update(task_id, note=self._note, place=self._place)
            if self.tally is None:
                self._repaint_soon()

    def _repaint_soon(self) -> None:
        """Keep the last change visible even when updates arrive faster than repaints."""
        wait = 0.1 - (time.monotonic() - self._last_note_render)
        if wait > 0:
            if self._repaint is None:
                self._repaint = threading.Timer(wait, self._repaint_now)
                self._repaint.daemon = True
                self._repaint.start()
            return
        self._repaint_now()

    def _repaint_now(self) -> None:
        self._repaint = None
        self._last_note_render = time.monotonic()
        self._refresh_active()

    def _set_counts(self, done: int, work_done: int | None):
        if self.tally is not None:
            self._done = max(0, int(done))
        else:
            self._done = min(int(done), self.total)
            self._work_done = min(
                self._work_total, self._done if work_done is None else int(work_done)
            )

    @property
    def _has_work(self):
        return self.total > 0 or self.tally is not None

    def update(self, done: int, *, work_done: int | None = None) -> None:
        if self._closed or not self._has_work:
            return
        self._set_counts(done, work_done)
        owned = self._publish()
        if self._closed:
            return
        now = time.monotonic()
        eta = self._eta(now - self._start)
        if not owned:
            self._render(now, eta)

    def _render(self, now: float, eta: str):
        if self._flow is not None and not self._flow._live and self._plain_flow is None:
            return
        if self._color_tty and self._update_live(eta):
            return
        if self._tty:
            self._update_plain(now, eta)

    def _update_live(self, eta: str) -> bool:
        self._ensure_rich()
        if self._rich is None:
            # A failed bar leaves its lifecycle spinner in charge.
            return self._flow is not None
        rp, task_id = self._rich
        with suppress(Exception):
            if self.tally is not None:
                rp.update(task_id, count=self._done, place=self._place, note=self._note)
            else:
                rp.update(
                    task_id, completed=self._done, place=self._place, note=self._note, eta=eta
                )
                rp.refresh()
        return True

    def _hold_plain_frame(self):
        if self._hold is None and not self._last_render:
            self._hold = Hold(self.stream, self._held_frame, at=self._appear_at())
            self._hold.start()

    def _update_plain(self, now: float, eta: str) -> None:
        if self.tally is not None or now < self._appear_at():
            self._hold_plain_frame()
            return
        if self._hold is not None:
            self._hold.cancel()
            self._hold = None
        frame_key = self._frame_key()
        is_final = self._done == self.total
        if not is_final and (
            frame_key == self._last_frame_key or now - self._last_render < self.min_interval
        ):
            return
        self._last_render = now
        self._last_frame_key = frame_key
        line = self._render_line(eta)
        # Without cursor control a wrapped frame cannot be erased safely.
        # Keep complete, sparse snapshots instead of overwriting one row.
        self.stream.write(line + '\n')
        self.stream.flush()

    def _stop_display(self) -> None:
        if self._reveal is not None:
            self._reveal.cancel()
        if self._repaint is not None:
            self._repaint.cancel()
        if self._hold is not None:
            self._hold.cancel()
            self._hold = None
        if self._rich is not None:
            rp, _ = self._rich
            self._rich = None
            try:
                _stop_renderer(self.stream, rp)
            finally:
                if self._flow is None:
                    _release_live(self.stream)

    def _return_display(self, flow) -> None:
        self._flow = None
        if self._plain_flow is not None:
            _resume_lifecycle_flow(self._plain_flow)
            self._plain_flow = None
            return
        try:
            flow._end_activity()
        finally:
            if self._borrowed_live:
                self._borrowed_live = False
                flow._reclaim_live_region()

    def _settled_detail(self, interrupted: bool, status: str) -> str | None:
        if interrupted:
            return 'cancelled'
        if status == 'fail':
            return 'failed'
        if self.tally is not None:
            return f'{self._done:,} {self.tally}'
        return measured(self._done, self.total, unit=self.unit) if self.counts else None

    def close(self, status: str = 'ok') -> None:
        if self._closed:
            return
        self._closed = True
        flow = self._flow
        try:
            self._stop_display()
        finally:
            if flow is not None:
                self._return_display(flow)
        self._finish(status, flow)

    def _finish(self, status, flow):
        if not self._has_work:
            return
        elapsed = fmt_secs(time.monotonic() - self._start)
        interrupted = status in {'cancel', 'cancelled', 'interrupted'}
        if flow is not None:
            if status != 'ok' and not interrupted:
                step(
                    status,
                    self.label.strip(),
                    detail=('failed' if status == 'fail' else None),
                    elapsed=elapsed,
                    stream=self.stream,
                )
            return
        if status == 'ok' and not self._settle:
            return
        step(
            'skip' if interrupted else status,
            self.label,
            detail=self._settled_detail(interrupted, status),
            elapsed=elapsed,
            stream=self.stream,
        )
        if interrupted:
            _mark_interrupt_receipt()

    def __enter__(self) -> Progress:
        self._flow = _active_lifecycle_flow(self.stream)
        if self._flow is not None:
            if self._tty and not self._color_tty and not self._flow._suspended:
                # The plain bar prints its own sparse frames. Hold back the flow's loader.
                self._plain_flow = _suspend_lifecycle_flow(self.stream)
            else:
                self._flow._begin_activity(self.label.strip())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        try:
            self.close('interrupted' if interrupted else 'fail' if exc_type else 'ok')
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
