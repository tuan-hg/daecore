"""Live work indicators: the shared loader and the shared progress bar.

Each renders on a capable TTY as one transient Rich region. Captured output
receives only the settled row, so a log reads like the finished screen.
Region ownership comes from :mod:`daecore.term.live_region`; settled rows
render through ``step``.
"""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

from daecore.term.capabilities import LiveDimensions, _resolve, glyph, style, use_color, use_unicode
from daecore.term.lifecycle import _mark_interrupt_receipt, _start_state_line
from daecore.term.live_region import (
    _LIVE_RENDERERS,
    _acquire_live,
    _active_lifecycle_flow,
    _release_live,
    _resume_lifecycle_flow,
    _start_renderer,
    _stop_renderer,
    _suspend_lifecycle_flow,
)
from daecore.term.loader import LABEL_COLUMN, Hold, appear_at, frame, plain_line, working
from daecore.term.rendering import (
    _bar,
    _fmt_eta_coarse,
    _timed,
    _visible_len,
    _wrap_row,
    fmt_secs,
    measured,
    step,
)
from daecore.term.safety import safe_text

# Work with no terminal, such as a daemon rebuild, still reports its measured
# progress: the observer receives each loader's and bar's ProgressEvent.
_OBSERVER: ContextVar = ContextVar('daecore_progress_observer', default=None)


@dataclass(frozen=True)
class ProgressEvent:
    """One moment of a loader or bar, as observers and full-screen owners receive it.

    ``done`` and ``total`` are None for a loader; a counting bar has ``done``
    and its ``tally`` word but no ``total``. ``place`` is where the work is,
    such as the file being read, and ``heading`` the ``(title, detail)`` of
    what it works on, such as a workspace.
    """

    label: str
    done: int | None = None
    total: int | None = None
    note: str = ''
    unit: str | None = None
    tally: str | None = None
    place: str = ''
    heading: tuple[str, str | None] | None = None


_OUTPUT: ContextVar = ContextVar('daecore_progress_output', default=None)


@contextmanager
def progress_output(stream):
    """Route nested loaders and bars to this stream while keeping diagnostics on stderr."""
    token = _OUTPUT.set(stream)
    try:
        yield
    finally:
        _OUTPUT.reset(token)


@contextmanager
def observe_progress(callback):
    """Send this context's progress to ``callback(event)``, a :class:`ProgressEvent`.

    An observer error never reaches the work.
    """
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def _notify(observer, event: ProgressEvent) -> None:
    if observer is not None:
        with suppress(Exception):
            observer(event)


class _Task:
    """The shared loader for one blocking step, then a result row.

    On a capable terminal the shared loader animates beside ``label...`` once
    the step has run a second; an interactive terminal without animation
    prints ``label...`` once at that second, and captured output prints
    nothing until the result. On exit (or an explicit ``stop``) the loader is
    replaced with a ``term.step`` result row.

    For BLOCKING work whose output is captured. Do not wrap a step that streams
    subprocess output to the same stream — the stream itself is the indicator,
    and the spinner's repaints would fight it.
    """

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
        if self._animate and _acquire_live(self._s):
            try:
                self._rich = _start_state_line(self._s, label=self.label, appear_at=appear_at(self._t0))
            except BaseException as exc:
                _release_live(self._s)
                if not isinstance(exc, Exception):
                    raise
        if self._rich is None and _is_tty(self._s):
            # An interactive reader needs a sign of life once the step passes
            # its first second; a log receives only the settled row.
            self._hold = Hold(self._s, plain_line(self.label, None, self._s), at=appear_at(self._t0))
            try:
                self._hold.start()
                return self
            except BaseException:
                # An interrupted entry never reaches __exit__, so the hold ends here.
                self._hold.cancel()
                raise
        return self

    def stop(self, status: str = 'ok', *, detail: str | None = None, path: str | None = None,
             fix: str | None = None) -> None:
        """End the spinner and render the result line, with a problem's
        ``path`` and ``fix`` lines beneath it. Idempotent."""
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
        step('skip' if interrupted else status, self.label, detail=(
                  detail or 'cancelled' if interrupted else detail
              ),
              elapsed=(elapsed if status != 'skip' else None), path=path, fix=fix, stream=self._s)
        if interrupted:
            _mark_interrupt_receipt()

    def measure(self, done: int, total: int, *, unit: str | None = None) -> None:
        """Show measured work on this row as the shared bar, with the same label
        and timer, until ``done`` reaches ``total``; the loader then returns.

        Only a row inside a lifecycle flow can lend its place to a bar; a row
        on its own shows the measured text as its note instead."""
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
        interrupted = (
            isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        )
        try:
            self.stop(
                'interrupted' if interrupted else 'fail' if exc_type else 'ok',
                detail='failed' if exc_type is not None and not interrupted else None,
            )
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise


def task(label: str, *, stream=None) -> _Task:
    """Context manager: a live loading spinner while the body runs, then a
    quiet result line. ``with term.task('Reinstalling Daecore') as t: ...;
    t.stop(detail='deps unchanged')``. An unhandled exception renders
    ``✗ … failed``. See :class:`_Task` for when to use it (blocking, captured work)."""
    return _Task(label, stream=stream)


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is captured
        return False


def _bar_row(
    label: str,
    done: int,
    total: int,
    *,
    width: int,
    cells: int,
    prefix: str = ' ' * LABEL_COLUMN,
    eta: str = '',
    note: str = '',
    elapsed: str = '',
    counts: bool = True,
    unit: str | None = None,
    place: str = '',
    heading: tuple[str, str | None] | None = None,
    stream=None,
) -> str:
    """Operation and timing first; measured work, place and notes wrap without loss.

    The text starts in the loader rows' text column, so a bar lines up with
    the loader it replaces. Without ``counts`` the bar shows only its
    percentage, for work whose units mean nothing to a reader; ``unit='bytes'``
    writes the counts as sizes. ``place`` names where the work is, such as
    the file being read, and ``heading`` what it works on, on a line above."""
    dot = glyph('·', stream)
    pct = f'{done * 100 // total if total > 0 else 0}%'
    header = _timed(working(label), elapsed, stream)
    header = _timed(header, f'{eta} left' if eta else '', stream)
    meta = f'{measured(done, total, unit=unit)} {dot} {pct}' if counts else pct
    room = width - _visible_len(prefix)
    extra = 0 if use_unicode(stream) else 2
    inline_cells = room - _visible_len(header) - len(meta) - 4 - extra
    inline = inline_cells >= 6
    cells = max(6, min(cells, inline_cells if inline else room - len(meta) - 2 - extra))
    drawn = (_bar(done, total, cells, stream=stream)
                + '  ' + style(meta, 'dim', stream=stream))
    lead = style(prefix, 'dim', stream=stream)

    def wrapped(text):
        return _wrap_row(text, width, prefix=lead, hang=lead)

    rows = [wrapped(header + '  ' + drawn)] if inline else [wrapped(header), wrapped(drawn)]
    _trail(rows, (place, note), width, wrapped, stream)
    return _headed(heading, '\n'.join(rows), width, stream)


def _count_row(label: str, done: int, tally: str, *, width: int, mark: str, elapsed: str = '', place: str = '',
               note: str = '', heading: tuple[str, str | None] | None = None, stream=None) -> str:
    """Work whose total is unknown, such as files being found: the loader ``mark``, the operation and
    its time, then a running count such as ``184 found``, with place and notes as a bar row has them."""
    body = _timed(working(label), elapsed, stream)
    body += style(f' {glyph("·", stream)} {done:,} {tally}', 'dim', stream=stream)
    lead = style(' ' * (LABEL_COLUMN - _visible_len(mark) - 1), 'dim', stream=stream) + mark + ' '
    hang = ' ' * LABEL_COLUMN
    rows = [_wrap_row(body, width, prefix=lead, hang=hang)]
    _trail(rows, (place, note), width, lambda text: _wrap_row(text, width, prefix=hang, hang=hang), stream)
    return _headed(heading, '\n'.join(rows), width, stream)


def _trail(rows: list[str], texts, width: int, wrapped, stream) -> None:
    """Continue the last row with each dim text while it fits, otherwise on a row of its own."""
    for text in texts:
        if not text:
            continue
        if _visible_len(rows[-1].split('\n')[-1]) + 2 + _visible_len(text) <= width:
            rows[-1] += '  ' + style(text, 'dim', stream=stream)
        else:
            rows.append(wrapped(style(text, 'dim', stream=stream)))


def _headed(heading: tuple[str, str | None] | None, row: str, width: int, stream) -> str:
    """Put what the work is on, its title bold and detail dim, on the line above its row."""
    if heading is None:
        return row
    title, detail = heading
    line = '  ' + style(title, 'bold', stream=stream)
    if detail:
        line += style(f' {glyph("·", stream)} {detail}', 'dim', stream=stream)
    return _wrap_row(line, width, hang='  ') + '\n' + row


def _start_rich_bar(
    stream,
    label: str,
    total: int,
    width: int,
    *,
    started: float,
    appear_at: float,
    counts: bool = True,
    unit: str | None = None,
    tally: str | None = None,
    heading: tuple[str, str | None] | None = None,
):
    """A transient Rich region drawing :func:`_bar_row`, or :func:`_count_row` for a ``tally``.

    The row stays blank until ``appear_at``, so work that ends within its
    first second shows only its result. Elapsed time counts from ``started``,
    when the work began. A determinate row repaints only when durable
    progress or its note changes: steady repaints flickered on long GPU
    batches. A counting row animates its loader instead. Returns ``(progress,
    task_id)``; the caller feeds real progress via ``update``.
    """
    from rich.progress import ProgressColumn
    from rich.text import Text

    from ._console import progress_for

    class _Row(ProgressColumn):
        def render(self, task):
            now = time.monotonic()
            if now < appear_at:
                return Text('')
            elapsed = fmt_secs(max(0.0, now - started))
            place, note = str(task.fields.get('place') or ''), str(task.fields.get('note') or '')
            if tally is not None:
                row = _count_row(str(task.description), int(task.fields.get('count') or 0), tally,
                                 width=rp.console.width, mark=style(frame(now - appear_at, stream), 'bold', stream=stream),
                                 elapsed=elapsed, place=place, note=note, heading=heading, stream=stream)
            else:
                row = _bar_row(
                    str(task.description), int(task.completed), int(task.total or 0),
                    width=rp.console.width, cells=width,
                    eta=str(task.fields.get('eta') or ''), note=note, place=place, heading=heading,
                    elapsed=elapsed, counts=counts, unit=unit, stream=stream,
                )
            return Text.from_ansi(row, no_wrap=True)

    rp = (progress_for(stream, _Row(), refresh_per_second=20) if tally is not None
          else progress_for(stream, _Row(), auto_refresh=False))
    return _start_renderer(stream, rp, label, total=total, note='', eta='', place='', count=0)


class Progress:
    """Render the shared progress bar on ``stream``.

    A color-capable UTF-8 TTY gets one transient region: operation, elapsed
    time and stable ETA, followed by a bar and physical counts. It wraps when
    needed and repaints only when durable work advances, avoiding flicker
    on long batches. Bar and ETA reflect real progress fed through ``update``.
    A plain TTY gets complete snapshots at coarse progress boundaries,
    throttled by ``min_interval``, from the end of the bar's first second.
    Captured output receives nothing while work runs. ``close()`` prints one
    settled row, the same on every tier. ``counts=False`` shows only the
    percentage, for a total in units that mean nothing to a reader, and
    ``unit='bytes'`` shows sizes such as ``380/500 MiB``.
    ``started``, an earlier ``time.monotonic()`` reading, times a bar that
    continues a wait its loader already showed under the same label.

    Work whose total is unknown passes ``total=None`` and a ``tally`` word:
    the row keeps the loader and shows a running count, ``184 found``. A
    ``heading`` of ``(title, detail)`` names what the work is on, on a line
    above the row, and ``set_place`` where it is, such as the file being
    read. Neither starts a plain terminal's snapshot. ``settle=False`` leaves
    no row after successful work, for a caller that writes its own result.

    A zero ``total`` renders nothing — callers may construct unconditionally
    and let empty work pass silently.
    """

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
        # Call sites disagree on whether to pre-indent the label; the register
        # owns the margin, so normalize once and every tier renders the same
        # label.
        self.label = safe_text(label).strip()
        if (total is None) != (tally is not None):
            raise ValueError('a running count needs total=None and its tally word')
        self.tally = safe_text(tally) if tally is not None else None
        self.heading = ((safe_text(heading[0]), safe_text(heading[1]) if heading[1] else None)
                        if heading is not None else None)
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
        self._eta_last_done = 0
        self._eta_updates = 0
        self._eta_predictions: list[float] = []
        self._eta_finish_elapsed: float | None = None
        self._eta_hidden = False
        self._eta_seconds: float | None = None
        # Estimation epoch: projections measure the work done SINCE this point,
        # so a re-baseline reads current throughput instead of a lifetime
        # average poisoned by a retired regime. (0.0, 0) is the whole run.
        self._eta_epoch_elapsed = 0.0
        self._eta_epoch_done = 0
        self._eta_epochs = 0
        self._note = ''
        self._closed = False
        try:
            self._tty = bool(self.stream.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            self._tty = False
        self._color_tty = self._tty and use_color(self.stream) and use_unicode(self.stream)
        self._rich = None
        self._flow = None
        self._borrowed_live = False
        self._plain_flow = None
        self._reveal = None
        self._hold = None
        self._observer = _OBSERVER.get()

    def rebaseline_eta(self) -> None:
        """Retire the current estimate and re-measure from here.

        Call at a known change of work regime — the classify→embed boundary of
        a shared bar, a provider demotion, a batch-size collapse — where the
        throughput behind the running estimate stops describing the work left.
        The ETA blanks until fresh samples settle, then returns measured from
        this point rather than from a lifetime average that no longer applies.
        """
        self._rebaseline_eta(time.monotonic() - self._start)

    def _rebaseline_eta(self, elapsed: float) -> None:
        """Start a new estimation epoch at (``elapsed``, current ``done``)."""
        self._eta_epoch_elapsed = elapsed
        self._eta_epoch_done = self._work_done
        self._eta_updates = 0
        self._eta_predictions.clear()
        self._eta_finish_elapsed = None
        self._eta_hidden = False
        self._eta_seconds = None
        self._eta_epochs += 1

    def _eta(self, elapsed: float) -> str:
        """Return an honest coarse *remaining* ETA, or nothing.

        Throughput is noisy while models warm and batches settle.  A
        first-sample ETA therefore tends to be optimistically low and then
        climbs -- exactly the opposite of a useful countdown.  Wait for several
        mutually consistent finish projections, lock the conservative end of
        that window, and only shorten the finish thereafter.  If a later
        slowdown invalidates that locked finish, hide the ETA instead of either
        raising it or counting down a deadline known to be wrong.

        A locked finish that is *overrun* is not merely doubtful, it is spent:
        the countdown reached zero while work continued.  Since the lock only
        ever ratchets downward, no later sample can revive it -- so the run
        would show a bar advancing with no estimate at all for however long
        remains.  An overrun therefore opens a new epoch instead: projections
        re-measure from that point, and a fresh promise appears once it settles.
        Within any one epoch the displayed countdown still only shortens; the
        settling window bounds how often a new one can appear.
        """
        if not self.show_eta:
            self._eta_seconds = None
            return ''
        advanced = self._work_done > self._eta_last_done
        if advanced:
            self._eta_updates += 1
            self._eta_last_done = self._work_done
        if self._done >= self.total:
            self._eta_seconds = None
            return ''
        epoch_elapsed = elapsed - self._eta_epoch_elapsed
        epoch_done = self._work_done - self._eta_epoch_done
        if advanced and epoch_elapsed > 0 and epoch_done > 0:
            # Rate measured inside the epoch, applied to the work the epoch
            # still owes. At the (0.0, 0) origin this is the lifetime
            # projection ``elapsed * total / done`` exactly.
            projected_finish = self._eta_epoch_elapsed + epoch_elapsed * (
                (self._work_total - self._eta_epoch_done) / epoch_done
            )
            self._eta_predictions.append(projected_finish)
            # Only the recent settling window matters; keep one extra sample so
            # the first displayed estimate necessarily follows multiple checks.
            keep = max(4, self.eta_min_updates + 1)
            del self._eta_predictions[:-keep]

            if (
                self._eta_finish_elapsed is not None
                and projected_finish < self._eta_finish_elapsed
            ):
                # Promises may shorten, never extend: when the run speeds up
                # (vector reuse kicking in, models warmed), the locked finish
                # must follow it down — a stale conservative lock otherwise
                # shows a large countdown right through actual completion.
                self._eta_finish_elapsed = projected_finish

            if (
                self._eta_finish_elapsed is not None
                and projected_finish > self._eta_finish_elapsed * 1.25
            ):
                self._eta_hidden = True
            elif (
                self._eta_hidden
                and projected_finish <= self._eta_finish_elapsed * 1.10
            ):
                self._eta_hidden = False

        if self._eta_finish_elapsed is None:
            window_size = self.eta_min_updates
            if (
                epoch_elapsed < self.eta_min_elapsed
                or self._eta_updates < self.eta_min_updates + 1
                or len(self._eta_predictions) < self.eta_min_updates + 1
            ):
                self._eta_seconds = None
                return ''
            recent = self._eta_predictions[-window_size:]
            low = min(recent)
            high = max(recent)
            if low <= 0 or high / low > 1.35:
                self._eta_seconds = None
                return ''
            # The slowest stable observation is the least optimistic first
            # promise. Later observations may shorten but never extend it.
            self._eta_finish_elapsed = high

        remaining = self._eta_finish_elapsed - elapsed
        if remaining <= 0:
            # Spent, not merely doubtful — re-measure from here rather than
            # leaving the rest of the run with no estimate at all. This is
            # tested BEFORE the hidden gate on purpose: a slowdown hides the
            # promise and then outlives it, so gating this behind "not hidden"
            # would leave the commonest case permanently blank — the very bug
            # the epoch exists to end.
            self._rebaseline_eta(elapsed)
            return ''

        if self._eta_hidden:
            self._eta_seconds = None
            return ''
        self._eta_seconds = remaining
        return _fmt_eta_coarse(self._eta_seconds)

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
            return _count_row(self.label, self._done, self.tally, width=self._width.read(), mark='',
                              elapsed=elapsed, place=self._place, note=self._note, heading=self.heading,
                              stream=self.stream)
        return _bar_row(
            self.label, self._done, self.total,
            width=self._width.read(), cells=self._requested_width,
            eta=eta, note=self._note, place=self._place, heading=self.heading, elapsed=elapsed,
            counts=self.counts, unit=self.unit, stream=self.stream,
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
        return ProgressEvent(self.label, self._done, None if self.tally is not None else self.total, self._note,
                             self.unit, self.tally, self._place, self.heading)

    def _ensure_rich(self) -> None:
        """Start the transient Rich bar once; degrade on a contended stream.

        When another live region already owns this stream (Rich is one region
        per console), this instance renders nothing until its settled row —
        static output must not fight the active region's repaints.
        """
        if self._closed:
            return
        restarting = self._rich is not None
        if restarting:
            renderer, _ = self._rich
            if renderer.live.is_started or _LIVE_RENDERERS.get(id(self.stream)) is renderer:
                return  # a registered stopped row is deliberately paused
            self._rich = None  # failed resume retired this renderer; retain the owned slot
        if not restarting and self._flow is None and not _acquire_live(self.stream):
            self._color_tty = False
            self._tty = False
            return
        try:
            if self._flow is not None:
                self._borrowed_live = True
                if not self._flow._lend_live_region():
                    self._borrowed_live = False
                    return
            shown_at = self._appear_at()
            self._rich = _start_rich_bar(self.stream, self.label, self.total, self.width,
                                         started=self._start, appear_at=shown_at, counts=self.counts,
                                         unit=self.unit, tally=self.tally, heading=self.heading)
            self._schedule_reveal(shown_at)
        except BaseException as exc:
            if self._borrowed_live:
                self._borrowed_live = False
                # A second repaint failure must not replace the startup error.
                with suppress(BaseException):
                    self._flow._reclaim_live_region()
            else:
                _release_live(self.stream)
            self._rich = None
            if not isinstance(exc, Exception):
                raise
            if self._flow is None:
                self._color_tty = False
                self._tty = False

    def _schedule_reveal(self, at: float) -> None:
        """Repaint once when the bar's first second ends, so a slow first batch
        still shows its bar without waiting for the next update."""
        delay = at - time.monotonic()
        if delay <= 0 or self._reveal is not None:
            return

        def reveal() -> None:
            # A timer can wake just before the clock the row reads reaches `at`; a repaint then
            # draws the row blank, and no later repaint comes until the next update.
            while (left := at - time.monotonic()) > 0:
                time.sleep(left)
            renderer = self._rich[0] if self._rich is not None else None
            if self._closed or renderer is None or not renderer.live.is_started:
                return
            with suppress(Exception):  # rendering must never break the work
                renderer.refresh()

        self._reveal = threading.Timer(delay, reveal)
        self._reveal.daemon = True
        self._reveal.start()

    def set_note(self, text: str) -> None:
        """Set a short transient status (e.g. a RAM-throttle notice) shown on the
        SAME bar line, updating in place — never a new line that freezes the bar.
        A color TTY repaints via its animation thread; a plain TTY on the next
        ``update``. A non-TTY stream has no live bar to break, so a changed note
        prints once as a sparse line. ``''`` clears the note.

        Repaints are throttled: a hot loop feeding one note per work item
        (hundreds per second) must read as a smooth ticker, not a strobing
        line. The newest text always lands — a skipped repaint is carried by
        the next one or by the next ``update``."""
        text = safe_text(text or '').strip()
        if text == self._note:
            return
        self._note = text
        _notify(self._observer, self._event())
        if self._rich is not None:
            now = time.monotonic()
            if now - self._last_note_render < 0.1:
                return  # newest text is stored; the next repaint carries it
            self._last_note_render = now
            rp, task_id = self._rich
            try:
                rp.update(task_id, note=text)
                rp.refresh()
            except Exception:  # noqa: BLE001 — a note must never break ingest
                pass
            return

    def set_place(self, text: str) -> None:
        """Name where the work is now, such as the file being read, after the
        measured work. It repaints like a note, but a plain terminal shows it
        only in its next snapshot, so a place per file never floods a log."""
        text = safe_text(text or '').strip()
        if text == self._place or self._closed:
            return
        self._place = text
        _notify(self._observer, self._event())
        if self._flow is not None and self._flow._update_progress(self._event()):
            return
        if self._rich is not None:
            rp, task_id = self._rich
            try:
                rp.update(task_id, place=text)
            except Exception:  # noqa: BLE001 — a place must never break the work
                return
            if self.tally is None:  # a counting row repaints with its loader
                self._repaint_soon()

    def _repaint_soon(self) -> None:
        """Repaint at once, or when a tenth of a second has passed since the last
        repaint, so the newest place always shows: a slow file that starts right
        after a fast one is named while it runs."""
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
        renderer = self._rich[0] if self._rich is not None else None
        if self._closed or renderer is None or not renderer.live.is_started:
            return
        self._last_note_render = time.monotonic()
        with suppress(Exception):  # rendering must never break the work
            renderer.refresh()

    def update(self, done: int, *, work_done: int | None = None) -> None:
        if self._closed or (self.total <= 0 and self.tally is None):
            return
        if self.tally is not None:
            self._done = max(0, int(done))
        else:
            self._done = min(int(done), self.total)
            self._work_done = min(self._work_total, self._done if work_done is None else int(work_done))
        _notify(self._observer, self._event())
        now = time.monotonic()
        eta = self._eta(now - self._start) if self.tally is None else ''
        if self._flow is not None and self._flow._update_progress(self._event()):
            return
        if self._flow is not None and not self._flow._live and self._plain_flow is None:
            return
        if self._color_tty:
            self._ensure_rich()
            if self._rich is not None:
                rp, task_id = self._rich
                try:
                    if self.tally is not None:
                        # The counting row animates its loader, which carries each new count.
                        rp.update(task_id, count=self._done, place=self._place, note=self._note)
                    else:
                        rp.update(task_id, completed=self._done, place=self._place, note=self._note, eta=eta)
                        rp.refresh()
                except Exception:  # noqa: BLE001 — rendering must never break the work
                    pass
                return
            if self._flow is not None:
                # The lifecycle spinner remains the fail-soft indicator when a
                # Rich bar cannot start; never fall through to sparse rows.
                return
            # _ensure_rich degraded this instance; fall through to the
            # static tiers below on this and every later update.
        if self._tty:
            if self.tally is not None:
                # A running count has no coarse steps: like a loader, it shows
                # once at its first second, then only its settled row.
                if self._hold is None and not self._last_render:
                    self._hold = Hold(self.stream, self._held_frame, at=self._appear_at())
                    self._hold.start()
                return
            if now < self._appear_at():
                # Held for the bar's first second, like the loader. The hold
                # then writes the latest frame, so a slow first batch shows.
                if self._hold is None:
                    self._hold = Hold(self.stream, self._held_frame, at=self._appear_at())
                    self._hold.start()
                return
            if self._hold is not None:
                self._hold.cancel()
                self._hold = None
            frame_key = self._frame_key()
            is_final = self._done == self.total
            if (
                not is_final
                and (
                    frame_key == self._last_frame_key
                    or now - self._last_render < self.min_interval
                )
            ):
                return
            self._last_render = now
            self._last_frame_key = frame_key
            line = self._render_line(eta)
            # Without cursor control a wrapped frame cannot be erased safely.
            # Keep complete, sparse snapshots instead of overwriting one row.
            self.stream.write(line + '\n')
            self.stream.flush()

    def close(self, status: str = 'ok') -> None:
        if self._closed:
            return
        self._closed = True
        if self._reveal is not None:
            self._reveal.cancel()
        if self._repaint is not None:
            self._repaint.cancel()
        if self._hold is not None:
            self._hold.cancel()
            self._hold = None
        flow = self._flow
        try:
            if self._rich is not None:
                rp, _ = self._rich
                self._rich = None
                try:
                    _stop_renderer(self.stream, rp)
                finally:
                    if flow is None:
                        _release_live(self.stream)
        finally:
            if flow is not None:
                self._flow = None
                if self._plain_flow is not None:
                    _resume_lifecycle_flow(self._plain_flow)
                    self._plain_flow = None
                else:
                    try:
                        flow._end_activity()
                    finally:
                        if self._borrowed_live:
                            self._borrowed_live = False
                            flow._reclaim_live_region()
        if self.total <= 0 and self.tally is None:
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
        # One settled row, identical on a terminal and in captured output.
        step('skip' if interrupted else status, self.label.strip(),
             detail=(
                 'cancelled' if interrupted
                 else 'failed' if status == 'fail'
                 else f'{self._done:,} {self.tally}' if self.tally is not None
                 else measured(self._done, self.total, unit=self.unit) if self.counts
                 else None
             ),
             elapsed=elapsed, stream=self.stream)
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
        # A non-null exc_type means the wrapped work raised — render failure, not
        # a green success line, so a failed embed/classify can't read as done.
        interrupted = (
            isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        )
        try:
            self.close('interrupted' if interrupted else 'fail' if exc_type else 'ok')
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
