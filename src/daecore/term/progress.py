"""Live work indicators: the shared loader and the shared progress bar.

Each renders on a capable TTY as one transient Rich row. Captured output
receives only the settled row, so a log reads like the finished screen.
Region ownership comes from :mod:`daecore.term.live_region`; settled rows
render through ``step``.
"""
from __future__ import annotations

import sys
import time
from contextlib import suppress

from daecore.term.capabilities import LiveWidth, _resolve, glyph, style, use_color, use_unicode
from daecore.term.lifecycle import _mark_interrupt_receipt, _start_state_line
from daecore.term.live_region import (
    _LIVE_RENDERERS,
    _acquire_live,
    _active_lifecycle_rail,
    _release_live,
    _start_renderer,
    _stop_renderer,
)
from daecore.term.rendering import (
    _emit_text,
    _fmt_eta_coarse,
    _fmt_secs,
    _truncate,
    _visible_len,
    step,
)
from daecore.term.safety import safe_text


class _Task:
    """The shared loader for one blocking step, then a result row.

    On a capable terminal a transient Rich spinner animates ``◓ label...``
    in place until the work finishes; an interactive terminal without
    animation prints ``label …`` once, and captured output prints nothing
    until the result. On exit (or an explicit ``stop``) the loader is
    replaced with a ``term.step`` result row.

    For BLOCKING work whose output is captured. Do not wrap a step that streams
    subprocess output to the same stream — the stream itself is the indicator,
    and the spinner's repaints would fight it.
    """

    def __init__(self, label: str, *, stream=None) -> None:
        self.label = safe_text(label)
        self._s = _resolve(stream)
        self._t0 = 0.0
        self._done = False
        self._animate = use_color(self._s) and use_unicode(self._s)
        self._rich = None
        self._rail = None
        self._note = ''

    def __enter__(self) -> _Task:
        self._t0 = time.monotonic()
        self._rail = _active_lifecycle_rail(self._s)
        if self._rail is not None:
            self._rail._begin_activity(self.label)
            return self
        if self._animate and _acquire_live(self._s):
            try:
                self._rich = _start_state_line(self._s, label=self.label)
            except BaseException as exc:
                _release_live(self._s)
                if not isinstance(exc, Exception):
                    raise
        if self._rich is None and _is_tty(self._s):
            # An interactive reader needs a sign of life; a log receives
            # only the settled row.
            _emit_text(self._s, f'  {self.label} {glyph("…", self._s)}\n')
        return self

    def stop(self, status: str = 'ok', *, detail: str | None = None, path: str | None = None,
             fix: str | None = None) -> None:
        """End the spinner and render the result line, with a problem's
        ``path`` and ``fix`` lines beneath it. Idempotent."""
        if self._done:
            return
        self._done = True
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        interrupted = status in {'cancel', 'cancelled', 'interrupted'}
        if self._rail is not None:
            rail = self._rail
            self._rail = None
            rail._end_activity()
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

    def set_note(self, text: str) -> None:
        """Update transient activity detail without creating another line."""
        text = safe_text(text or '').strip()
        if text == self._note or self._done:
            return
        self._note = text
        if self._rail is not None:
            self._rail._update_activity(text or None)
        elif self._rich is not None:
            rp, task_id = self._rich
            try:
                description = self.label + (
                    f' {glyph("—", self._s)} {text}' if text else ''
                )
                rp.update(task_id, description=description)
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


# Cells a bar row reserves beside its label: count, percent, ETA and elapsed.
_ROW_RESERVE = 44

# Progress-bar cells — statusline-matched: binary ▮/▯ cells, no partials,
# no caps. Fill carries the cyan accent (green is outcomes-only); the
# remainder is dim.
_BAR_FILLED = '▮'
_BAR_EMPTY = '▯'


def _bar(done: int, total: int, width: int, *, stream=None) -> str:
    """A proportional bar of visible width ``width``.

    Capable UTF-8 terminals get statusline-style cells — accent-tinted ``▮``
    fill, dim ``▯`` remainder. Legacy encodings use ``[####....]``;
    pipes and NO_COLOR omit color while retaining supported glyphs, so the width
    is stable and nothing leaks escape codes."""
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    if use_unicode(stream):
        whole = min(width, int(round(frac * width)))
        filled = style(_BAR_FILLED * whole, 'cyan', stream=stream)
        rest = style(_BAR_EMPTY * (width - whole), 'dim', stream=stream)
        return f'{filled}{rest}'
    filled = int(frac * width)
    return f"[{'#' * filled}{'.' * (width - filled)}]"


def _cells(done: int, total: int, width: int, *, stream=None, gradient=None) -> str:
    """Bar cells; the Doctor gradient tints the fill only on a color UTF-8 TTY."""
    if gradient is None or not use_color(stream) or not use_unicode(stream):
        return _bar(done, total, width, stream=stream)
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    whole = min(width, int(round(frac * width)))
    begin = tuple(int(gradient[0][index:index + 2], 16) for index in (1, 3, 5))
    end = tuple(int(gradient[1][index:index + 2], 16) for index in (1, 3, 5))
    denominator = max(1, width - 1)
    filled = ''.join(
        '\x1b[38;2;{};{};{}m'.format(*(round(a + (b - a) * index / denominator)
                                      for a, b in zip(begin, end, strict=True)))
        + _BAR_FILLED
        for index in range(whole)
    )
    return (filled + '\x1b[0m' if whole else '') + style(_BAR_EMPTY * (width - whole), 'dim', stream=stream)


def _bar_row(
    label: str,
    done: int,
    total: int,
    *,
    width: int,
    cells: int,
    prefix: str = ' ',
    eta: str = '',
    note: str = '',
    elapsed: str = '',
    stream=None,
    gradient=None,
) -> str:
    """The shared bar row, fitted to ``width`` cells on one physical line:
    ``label  ▮▮▮▯▯▯  1,204 / 2,000 · 60% · ~1 min  note`` with elapsed time at
    the right edge.

    When space runs out, parts drop in a fixed order — elapsed, ETA, count —
    then the bar narrows to 6 cells and the label truncates. A note fills only
    the room left over, clipped, so a narrow terminal never wraps a bar into a
    broken-looking second row.
    """
    dot = glyph('·', stream)
    pct = f'{done * 100 // total if total > 0 else 0}%'
    count = f'{done:,} / {total:,}'
    # Cells each optional part costs; a dropped part costs nothing.
    optional = {
        'count': len(count) + 3,
        'eta': len(eta) + 3 if eta else 0,
        'elapsed': len(elapsed) + 2 if elapsed else 0,
    }
    label_floor = min(_visible_len(label), 8)
    # The ASCII bar adds its two brackets to the cell count.
    margin = _visible_len(prefix) + (0 if use_unicode(stream) else 2)

    def size(bar_cells: int) -> int:
        return margin + 2 + bar_cells + 2 + len(pct) + sum(optional.values())

    for name in ('elapsed', 'eta', 'count'):
        if label_floor + size(cells) <= width:
            break
        optional[name] = 0
    cells = max(6, min(cells, width - label_floor - size(0)))
    shown = _truncate(label, max(1, width - size(cells)), ell=glyph('…', stream))
    room = width - size(cells) - _visible_len(shown) - 2
    if note and room < _visible_len(note) and cells > 12:
        # A note is rare and matters: the bar narrows before the note clips.
        give = min(cells - 12, _visible_len(note) - room)
        cells, room = cells - give, room + give
    clipped = _truncate(note, room, ell=glyph('…', stream)) if note and room >= 4 else ''
    meta = pct + (f' {dot} {eta}' if optional['eta'] else '') + (f'  {clipped}' if clipped else '')
    left = (style(prefix, 'dim', stream=stream) + shown + '  '
            + _cells(done, total, cells, stream=stream, gradient=gradient) + '  '
            + (count + style(f' {dot} ', 'dim', stream=stream) if optional['count'] else '')
            + style(meta, 'dim', stream=stream))
    if not optional['elapsed']:
        return left
    gap = max(2, width - _visible_len(left) - len(elapsed))
    return left + ' ' * gap + style(elapsed, 'dim', stream=stream)


def _start_rich_bar(
    stream,
    label: str,
    total: int,
    width: int,
    *,
    prefix: str = ' ',
    gradient: tuple[str, str] | None = None,
):
    """A transient Rich row drawing :func:`_bar_row`.

    Determinate rows repaint only when durable progress or their note changes;
    indeterminate work uses :func:`task`. ``prefix`` is the row margin — the
    owning rail's connector when the bar borrows a lifecycle row — so the bar
    lines up with the static rows around it. Returns ``(progress, task_id)``;
    the caller feeds real progress via ``update``.
    """
    from rich.progress import ProgressColumn
    from rich.text import Text

    from ._console import progress_for

    class _Row(ProgressColumn):
        def render(self, task):
            row = _bar_row(
                str(task.description), int(task.completed), int(task.total or 0),
                width=rp.console.width, cells=width, prefix=prefix,
                eta=str(task.fields.get('eta') or ''), note=str(task.fields.get('note') or ''),
                elapsed=_fmt_secs(task.elapsed or 0.0), stream=stream, gradient=gradient,
            )
            return Text.from_ansi(row, no_wrap=True, overflow='ellipsis')

    rp = progress_for(stream, _Row(), auto_refresh=False)
    return _start_renderer(stream, rp, label, total=total, note='', eta='')


class Progress:
    """Render the shared progress bar on ``stream``.

    A color-capable UTF-8 TTY gets one transient row —
    ``label ▮▮▮▯▯▯ 1,204 / 2,000 · 62% · ~2 min`` with elapsed time at the
    right edge. It repaints only when durable work advances, avoiding flicker
    on long batches. Bar and ETA reflect real progress fed through ``update``.
    A plain TTY gets an in-place bar refreshed on change (throttled by
    ``min_interval``). Captured output receives nothing while work runs.
    ``close()`` prints one settled row, the same on every tier.

    A zero ``total`` renders nothing — callers may construct unconditionally
    and let empty work pass silently.
    """

    def __init__(
        self,
        label: str,
        total: int,
        *,
        stream=None,
        width: int = 24,
        min_interval: float = 0.2,
        eta_min_elapsed: float = 8.0,
        eta_min_updates: int = 3,
        show_eta: bool = True,
        work_total: int | None = None,
        gradient: tuple[str, str] | None = None,
    ) -> None:
        # Call sites disagree on whether to pre-indent the label; the register
        # owns the margin, so normalize once and every tier renders the same
        # label.
        self.label = safe_text(label).strip()
        self.total = max(0, int(total))
        # Display physical items; optionally estimate time from their unequal costs.
        self._work_total = self.total if work_total is None else max(0, int(work_total))
        self._work_done = 0
        self.stream = stream if stream is not None else sys.stderr
        # Fit the bar to the terminal so the whole row (label, bar, count,
        # percent, ETA, elapsed) never wraps on a narrow terminal — a wrapped
        # bar reads as broken. Floor at 6 cells so it stays a recognizable
        # bar; never widen past the request.
        self._width = LiveWidth(self.stream)
        self._requested_width = width
        self.width = max(6, min(width, self._width.read() - (_visible_len(self.label) + _ROW_RESERVE)))
        self.min_interval = min_interval
        self.eta_min_elapsed = max(0.0, float(eta_min_elapsed))
        self.eta_min_updates = max(1, int(eta_min_updates))
        self.show_eta = bool(show_eta)
        if gradient is not None and (
            not isinstance(gradient, tuple)
            or len(gradient) != 2
            or any(
                not isinstance(color, str)
                or len(color) != 7
                or not color.startswith('#')
                or any(character not in '0123456789abcdefABCDEF' for character in color[1:])
                for color in gradient
            )
        ):
            raise ValueError('progress gradient must contain two #RRGGBB colors')
        self.gradient = gradient
        self._start = time.monotonic()
        self._last_render = 0.0
        self._last_line_len = 0
        self._last_frame_key: tuple[int, str, str, int] | None = None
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
        self._rail = None
        self._borrowed_live = False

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

    def _render_line(self, pct: int, eta: str) -> str:
        """Static (plain-TTY) frame of the shared bar row, without animation."""
        return _bar_row(
            self.label, self._done, self.total,
            width=self._width.read(), cells=self._requested_width,
            eta=eta, note=self._note, elapsed=_fmt_secs(time.monotonic() - self._start),
            stream=self.stream,
        )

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
        if not restarting and self._rail is None and not _acquire_live(self.stream):
            self._color_tty = False
            self._tty = False
            return
        # A borrowed rail row keeps the group's connector, and the cells it
        # costs come out of the bar so the row still fits one physical line.
        try:
            if self._rail is not None:
                self._borrowed_live = True
                if not self._rail._lend_live_region():
                    self._borrowed_live = False
                    return
            # The margin matches static rows: the rail connector when borrowed.
            prefix = self._rail._live_prefix() if self._borrowed_live else ' '
            rich_options = {'prefix': prefix}
            if self.gradient is not None:
                rich_options['gradient'] = self.gradient
            self._rich = _start_rich_bar(
                self.stream,
                self.label,
                self.total,
                max(6, self.width - 2) if self._borrowed_live else self.width,
                **rich_options,
            )
        except BaseException as exc:
            if self._borrowed_live:
                self._borrowed_live = False
                # A second repaint failure must not replace the startup error.
                with suppress(BaseException):
                    self._rail._reclaim_live_region()
            else:
                _release_live(self.stream)
            self._rich = None
            if not isinstance(exc, Exception):
                raise
            if self._rail is None:
                self._color_tty = False
                self._tty = False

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
        if self._rich is not None:
            now = time.monotonic()
            if now - getattr(self, '_last_note_render', 0.0) < 0.1:
                return  # newest text is stored; the next repaint carries it
            self._last_note_render = now
            rp, task_id = self._rich
            try:
                rp.update(task_id, note=text)
                rp.refresh()
            except Exception:  # noqa: BLE001 — a note must never break ingest
                pass
            return

    def update(self, done: int, *, work_done: int | None = None) -> None:
        if self._closed or self.total <= 0:
            return
        self._done = min(int(done), self.total)
        self._work_done = min(self._work_total, self._done if work_done is None else int(work_done))
        now = time.monotonic()
        eta = self._eta(now - self._start)
        if self._rail is not None and self._rail._update_progress(
            self.label, self._done, self.total, self._note,
        ):
            return
        if self._rail is not None and not self._rail._live:
            return
        if self._color_tty:
            self._ensure_rich()
            if self._rich is not None:
                rp, task_id = self._rich
                try:
                    rp.update(
                        task_id,
                        completed=self._done,
                        note=self._note,
                        eta=eta,
                    )
                    rp.refresh()
                except Exception:  # noqa: BLE001 — rendering must never break the work
                    pass
                return
            if self._rail is not None:
                # The lifecycle spinner remains the fail-soft indicator when a
                # Rich bar cannot start; never fall through to sparse rows.
                return
            # _ensure_rich degraded this instance; fall through to the
            # static tiers below on this and every later update.
        pct = self._done * 100 // self.total
        if self._tty:
            columns = self._width.read()
            frame_key = (pct, eta, self._note, columns)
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
            line = self._render_line(pct, eta)
            visible = _visible_len(line)
            pad = ' ' * max(0, min(self._last_line_len, columns) - visible)
            self._last_line_len = visible
            self.stream.write(f'\r{line}{pad}')
            self.stream.flush()

    def close(self, status: str = 'ok') -> None:
        if self._closed:
            return
        self._closed = True
        rail = self._rail
        try:
            if self._rich is not None:
                rp, _ = self._rich
                self._rich = None
                try:
                    _stop_renderer(self.stream, rp)
                finally:
                    if rail is None:
                        _release_live(self.stream)
        finally:
            if rail is not None:
                self._rail = None
                try:
                    rail._end_activity()
                finally:
                    if self._borrowed_live:
                        self._borrowed_live = False
                        rail._reclaim_live_region()
        if self.total <= 0:
            return
        elapsed = _fmt_secs(time.monotonic() - self._start)
        interrupted = status in {'cancel', 'cancelled', 'interrupted'}
        if rail is not None:
            if status != 'ok' and not interrupted:
                step(
                    status,
                    self.label.strip(),
                    detail=('failed' if status == 'fail' else None),
                    elapsed=elapsed,
                    stream=self.stream,
                )
            return
        if self._tty and not self._color_tty and self._last_line_len:
            clear_width = min(self._last_line_len, self._width.read())
            self.stream.write('\r' + (' ' * clear_width) + '\r')
            self.stream.flush()
        # One settled row, identical on a terminal and in captured output.
        step('skip' if interrupted else status, self.label.strip(),
             detail=(
                 'cancelled' if interrupted
                 else 'failed' if status == 'fail'
                 else f'{self._done:,} / {self.total:,}'
             ),
             elapsed=elapsed, stream=self.stream)
        if interrupted:
            _mark_interrupt_receipt()

    def __enter__(self) -> Progress:
        self._rail = _active_lifecycle_rail(self.stream)
        if self._rail is not None:
            self._rail._begin_activity(self.label.strip())
            return self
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
