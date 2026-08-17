"""Live work indicators: task spinners, phase groups, and progress bars.

Each widget renders on a capable TTY as a transient Rich region and degrades
to static announce/settle lines on captured or legacy streams. Region
ownership comes from :mod:`daecore.term.live_region`; settled result lines
render through ``step``.

``step`` and ``term_width`` are resolved through the package attribute at
call time — tests patch ``term.step`` / ``term.term_width`` and the patched
callable must intercept the result lines and row geometry produced here.
"""
from __future__ import annotations

import sys
import time

from daecore.term.capabilities import _resolve, glyph, style, use_color, use_unicode
from daecore.term.lifecycle import _mark_interrupt_receipt, _start_state_line
from daecore.term.live_region import (
    _acquire_live,
    _active_lifecycle_rail,
    _release_live,
    _resume_lifecycle_rail,
    _suspend_lifecycle_rail,
)
from daecore.term.rendering import (
    _ANSI_RE,
    _fmt_eta_coarse,
    _fmt_secs,
    _term_width,
    _truncate,
    fix_hint,
)

_SPIN_UNICODE = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
_SPIN_ASCII = '|/-\\'


def _step(*args, **kwargs) -> None:
    """``step`` through the package attribute — patched in tests."""
    from daecore import term as _pkg

    _pkg.step(*args, **kwargs)


def _start_rich_spinner(stream, label: str):
    """A transient Rich spinner row: ``⠋ label  3.2s``. Returns (progress, task_id)."""
    from rich.progress import Progress as _RichProgress
    from rich.progress import ProgressColumn, SpinnerColumn
    from rich.text import Text

    from ._console import console_for

    class _Desc(ProgressColumn):
        def render(self, task):  # plain Text: labels may contain '[' (paths)
            return Text(str(task.description))

    class _Elapsed(ProgressColumn):
        def render(self, task):
            return Text(_fmt_secs(task.elapsed or 0.0), style='dim')

    rp = _RichProgress(
        SpinnerColumn('dots' if use_unicode(stream) else 'line', style='cyan'),
        _Desc(),
        _Elapsed(),
        console=console_for(stream),
        transient=True,
        refresh_per_second=10,
        redirect_stdout=False,
        redirect_stderr=False,
    )
    rp.start()
    task_id = rp.add_task(label, total=None)
    from daecore.term.live_region import _LIVE_CONSOLES

    _LIVE_CONSOLES[id(stream)] = rp.console
    return rp, task_id


class _Task:
    """A live loading indicator for one blocking step, then a result line.

    On a capable terminal a transient Rich spinner animates ``⠋ label  3.2s``
    in place until the work finishes; on a captured/legacy stream it prints
    ``label …`` once and nothing more until the result. On exit (or an
    explicit ``stop``) the spinner line is cleared and replaced with a
    ``term.step`` result (``✓``/``✗``/``‒``).

    For BLOCKING work whose output is captured. Do not wrap a step that streams
    subprocess output to the same stream — the stream itself is the indicator,
    and the spinner's repaints would fight it.
    """

    def __init__(self, label: str, *, stream=None) -> None:
        self.label = label
        self._s = _resolve(stream)
        self._t0 = 0.0
        self._done = False
        self._animate = use_color(self._s)  # a color-capable TTY drives animation
        self._rich = None
        self._rail_token = (None, False)
        self._rail = None
        self._note = ''

    def __enter__(self) -> _Task:
        self._t0 = time.monotonic()
        self._rail = _active_lifecycle_rail(self._s)
        if self._rail is not None:
            self._rail._begin_activity(self.label)
            return self
        self._rail_token = _suspend_lifecycle_rail(self._s)
        if self._animate and _acquire_live(self._s):
            try:
                self._rich = _start_rich_spinner(self._s, self.label)
            except Exception:  # noqa: BLE001 — a broken spinner must never break the work
                _release_live(self._s)
                self._rich = None
        if self._rich is None:
            self._s.write(f'  {self.label} {glyph("…", self._s)}\n')
            self._s.flush()
        return self

    def stop(self, status: str = 'ok', *, detail: str | None = None) -> None:
        """End the spinner and render the result line. Idempotent."""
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
                _step(
                    status,
                    self.label,
                    detail=detail,
                    elapsed=(elapsed if status != 'skip' else None),
                    stream=self._s,
                )
            return
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the spinner line in place
            except Exception:  # noqa: BLE001 — teardown hiccups must not eat the result line
                pass
            finally:
                _release_live(self._s)
                self._rich = None
        try:
            _step('skip' if interrupted else status, self.label, detail=(
                      detail or 'cancelled' if interrupted else detail
                  ),
                  elapsed=(elapsed if status != 'skip' else None), stream=self._s)
            if interrupted:
                _mark_interrupt_receipt()
        finally:
            _resume_lifecycle_rail(self._rail_token)
            self._rail_token = (None, False)

    def set_note(self, text: str) -> None:
        """Update transient activity detail without creating another line."""
        text = (text or '').strip()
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
        self.stop(
            'interrupted' if interrupted else 'fail' if exc_type else 'ok',
            detail='failed' if exc_type is not None and not interrupted else None,
        )


def task(label: str, *, stream=None) -> _Task:
    """Context manager: a live loading spinner while the body runs, then a
    quiet result line. ``with term.task('Reinstalling Daecore') as t: ...;
    t.stop(detail='deps unchanged')``. An unhandled exception renders
    ``✗ … failed``. See :class:`_Task` for when to use it (blocking, captured work)."""
    return _Task(label, stream=stream)


class _Phase:
    """One phase inside a :func:`phases` stream.

    Default on a capable TTY: the group's ONE live line morphs to this
    phase's label (spinner + per-state elapsed) and, on success, leaves no
    settled line — the verb's terminal verdict closes the group. With
    ``verbose`` each phase gets its own spinner and settles to a quiet line
    (plus queued ``detail`` lines). Captured/legacy streams always render
    the announce + settle record. On failure every tier expands: ``✗`` line
    with the reason, dim ``│``-prefixed captured tail, and a ``fix:`` next
    action.
    """

    def __init__(self, owner: _PhaseStream, label: str, settled: str | None) -> None:
        self._o = owner
        self.label = label
        self._settled = settled or label
        self._t0 = 0.0
        self._rich = None
        self._mode = 'plain'
        self._failed: tuple[str, list[str], str | None] | None = None
        self._details: list[str] = []

    def detail(self, text: str) -> None:
        """Queue a sub-step detail line — rendered dim under the settled line,
        and only with the stream's ``verbose`` flag on."""
        self._details.append(str(text))

    def settle(self, text: str) -> None:
        """Replace the success label after the phase resolves its action.

        Some phases cannot know whether they created or reused an artifact
        until the underlying operation returns.  Keeping that distinction on
        the phase preserves one action path while still rendering the action
        that actually occurred.
        """
        self._settled = str(text)

    def fail(self, reason: str = '', *, tail=(), fix: str | None = None) -> None:
        """Mark this phase failed: ``reason`` on the ✗ line, ``tail`` as the
        dim captured output excerpt, ``fix`` as the next-action command."""
        self._failed = (reason, [str(t) for t in tail], fix)

    def __enter__(self) -> _Phase:
        self._t0 = time.monotonic()
        o, s = self._o, self._o._s
        self._mode = 'plain'
        if o._animate and not o._verbose:
            o._set_state(self.label)
            if o._live is not None:
                self._mode = 'shared'
        elif o._animate and _acquire_live(s):
            try:
                self._rich = _start_rich_spinner(s, f'{self.label}{glyph("…", s)}')
                self._mode = 'spinner'
            except Exception:  # noqa: BLE001 — a broken spinner must never break the work
                _release_live(s)
                self._rich = None
        if self._mode == 'plain':
            s.write(f'  {self.label} {glyph("…", s)}\n')
            s.flush()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        o, s = self._o, self._o._s
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the spinner line in place
            except Exception:  # noqa: BLE001 — teardown hiccups must not eat the result
                pass
            finally:
                _release_live(s)
                self._rich = None
        if exc_type is not None and self._failed is None:
            msg = str(exc) if exc is not None else ''
            reason = f'{exc_type.__name__}: {msg}' if msg else exc_type.__name__
            self._failed = (reason, [], None)
        if self._failed is not None:
            o._clear_live()  # nothing may render beneath an active live row
            reason, tail, fix = self._failed
            _step('fail', self.label, detail=(reason or None), elapsed=elapsed, stream=s)
            bar = glyph('│', s)
            for t in tail:
                s.write('    ' + style(f'{bar} {t}', 'dim', stream=s) + '\n')
            if fix:
                fix_hint(fix, stream=s)
            s.flush()
            return False
        if self._mode == 'shared':
            # Quiet single-line mode: the shared row simply morphs to the
            # next state; the terminal verdict carries the total.
            return False
        _step('ok', self._settled, elapsed=elapsed, stream=s)
        if o._verbose:
            for d in self._details:
                s.write('    ' + style(d, 'dim', stream=s) + '\n')
        s.flush()
        return False


class _PhaseStream:
    """Grouped live phase lines for a mutating verb.

    Default on a capable TTY: ONE live line that morphs through the group's
    states and leaves no per-state record. ``verbose`` settles each state to
    its own line. Captured/legacy streams keep the full announce + settle
    record — logs need what the eye only glimpsed.
    """

    def __init__(self, *, stream=None, verbose: bool = False) -> None:
        self._s = _resolve(stream)
        self._verbose = verbose
        self._animate = use_color(self._s)
        self._live = None  # the shared morphing row: (progress, task_id)

    def _set_state(self, label: str) -> None:
        """Morph the shared row to ``label`` (starting it on first use);
        degrade to the plain announce tier when the stream is contended or
        the row breaks — never let rendering break the work."""
        if self._live is None:
            if not _acquire_live(self._s):
                self._animate = False
                return
            try:
                self._live = _start_state_line(self._s)
            except Exception:  # noqa: BLE001
                _release_live(self._s)
                self._live = None
                self._animate = False
                return
        rp, tid = self._live
        try:
            rp.update(tid, description=f'{label}{glyph("…", self._s)}',
                      t0=time.monotonic())
        except Exception:  # noqa: BLE001 — a broken update must never break the work
            pass

    def _clear_live(self) -> None:
        if self._live is None:
            return
        rp, _ = self._live
        try:
            rp.stop()  # transient=True clears the row in place
        except Exception:  # noqa: BLE001 — teardown must not eat what follows
            pass
        finally:
            _release_live(self._s)
            self._live = None

    def phase(self, label: str, settled: str | None = None) -> _Phase:
        """Open one phase: ``with ph.phase('fetching latest version',
        settled='fetched latest version'): ...``. Conditional phases simply
        aren't opened — nothing renders for work that doesn't run."""
        return _Phase(self, label, settled)

    def __enter__(self) -> _PhaseStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._clear_live()
        return None


def phases(*, stream=None, verbose: bool = False) -> _PhaseStream:
    """The grouped live phase stream for a mutating verb.

    On a capable TTY the group owns ONE live line: each state morphs through
    it in place (spinner + per-state elapsed) and settles nothing — the
    verb's terminal verdict closes the group with the total. ``verbose``
    settles each state to its own quiet line with ``detail`` sub-lines.
    A failure expands on every tier: the failing state's ``✗`` line, its dim
    captured tail, and a ``fix:`` next action. Captured streams always get
    the announce + settle record — no escapes, no repaints.

    While the group's row is live, do not write directly to the stream
    between phases (same caveat as :class:`_Task`): route interstitial lines
    through ``detail`` or render them after the group settles.
    """
    return _PhaseStream(stream=stream, verbose=verbose)


# Progress-bar cells — statusline-matched: binary ▮/▯ cells, no partials,
# no caps. Fill carries the cyan accent (green is outcomes-only); the
# remainder is dim.
_BAR_FILLED = '▮'
_BAR_EMPTY = '▯'


def _bar(done: int, total: int, width: int, *, stream=None) -> str:
    """A proportional bar of visible width ``width``.

    Capable UTF-8 terminals get statusline-style cells — accent-tinted ``▮``
    fill, dim ``▯`` remainder. Everything else (legacy code page, pipe,
    captured stream) degrades to ``[####....]`` with no color, so the width
    is stable and nothing leaks escape codes."""
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    if use_unicode(stream):
        whole = min(width, int(round(frac * width)))
        filled = style(_BAR_FILLED * whole, 'cyan', stream=stream)
        rest = style(_BAR_EMPTY * (width - whole), 'dim', stream=stream)
        return f'{filled}{rest}'
    filled = int(frac * width)
    return f"[{'#' * filled}{'.' * (width - filled)}]"


def _start_rich_bar(
    stream,
    label: str,
    total: int,
    width: int,
    *,
    prefix: str = '',
    gradient: tuple[str, str] | None = None,
):
    """A transient Rich bar row: ``label ▮▮▮▯▯▯ 62% ~2 min note``.

    Determinate rows repaint only when durable progress or their note changes;
    indeterminate work uses :func:`task`. ``prefix`` carries the owning
    lifecycle rail's connector so a bar that borrows the rail's row stays
    joined to the group instead of floating at column 0. Returns ``(progress,
    task_id)``; the caller feeds real progress via ``update``.
    """
    from rich.progress import Progress as _RichProgress
    from rich.progress import ProgressColumn
    from rich.text import Text

    from ._console import console_for

    class _Prefix(ProgressColumn):
        def render(self, task):
            return Text(prefix, style='dim')

    class _Desc(ProgressColumn):
        def render(self, task):  # plain Text: labels may contain '[' (paths)
            return Text(str(task.description), no_wrap=True, overflow='ellipsis')

    class _Pct(ProgressColumn):
        def render(self, task):
            pct = int(task.completed * 100 // task.total) if task.total else 0
            return Text(f'{pct:3d}%')

    class _CoarseEta(ProgressColumn):
        def render(self, task):
            return Text(str(task.fields.get('eta') or ''), style='dim')

    class _Note(ProgressColumn):
        def render(self, task):
            # Truncate, never wrap: a long note must not break the bar row
            # onto a second line (the bug the note channel exists to fix).
            return Text(str(task.fields.get('note') or ''), style='yellow',
                        no_wrap=True, overflow='ellipsis')

    class _Cells(ProgressColumn):
        # Statusline-matched ▮/▯ cells (this tier is UTF-8 by construction);
        # accent fill, dim remainder — green stays reserved for outcomes.
        def render(self, task):
            frac = (task.completed / task.total) if task.total else 0.0
            whole = min(width, int(round(max(0.0, min(1.0, frac)) * width)))
            cells = Text()
            if gradient is None:
                cells.append(_BAR_FILLED * whole, style='cyan')
            else:
                start = tuple(int(gradient[0][index:index + 2], 16) for index in (1, 3, 5))
                end = tuple(int(gradient[1][index:index + 2], 16) for index in (1, 3, 5))
                denominator = max(1, width - 1)
                for index in range(whole):
                    color = tuple(
                        round(left + (right - left) * index / denominator)
                        for left, right in zip(start, end, strict=True)
                    )
                    cells.append(
                        _BAR_FILLED,
                        style=f'#{color[0]:02X}{color[1]:02X}{color[2]:02X}',
                    )
            cells.append(_BAR_EMPTY * (width - whole), style='dim')
            return cells

    rp = _RichProgress(
        *((_Prefix(),) if prefix else ()),
        _Desc(),
        _Cells(),
        _Pct(),
        _CoarseEta(),
        _Note(),
        console=console_for(stream),
        transient=True,
        auto_refresh=False,
        redirect_stdout=False,
        redirect_stderr=False,
    )
    rp.start()
    task_id = rp.add_task(label, total=total, note='', eta='')
    from daecore.term.live_region import _LIVE_CONSOLES

    _LIVE_CONSOLES[id(stream)] = rp.console
    return rp, task_id


class Progress:
    """Render a live progress bar on ``stream``.

    A color-capable UTF-8 TTY gets one transient line —
    ``label ▮▮▮▯▯▯ 62%  ~2 min``. It repaints only when durable work advances,
    avoiding spinner flicker on long batches. Bar and ETA reflect real progress
    fed through ``update``.
    A plain TTY gets an in-place bar refreshed on change (throttled by
    ``min_interval``, no spinner). Non-TTY streams stay machine-friendly: one
    sparse line per ``milestone_pct`` boundary (``label: 25% (250/1000)``),
    no carriage returns. ``close()`` stops the animation, prints a step-style
    ``✓`` result line on TTYs, and preserves the old ``label: done/total in
    elapsed`` record for non-TTY streams.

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
        milestone_pct: int = 10,
        min_interval: float = 0.2,
        eta_min_elapsed: float = 8.0,
        eta_min_updates: int = 3,
        show_eta: bool = True,
        gradient: tuple[str, str] | None = None,
    ) -> None:
        # Call sites disagree on whether to pre-indent the label; the register
        # owns the margin, so normalize once and every tier renders the same
        # label — including the non-TTY milestone lines, which used to carry a
        # call site's stray indent into otherwise machine-readable output.
        self.label = str(label).strip()
        self.total = max(0, int(total))
        self.stream = stream if stream is not None else sys.stderr
        # Fit the bar to the terminal so the whole line (label+bar+pct+eta)
        # never wraps on a narrow terminal — a wrapped bar reads as broken. Floor
        # at 6 cells so it stays a recognizable bar; never widen past the request.
        self.width = max(
            6, min(width, _term_width(self.stream) - (len(self.label) + 20)))
        self.milestone_pct = max(1, int(milestone_pct))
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
        self._next_milestone = self.milestone_pct
        self._last_line_len = 0
        self._last_frame_key: tuple[int, str] | None = None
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
        self._rail_token = (None, False)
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
        self._eta_epoch_done = self._done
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
        advanced = self._done > self._eta_last_done
        if advanced:
            self._eta_updates += 1
            self._eta_last_done = self._done
        if self._done >= self.total:
            self._eta_seconds = None
            return ''
        epoch_elapsed = elapsed - self._eta_epoch_elapsed
        epoch_done = self._done - self._eta_epoch_done
        if advanced and epoch_elapsed > 0 and epoch_done > 0:
            # Rate measured inside the epoch, applied to the work the epoch
            # still owes. At the (0.0, 0) origin this is the lifetime
            # projection ``elapsed * total / done`` exactly.
            projected_finish = self._eta_epoch_elapsed + epoch_elapsed * (
                (self.total - self._eta_epoch_done) / epoch_done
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
        """Static (plain-TTY) frame: ``label  ▕bar▏  62%  ~2 min`` (no spinner)."""
        bar = _bar(self._done, self.total, self.width, stream=self.stream)
        parts = [self.label, bar, f'{pct:3d}%']
        if eta:
            parts.append(eta)
        return self._with_note('  '.join(parts))

    def _with_note(self, line: str) -> str:
        """Ride the transient note on the SAME line as the bar, truncated to fit
        the terminal, so a throttle/status message updates in place instead of
        breaking the bar onto a new line. Dropped (not wrapped) when there is no
        room — a missing note beats a broken-looking bar."""
        if not self._note:
            return line
        avail = _term_width(self.stream) - len(_ANSI_RE.sub('', line)) - 2
        if avail < 4:
            return line
        return line + '  ' + style(_truncate(self._note, avail), 'yellow', stream=self.stream)

    def _ensure_rich(self) -> None:
        """Start the transient Rich bar once; degrade on a contended stream.

        When another live region already owns this stream (Rich is one region
        per console), this instance drops to sparse milestone lines — static
        output that cannot fight the active region's repaints.
        """
        if self._rich is not None or self._closed:
            return
        if self._rail is not None:
            if not self._rail._lend_live_region():
                return
            self._borrowed_live = True
        elif not _acquire_live(self.stream):
            self._color_tty = False
            self._tty = False
            return
        # A borrowed rail row keeps the group's connector, and the cells it
        # costs come out of the bar so the row still fits one physical line.
        prefix = glyph('│', self.stream) if self._borrowed_live else ''
        try:
            rich_options = {'prefix': prefix}
            if self.gradient is not None:
                rich_options['gradient'] = self.gradient
            self._rich = _start_rich_bar(
                self.stream,
                self.label,
                self.total,
                max(6, self.width - 2) if prefix else self.width,
                **rich_options,
            )
        except Exception:  # noqa: BLE001 — a broken bar must never break the work
            if self._borrowed_live:
                self._rail._reclaim_live_region()
                self._borrowed_live = False
            else:
                _release_live(self.stream)
            self._rich = None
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
        text = (text or '').strip()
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
        if self._rail is not None:
            return
        if not self._tty and text:
            try:
                self.stream.write(f'{self.label.strip()}: {text}\n')
                self.stream.flush()
            except Exception:  # noqa: BLE001 — a note must never break ingest
                pass

    def update(self, done: int) -> None:
        if self._closed or self.total <= 0:
            return
        self._done = min(int(done), self.total)
        now = time.monotonic()
        eta = self._eta(now - self._start)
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
            frame_key = (pct, eta)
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
            visible = len(_ANSI_RE.sub('', line))
            pad = ' ' * max(0, self._last_line_len - visible)
            self._last_line_len = visible
            self.stream.write(f'\r{line}{pad}')
            self.stream.flush()
        elif pct >= self._next_milestone or self._done == self.total:
            while self._next_milestone <= pct:
                self._next_milestone += self.milestone_pct
            self.stream.write(
                f'{self.label}: {pct}% ({self._done}/{self.total})\n'
            )
            self.stream.flush()

    def close(self, status: str = 'ok') -> None:
        if self._closed or self.total <= 0:
            self._closed = True
            if self._rail is not None:
                rail = self._rail
                self._rail = None
                rail._end_activity()
                if self._borrowed_live:
                    rail._reclaim_live_region()
                    self._borrowed_live = False
            _resume_lifecycle_rail(self._rail_token)
            self._rail_token = (None, False)
            return
        self._closed = True
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the bar line in place
            except Exception:  # noqa: BLE001 — teardown must not eat the result line
                pass
            finally:
                if self._rail is None:
                    _release_live(self.stream)
                self._rich = None
        elapsed = _fmt_secs(time.monotonic() - self._start)
        interrupted = status in {'cancel', 'cancelled', 'interrupted'}
        if self._rail is not None:
            rail = self._rail
            self._rail = None
            rail._end_activity()
            if self._borrowed_live:
                rail._reclaim_live_region()
                self._borrowed_live = False
            if status != 'ok' and not interrupted:
                _step(
                    status,
                    self.label.strip(),
                    detail=('failed' if status == 'fail' else None),
                    elapsed=elapsed,
                    stream=self.stream,
                )
            return
        try:
            if self._tty:
                if not self._color_tty and self._last_line_len:
                    self.stream.write('\r' + (' ' * self._last_line_len) + '\r')
                    self.stream.flush()
                _step('skip' if interrupted else status, self.label.strip(),
                      detail=(
                          'cancelled' if interrupted
                          else 'failed' if status == 'fail'
                          else None
                      ),
                      elapsed=elapsed, stream=self.stream)
                if interrupted:
                    _mark_interrupt_receipt()
            else:
                state = (
                    'cancelled' if interrupted
                    else 'failed' if status == 'fail'
                    else f'{self._done}/{self.total}'
                )
                self.stream.write(f'{self.label}: {state} in {elapsed}\n')
                self.stream.flush()
        finally:
            _resume_lifecycle_rail(self._rail_token)
            self._rail_token = (None, False)

    def __enter__(self) -> Progress:
        self._rail = _active_lifecycle_rail(self.stream)
        if self._rail is not None:
            self._rail._begin_activity(self.label.strip())
            return self
        self._rail_token = _suspend_lifecycle_rail(self.stream)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # A non-null exc_type means the wrapped work raised — render failure, not
        # a green success line, so a failed embed/classify can't read as done.
        interrupted = (
            isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        )
        self.close('interrupted' if interrupted else 'fail' if exc_type else 'ok')
