"""Lifecycle rails: the connected staged-flow register for foreground verbs.

One spinner row per stream carries work; selected completed stages, anomalies
and granted approvals persist above the closing verdict. Region ownership
and the rail registry live in :mod:`daecore.term.live_region`; this module
renders through them.
"""
from __future__ import annotations

import time
from contextlib import suppress
from contextvars import ContextVar

from daecore.term.safety import safe_text

from daecore.term.capabilities import (
    _resolve,
    glyph,
    style,
    term_width,
    use_color,
    use_unicode,
)
from daecore.term.live_region import (
    _ACTIVE_LIFECYCLE_RAILS,
    _acquire_live,
    _active_lifecycle_rail,
    _active_live_renderer,
    _release_live,
    _resume_lifecycle_rail,
    _start_renderer,
    _stop_renderer,
    _suspend_lifecycle_rail,
)
from daecore.term.rendering import (
    _align_right,
    _emit_text,
    _flush_terminal,
    _fmt_secs,
    _row_width,
    _truncate,
    _visible_len,
    _wrap_text,
)

_LIFECYCLE_MARKS = {
    'resolved': ('◇', ('cyan',)),
    'preflight': ('◇', ('cyan',)),
    'approval': ('◆', ('cyan', 'bold')),
    'apply': ('●', ('cyan', 'bold')),
    'verify': ('◇', ('cyan',)),
    'ready': ('✓', ('green', 'bold')),
    'complete': ('✓', ('green', 'bold')),
    'partial': ('▲', ('yellow', 'bold')),
    'interrupted': ('■', ('yellow', 'bold')),
    'failed': ('✗', ('red', 'bold')),
    'skip': ('○', ('dim',)),
}

_LIFECYCLE_VERDICTS = {
    'ready': 'Ready',
    'memory-ready': 'Memory ready',
    'complete': 'Complete',
    'partial': 'Needs attention',
    'interrupted': 'Cancelled',
    'failed': 'Failed',
    'skip': 'Skipped',
}

_INTERRUPT_RECEIPT: ContextVar[bool] = ContextVar(
    'daecore_interrupt_receipt', default=False,
)


def _mark_interrupt_receipt() -> None:
    _INTERRUPT_RECEIPT.set(True)


def _reset_interrupt_receipt() -> None:
    _INTERRUPT_RECEIPT.set(False)


def _consume_interrupt_receipt() -> bool:
    rendered = _INTERRUPT_RECEIPT.get()
    _INTERRUPT_RECEIPT.set(False)
    return rendered

def _start_state_line(stream, *, prefix: str = '', label: str = ''):
    """The shared morphing state row: ``⠋ <state>…  3.2s``.

    One live row for a whole phase group — the description and the per-state
    clock (``t0`` task field) are updated as states change, so operations
    flow through a single terminal line instead of stacking settled lines.
    """
    from rich.progress import ProgressColumn, SpinnerColumn
    from rich.text import Text

    from ._console import progress_for

    class _Desc(ProgressColumn):
        def __init__(self):
            super().__init__()
            self._description = None
            self._text = Text()

        def render(self, task):  # plain Text: labels may contain '[' (paths)
            # Width is cached by the renderer, never probed per column/frame.
            label_width = max(1, rp.console.width - 3 - 7 - 3 - (len(prefix) + 1 if prefix else 0))
            key = task.description, label_width
            if key != self._description:
                self._description = key
                shown = _truncate(str(task.description), label_width)
                self._text = Text(shown + '...', overflow='ellipsis', no_wrap=True)
            return self._text

    class _StateElapsed(ProgressColumn):
        def render(self, task):
            t0 = task.fields.get('t0')
            return Text(_fmt_secs(time.monotonic() - t0) if t0 else '', style='dim')

    class _Prefix(ProgressColumn):
        def render(self, task):
            return Text(prefix, style='dim')

    columns = []
    if prefix:
        columns.append(_Prefix())
    columns.extend((
        SpinnerColumn('dots' if use_unicode(stream) else 'line', style='cyan'),
        _Desc(),
        _StateElapsed(),
    ))
    # Keep the state region to one physical row and leave the terminal's final
    # cell unused. Filling that cell can trigger an implicit Windows auto-wrap,
    # which turns every cursor repaint into another visible row.
    rp = progress_for(stream, *columns, refresh_per_second=10)
    return _start_renderer(stream, rp, label, total=None, t0=time.monotonic())


class LifecycleRail:
    """Connected lifecycle register for staged or mutating foreground verbs.

    A color UTF-8 TTY gets one spinner row that morphs through routine stages.
    Selected completed stages and granted approvals persist above the closing
    verdict. Captured and legacy tiers keep the same compact semantic record
    without cursor movement: start, persistent receipts, final state.
    """

    def __init__(self, title: str, *, stream=None) -> None:
        self.title = safe_text(title)
        self._s = _resolve(stream)
        try:
            self._tty = bool(self._s.isatty())
        except Exception:  # noqa: BLE001 - unknown streams use captured form
            self._tty = False
        self._live = self._tty and use_color(self._s) and use_unicode(self._s)
        self._finished = False
        self._active: tuple[str, str, str | None] | None = None
        self._settled: str | None = None
        self._stage_started = 0.0
        self._suspended = False
        self._owns_live = False
        self._rich = None
        self._manual_row = False
        self._activities: list[tuple[str, str | None]] = []
        self._transient: tuple[str, str | None] | None = None
        self._t0 = 0.0

    def __enter__(self) -> LifecycleRail:
        self._t0 = time.monotonic()
        try:
            if self._live and _acquire_live(self._s):
                self._owns_live = True
                mark = style(glyph('┌', self._s), 'cyan', stream=self._s)
                self._s.write(f'{mark}  {style(self.title, "bold", stream=self._s)}\n')
            else:
                self._live = False
                self._s.write(f'  {self.title}\n')
            _ACTIVE_LIFECYCLE_RAILS[id(self._s)] = self
            _flush_terminal(self._s)
        except BaseException:
            self._release()
            raise
        return self

    @property
    def finished(self) -> bool:
        """Whether a terminal lifecycle verdict has already been rendered."""
        return self._finished

    def stage(
        self,
        kind: str,
        label: str,
        *,
        detail: str | None = None,
        settled: str | None = None,
    ) -> None:
        """Advance a stage; an optional settled label records successful work.

        Only a successful advance or terminal success settles that label.
        Failure and cancellation never turn an unfinished stage into success.
        """
        kind = safe_text(kind)
        label = safe_text(label)
        detail = safe_text(detail) if detail is not None else None
        settled = safe_text(settled) if settled is not None else None
        self._transient = None
        if self._active is not None:
            if kind not in {'failed', 'partial', 'interrupted', 'skip'} and self._settled:
                self.complete_stage()
            elif self._active[0] == 'approval' and not self._is_persistent(kind):
                self._persist_active()
            else:
                self._activities.clear()
        self._active = (kind, label, detail)
        self._settled = settled
        self._stage_started = time.monotonic()
        if self._is_persistent(kind):
            self._persist_active()
        else:
            self._set_live_state(reset_clock=True)

    def approval_granted(self, *, detail: str) -> None:
        """Settle the active approval row with evidence of granted intent.

        Approval stages begin as prospective prompts and are persisted only
        when the command advances. Callers use this boundary after a positive
        decision so the durable receipt describes what was accepted, not what
        the prompt previously required.
        """
        if self._active is None or self._active[0] != 'approval':
            raise RuntimeError('no active approval stage to settle')
        kind, label, _prospective_detail = self._active
        self._active = (kind, label, safe_text(detail))
        self._persist_active()

    @staticmethod
    def _is_persistent(kind: str) -> bool:
        return kind in {'failed', 'partial', 'interrupted', 'skip'}

    def _display_state(self) -> tuple[str, str | None] | None:
        if self._activities:
            return self._activities[-1]
        if self._transient is not None:
            return self._transient
        if self._active is None:
            return None
        _kind, label, detail = self._active
        return label, detail

    def _display_text(self) -> str:
        state = self._display_state()
        if state is None:
            return ''
        label, detail = state
        body = label
        if detail:
            body += f' {glyph("—", self._s)} {detail}'
        return body

    def _active_line(self) -> str:
        body = self._display_text()
        width = max(12, term_width(self._s))
        return _truncate(body, width)

    def _set_live_state(self, *, reset_clock: bool = False) -> None:
        if not self._live or self._display_state() is None or self._suspended:
            return
        description = self._display_text()
        if self._rich is None:
            try:
                self._rich = _start_state_line(self._s, prefix=glyph('│', self._s))
            except Exception:  # noqa: BLE001 - display failure must not break command work
                self._rich = None
                self._manual_row = True
                self._s.write(self._active_line())
                _flush_terminal(self._s)
                return
        rp, task_id = self._rich
        fields = {'description': description}
        if reset_clock:
            fields['t0'] = time.monotonic()
        try:
            rp.update(task_id, **fields)
            rp.refresh()
        except Exception:  # noqa: BLE001 - preserve work if the animation breaks
            self._stop_live_row()
            self._manual_row = True
            self._s.write(self._active_line())
            _flush_terminal(self._s)

    def _erase_active(self) -> None:
        if self._manual_row and not self._suspended:
            self._s.write('\r\x1b[2K')
            self._manual_row = False

    def _stop_live_row(self) -> None:
        if self._rich is not None:
            rp, _ = self._rich
            self._rich = None
            _stop_renderer(self._s, rp)
        self._erase_active()

    @staticmethod
    def _settled_kind(kind: str) -> str:
        if kind == 'approval':
            return 'apply'
        if kind in {'failed', 'partial', 'interrupted', 'skip'}:
            return kind
        return 'resolved'

    def _persist_active(self) -> None:
        if self._active is None:
            return
        self._stop_live_row()
        kind, label, detail = self._active
        if not self._live:
            line = f'  {kind}: {label}'
            if detail:
                line += f' {glyph("—", self._s)} {detail}'
            self._s.write(line + '\n')
        else:
            settled_kind = self._settled_kind(kind)
            mark_ch, codes = _LIFECYCLE_MARKS.get(settled_kind, ('◇', ('cyan',)))
            mark = style(glyph(mark_ch, self._s), *codes, stream=self._s)
            prefix = f'{mark}  {label}'
            if not detail:
                self._s.write(prefix + '\n')
            else:
                separator = f' {glyph("—", self._s)} '
                available = max(12, term_width(self._s) - _visible_len(prefix + separator))
                chunks = _wrap_text(str(detail), available)
                self._s.write(prefix + separator + chunks[0] + '\n')
                connector = style(glyph('│', self._s), 'dim', stream=self._s)
                continuation = f'{connector}  ' + ' ' * max(0, _visible_len(label) + 2)
                for chunk in chunks[1:]:
                    self._s.write(continuation + chunk + '\n')
        self._active = None
        self._activities.clear()
        self._transient = None
        _flush_terminal(self._s)

    def _discard_active(self) -> None:
        self._stop_live_row()
        self._active = None
        self._activities.clear()
        self._transient = None
        self._settled = None

    def _write_timed(self, prefix: str, label: str, elapsed: str, *, continuation=None) -> None:
        """Wrap durable labels without dropping words to make room for time."""
        row_width = _row_width(self._s) - 1  # Leave Windows' auto-wrap cell unused.
        width = max(8, row_width - _visible_len(prefix))
        chunks = _wrap_text(label, width) if self._tty else [label]
        for chunk in chunks[:-1]:
            self._s.write(prefix + chunk + '\n')
            prefix = continuation if continuation is not None else prefix
        body = prefix + chunks[-1]
        when = style(elapsed, 'dim', stream=self._s)
        if self._tty and _visible_len(body) + len(elapsed) + 2 > row_width:
            self._s.write(body + '\n')
            body = continuation if continuation is not None else prefix
        self._s.write((_align_right(body, when, self._s, width=row_width) if self._tty else f'{body}  [{elapsed}]') + '\n')

    def complete_stage(self) -> None:
        """Record a selected stage after its caller confirms completion."""
        label = self._settled
        if not label:
            return
        elapsed = _fmt_secs(max(0.0, time.monotonic() - self._stage_started))
        self._discard_active()
        prefix = style(glyph('│', self._s), 'dim', stream=self._s) + '  ' if self._live else '  '
        self._write_timed(prefix, label, elapsed)
        _flush_terminal(self._s)

    def _suspend_for_output(self) -> None:
        if self._suspended or (self._active is None and not self._activities):
            return
        self._stop_live_row()
        self._suspended = True

    def _resume_after_output(self) -> None:
        if not self._suspended:
            return
        self._suspended = False
        self._set_live_state()

    def _begin_activity(self, label: str, detail: str | None = None) -> None:
        """Temporarily replace the active lifecycle description."""
        previous = self._transient
        self._transient = None
        self._activities.append((safe_text(label), safe_text(detail) if detail is not None else None))
        try:
            self._set_live_state(reset_clock=True)
        except BaseException:
            self._activities.pop()
            self._transient = previous
            with suppress(BaseException):
                self._set_live_state(reset_clock=True)
            raise

    def _update_progress(self, label: str, done: int, total: int, note: str) -> bool:
        """Let a full-screen owner render measured work in its existing region."""
        return False

    def _end_activity(self) -> None:
        if self._activities:
            self._activities.pop()
        self._set_live_state(reset_clock=True)

    def _update_activity(self, detail: str | None) -> None:
        if not self._activities:
            return
        label, _ = self._activities[-1]
        self._activities[-1] = (label, safe_text(detail) if detail is not None else None)
        self._set_live_state()

    def _show_transient(self, label: str, detail: str | None = None) -> None:
        """Show a routine success/info event until the next lifecycle event."""
        self._transient = (safe_text(label), safe_text(detail) if detail is not None else None)
        self._set_live_state(reset_clock=True)

    def _lend_live_region(self) -> bool:
        """Pause the spinner while a nested measurable bar owns the row."""
        if not self._live:
            return False
        self._stop_live_row()
        self._suspended = True
        return True

    def _reclaim_live_region(self) -> None:
        if self._suspended:
            self._suspended = False
        self._set_live_state(reset_clock=True)

    def _release(self) -> None:
        if _ACTIVE_LIFECYCLE_RAILS.get(id(self._s)) is self:
            _ACTIVE_LIFECYCLE_RAILS.pop(id(self._s))
        if self._owns_live:
            self._owns_live = False
            _release_live(self._s)

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None) -> None:
        """Close the rail exactly once with a terminal lifecycle state."""
        if self._finished:
            return
        self._finished = True
        try:
            status = safe_text(status)
            detail = safe_text(detail) if detail is not None else None
            title = safe_text(title) if title is not None else None
            if status in {'complete', 'ready', 'memory-ready'}:
                self.complete_stage()
            verdict_text = title or _LIFECYCLE_VERDICTS.get(status, status.replace('-', ' ').capitalize())
            elapsed = _fmt_secs(max(0.0, time.monotonic() - self._t0))
            if not self._live:
                line = f'  {verdict_text}'
                if detail:
                    line += f' {glyph("—", self._s)} {detail}'
                self._discard_active()
                self._write_timed('', line, elapsed)
                _flush_terminal(self._s)
                return
            # The last active row is transient. In particular, an approval that
            # never advanced must not become a false granted-approval receipt.
            self._discard_active()
            connector = style(glyph('│', self._s), 'dim', stream=self._s)
            mark_ch, codes = _LIFECYCLE_MARKS.get(status, ('', ('dim',)))
            close = style(glyph('└', self._s), *codes, stream=self._s)
            verdict = style(
                f'{glyph(mark_ch, self._s)} {verdict_text}'.strip(),
                *codes,
                stream=self._s,
            )
            body = f'{close}  {verdict}'
            elapsed_text = style(elapsed, 'dim', stream=self._s)
            separator = f' {glyph("—", self._s)} '
            if detail and (
                _visible_len(body + separator + detail)
                + 2
                + _visible_len(elapsed_text)
                > _row_width(self._s)
            ):
                # Keep the closing verdict and elapsed time on one stable row.
                # Long receipt text is rendered immediately above it, still inside
                # the rail, instead of pushing the terminal beyond COLUMNS.
                detail_prefix = f'{connector}  '
                available = max(8, _row_width(self._s) - 1 - _visible_len(detail_prefix))
                for chunk in _wrap_text(str(detail), available):
                    self._s.write(detail_prefix + chunk + '\n')
            elif detail:
                body += separator + detail
            # Titles may be outcome-specific and longer than the old fixed
            # verdict vocabulary. Keep every word on narrow terminals.
            self._write_timed(f'{close}  ', body.removeprefix(f'{close}  '), elapsed, continuation='   ')
            _flush_terminal(self._s)
        finally:
            self._release()

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if not self._finished:
                interrupted = (
                    isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
                )
                if exc_type is None or interrupted:
                    self.finish('interrupted')
                    if interrupted:
                        _mark_interrupt_receipt()
                else:
                    self.finish('failed', detail=str(exc) if exc is not None else exc_type.__name__)
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
        return False


def lifecycle(title: str, *, stream=None) -> LifecycleRail:
    """Create the connected staged-flow register for one foreground verb."""
    return LifecycleRail(title, stream=stream)


class ChildFlow:
    """Render composed child stages without opening or closing a parent rail.

    A parent lifecycle remains the sole owner of dependency-order kinds and
    the terminal verdict. Child stages become ordinary subordinate detail
    rows, so a refresh that restarts the daemon cannot jump the parent graph
    backward from apply to resolved/preflight or emit a second close glyph.
    """

    def __init__(self, *, stream=None) -> None:
        self._s = _resolve(stream)
        self._parent = _active_lifecycle_rail(self._s)
        try:
            self._tty = bool(self._s.isatty())
        except Exception:  # noqa: BLE001 - unknown streams use captured form
            self._tty = False
        self._live = self._tty and use_color(self._s) and use_unicode(self._s)
        self._rich = None
        self._owns_live = False
        self._suspended = False
        self._finished = False
        self._current: tuple[str, str | None] | None = None
        self._activities: list[tuple[str, str | None]] = []
        self.finished = False
        # A same-process child delegates to the already-active parent rail.
        # A connected subprocess has no such parent, so register this compact
        # rail to fold ordinary term.step/task/progress output into its loader.
        if self._parent is None:
            _ACTIVE_LIFECYCLE_RAILS[id(self._s)] = self

    def stage(
        self,
        kind: str,
        label: str,
        *,
        detail: str | None = None,
        settled: str | None = None,
    ) -> None:
        if self._finished:
            return
        if self._parent is not None:
            self._parent._show_transient(label, detail)
            return
        self._current = (safe_text(label), safe_text(detail) if detail is not None else None)
        self._set_live_state(reset_clock=True)
        if not self._live and self._tty:
            # A renderer that cannot start or has failed still announces work
            # through the ordinary terminal boundary, respecting other output.
            _emit_text(self._s, f'  {safe_text(label)}' + (f' {glyph("—", self._s)} {safe_text(detail)}' if detail else '') + '\n')

    def complete_stage(self) -> None:
        """The parent owns completed major stages, not composed child work."""

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        self.finished = True
        if self._parent is None:
            try:
                self._stop_live_row()
            finally:
                if _ACTIVE_LIFECYCLE_RAILS.get(id(self._s)) is self:
                    _ACTIVE_LIFECYCLE_RAILS.pop(id(self._s))
                if self._owns_live:
                    self._owns_live = False
                    _release_live(self._s)

    def __enter__(self) -> ChildFlow:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._finished:
            self.finish('failed' if exc_type is not None else 'complete')
        return False

    def _display_state(self) -> tuple[str, str | None] | None:
        if self._activities:
            return self._activities[-1]
        return self._current

    def _update_progress(self, label: str, done: int, total: int, note: str) -> bool:
        return self._parent is not None and self._parent._update_progress(label, done, total, note)

    def _set_live_state(self, *, reset_clock: bool = False) -> None:
        state = self._display_state()
        if not self._live or state is None or self._suspended:
            return
        label, detail = state
        description = label + (f' {glyph("—", self._s)} {detail}' if detail else '')
        if self._rich is None:
            if not self._owns_live:
                if not _acquire_live(self._s):
                    self._live = False
                    return
                self._owns_live = True
            try:
                self._rich = _start_state_line(self._s, prefix=glyph('│', self._s))
            except BaseException as exc:
                _release_live(self._s)
                self._owns_live = False
                if not isinstance(exc, Exception):
                    raise
                self._live = False
                return
        rp, task_id = self._rich
        fields = {'description': description}
        if reset_clock:
            fields['t0'] = time.monotonic()
        try:
            rp.update(task_id, **fields)
            rp.refresh()
        except Exception:  # noqa: BLE001 - rendering cannot break child work
            self._stop_live_row()
            self._live = False

    def _stop_live_row(self) -> None:
        if self._rich is not None:
            rp, _ = self._rich
            self._rich = None
            _stop_renderer(self._s, rp)
        # Stopping a renderer does not end the flow's ownership. A nested bar
        # borrows this slot and its logging guard; finish releases them together.

    def _show_transient(self, label: str, detail: str | None = None) -> None:
        self.stage('event', label, detail=detail)

    def _suspend_for_output(self) -> None:
        if self._suspended:
            return
        self._stop_live_row()
        self._suspended = True

    def _resume_after_output(self) -> None:
        if not self._suspended:
            return
        self._suspended = False
        self._set_live_state()

    def _begin_activity(self, label: str, detail: str | None = None) -> None:
        self._activities.append((safe_text(label), safe_text(detail) if detail is not None else None))
        try:
            self._set_live_state(reset_clock=True)
        except BaseException:
            self._activities.pop()
            with suppress(BaseException):
                self._set_live_state(reset_clock=True)
            raise

    def _end_activity(self) -> None:
        if self._activities:
            self._activities.pop()
        self._set_live_state(reset_clock=True)

    def _update_activity(self, detail: str | None) -> None:
        if not self._activities:
            return
        label, _ = self._activities[-1]
        self._activities[-1] = (label, safe_text(detail) if detail is not None else None)
        self._set_live_state()

    def _lend_live_region(self) -> bool:
        if not self._live:
            return False
        self._stop_live_row()
        self._suspended = True
        return True

    def _reclaim_live_region(self) -> None:
        self._suspended = False
        self._set_live_state(reset_clock=True)


def child_flow(*, stream=None) -> ChildFlow:
    """Create a subordinate renderer for a composed command."""
    return ChildFlow(stream=stream)


class _SuspendedLiveOutput:
    """Temporarily clear the active renderer around output that bypasses term."""

    def __init__(self, stream=None) -> None:
        self._s = _resolve(stream)
        self._token = (None, False)
        self._renderer = None

    def __enter__(self):
        try:
            self._token = _suspend_lifecycle_rail(self._s)
            renderer = _active_live_renderer(self._s)
            if renderer is not None and renderer.live.is_started:
                self._renderer = renderer
                try:
                    renderer.stop()
                except Exception:  # noqa: BLE001 - display failures cannot block child work
                    pass
        except BaseException:
            # __exit__ will not run for failed entry; undo any completed pause.
            with suppress(BaseException):
                self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if self._renderer is not None and _active_live_renderer(self._s) is self._renderer:
                try:
                    self._renderer.start()
                except BaseException as failure:
                    with suppress(BaseException):
                        _stop_renderer(self._s, self._renderer)
                    if not isinstance(failure, Exception):
                        raise
        finally:
            self._renderer = None
            token, self._token = self._token, (None, False)
            # Repainting cannot replace the child operation's result.
            with suppress(Exception):
                _resume_lifecycle_rail(token)
        return False


def suspend_live_output(*, stream=None) -> _SuspendedLiveOutput:
    """Protect the active rail around inherited subprocess/direct output.

    Normal renderers already suspend automatically. Use this only when a
    child process or third-party library writes directly to the same stream.
    """
    return _SuspendedLiveOutput(stream)
