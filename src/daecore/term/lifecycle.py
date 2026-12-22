"""Lifecycle flows: the staged register for foreground verbs.

A flow opens with a bold title. One live region per stream carries the work,
the shared loader beside what it is doing; selected completed stages,
anomalies and granted approvals persist as indented rows above the closing
verdict, which sits flush left after a blank line. Region ownership and the
flow registry live in :mod:`daecore.term.live_region`; this module renders
through them.
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar

from daecore import live_output
from daecore.exception_text import reason
from daecore.term.capabilities import (
    _resolve,
    live_width,
    style,
    use_color,
    use_unicode,
)
from daecore.term.formatting import fmt_secs
from daecore.term.live_region import (
    _ACTIVE_LIFECYCLE_FLOWS,
    _acquire_live,
    _active_lifecycle_flow,
    _active_live_renderer,
    _release_live,
    _resume_lifecycle_flow,
    _start_renderer,
    _stop_renderer,
    _suspend_lifecycle_flow,
)
from daecore.term.loader import LABEL_COLUMN, Hold, appear_at, frame, lead, plain_line, working
from daecore.term.output import emit_text, flush_terminal
from daecore.term.rendering import COMMAND_STARTED, step, verdict_line
from daecore.term.safety import safe_text
from daecore.term.styled_text import as_sentence, marked, with_elapsed, with_reason
from daecore.term.wrapping import visible_len, wrap_copy, wrap_row

# Persisted stage rows use the shared step marks: a granted approval or a
# resolved choice is neutral information, never a second glyph vocabulary.
_ROW_STATUS = {'failed': 'fail', 'partial': 'warn', 'interrupted': 'skip', 'skip': 'skip'}

# The closing verdict's mark, in the same shared vocabulary. Any other state
# closes with words alone.
_VERDICT_OUTCOMES = {
    'ready': 'complete',
    'memory-ready': 'complete',
    'complete': 'complete',
    'partial': 'partial',
    'interrupted': 'interrupted',
    'failed': 'failed',
    'skip': 'skip',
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


def reset_interrupt_receipt() -> None:
    _INTERRUPT_RECEIPT.set(False)


def consume_interrupt_receipt() -> bool:
    rendered = _INTERRUPT_RECEIPT.get()
    _INTERRUPT_RECEIPT.set(False)
    return rendered

# The install screen this process continues, as its start on this process's clock.
_CONTINUED_FROM: list[float] = []


def continue_screen(handoff: str | None) -> float | None:
    """Continue the screen a release's install code opened, and return when it started.

    ``handoff`` is that code's ``{"started": <time.time()>}``. The first titled flow on
    stdout then prints no title of its own and times from that start, so an install and
    the command it hands over to read as one screen. Anything unreadable opens a new screen.
    """
    _CONTINUED_FROM.clear()
    try:
        elapsed = time.time() - float(json.loads(handoff)['started'])
    except (TypeError, ValueError, KeyError):
        return None
    if not 0 <= elapsed < 24 * 3600:
        return None
    started = time.monotonic() - elapsed
    _CONTINUED_FROM.append(started)
    return started


def _start_state_line(stream, *, appear_at: float, label: str = ''):
    """One owned loader row: nothing until ``appear_at``, then the shared
    loader, the work in progress with its time, and complete wrapped detail."""
    from rich.progress import ProgressColumn
    from rich.text import Text

    from ._console import progress_for

    hang = ' ' * LABEL_COLUMN

    class _Row(ProgressColumn):
        def render(self, task):
            now = time.monotonic()
            if now < appear_at:
                return Text('')
            t0 = task.fields.get('t0')
            elapsed = fmt_secs(max(0.0, now - t0)) if t0 is not None else ''
            body = with_elapsed(working(str(task.description)), elapsed, stream)
            body = with_reason(body, task.fields.get('detail'), stream)
            mark = style(frame(now - appear_at, stream), 'bold', stream=stream)
            row = wrap_row(body, rp.console.width, prefix=lead(stream) + mark + ' ', hang=hang)
            return Text.from_ansi(row, no_wrap=True)

    # Twenty repaints a second show each loader frame for the same time.
    rp = progress_for(stream, _Row(), refresh_per_second=20)
    return _start_renderer(stream, rp, label, total=None, t0=time.monotonic(), detail=None)


class _PlainLines:
    """A flow's work in progress on an interactive terminal without animation.

    Each step that runs past its own first second gets one line, the text its
    live row shows at that moment; a step that ends sooner gets none, and a
    step is not written twice in a row. Only the flow's own thread calls
    ``follow``.
    """

    def __init__(self, stream) -> None:
        self._s = stream
        self._hold: Hold | None = None
        self._held: str | None = None
        self._detail: str | None = None
        self._written: str | None = None

    def follow(self, state: tuple[str, str | None] | None) -> None:
        """Show ``state``, the flow's step now as ``(label, detail)``, or nothing for ``None``."""
        label = state[0] if state is not None else None
        if self._hold is not None:
            if label == self._held:
                # The same step, its time still running; its line shows the newest detail.
                self._detail = state[1]
                return
            if self._hold.cancel():
                self._written = self._held
            self._hold = None
        if label is None or label == self._written:
            return
        self._held, self._detail = label, state[1]
        self._hold = Hold(self._s, self._line, at=appear_at(time.monotonic()))
        self._hold.start()

    def _line(self) -> str:
        # Runs on the hold's timer, which the next step cancels before ``_held`` changes.
        return plain_line(self._held, self._detail, self._s)


class LifecycleFlow:
    """The staged register for staged or mutating foreground verbs.

    A color UTF-8 TTY gets one live region that follows routine stages in
    place. Selected completed stages and granted approvals persist above the
    closing verdict. Captured and legacy tiers keep the same compact semantic
    record without cursor movement: title, persistent receipts, final state;
    an interactive terminal without animation also gets a line for each step
    that runs past a second.
    """

    def __init__(self, title: str | None, *, stream=None, started: float | None = None,
                 verdicts: dict[str, str] | None = None) -> None:
        self.title = safe_text(title) if title else None
        self._s = _resolve(stream)
        self._started = started
        self._verdicts = dict(verdicts or {})
        try:
            self._tty = bool(self._s.isatty())
        except Exception:  # noqa: BLE001 - unknown streams use captured form
            self._tty = False
        self._live = self._tty and use_color(self._s) and use_unicode(self._s)
        # An interactive terminal that cannot animate. A colour terminal whose
        # screen another region owns, such as setup's page, prints no lines.
        self._plain_tty = self._tty and not self._live
        self._finished = False
        self._active: tuple[str, str, str | None] | None = None
        self._settled: str | None = None
        self._stage_started = 0.0
        self._suspended = False
        self._owns_live = False
        self._rich = None
        self._activities: list[tuple[str, str | None]] = []
        self._transient: tuple[str, str | None] | None = None
        self._plain = _PlainLines(self._s)
        self._t0 = 0.0

    def __enter__(self) -> LifecycleFlow:
        # The first titled flow on stdout continues an install screen's title instead of its own.
        continued = self.title is not None and self._s is sys.stdout and bool(_CONTINUED_FROM)
        if continued:
            self._t0 = _CONTINUED_FROM.pop()
        else:
            self._t0 = time.monotonic() if self._started is None else self._started
        try:
            if self._live and _acquire_live(self._s):
                self._owns_live = True
            else:
                self._live = False
            # Captured output keeps the same title as the finished screen.
            if self.title is not None and not continued:
                self._s.write(style(self.title, 'bold', stream=self._s) + '\n')
            _ACTIVE_LIFECYCLE_FLOWS[id(self._s)] = self
            flush_terminal(self._s)
        except BaseException:
            self._release()
            raise
        return self

    @property
    def finished(self) -> bool:
        """Whether a terminal lifecycle verdict has already been rendered."""
        return self._finished

    @property
    def stream(self):
        """Where this flow writes its rows and verdict."""
        return self._s

    def _appear_at(self) -> float:
        """The live row shows once the command has run a second; after that a
        restarted row returns at once."""
        return appear_at(self._t0)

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

    def _work_state(self) -> tuple[str, str | None] | None:
        """The work in progress, without routine events: a plain terminal's
        line for a finished event would read as work still running."""
        if self._activities:
            return self._activities[-1]
        if self._active is None:
            return None
        _kind, label, detail = self._active
        return label, detail

    def _set_live_state(self, *, reset_clock: bool = False) -> None:
        if self._finished:
            return
        if not self._live:
            if self._plain_tty:
                self._plain.follow(None if self._suspended else self._work_state())
            return
        if self._suspended:
            return
        if self._display_state() is None:
            # A flow with no stage shows nothing once its last activity ends.
            self._stop_live_row()
            return
        description, detail = self._display_state()
        if self._rich is None:
            try:
                self._rich = _start_state_line(self._s, appear_at=self._appear_at())
            except Exception:  # noqa: BLE001 - display failure must not break command work
                self._rich = None
                self._fall_back_to_lines()
                return
        rp, task_id = self._rich
        fields = {'description': description, 'detail': detail}
        if reset_clock:
            fields['t0'] = time.monotonic()
        try:
            rp.update(task_id, **fields)
            rp.refresh()
        except Exception:  # noqa: BLE001 - preserve work if the animation breaks
            self._stop_live_row()
            self._fall_back_to_lines()

    def _fall_back_to_lines(self) -> None:
        """A renderer that failed leaves the work in progress visible as lines."""
        self._live = False
        self._plain_tty = True
        self._plain.follow(self._work_state())

    def _stop_live_row(self) -> None:
        if self._rich is not None:
            rp, _ = self._rich
            self._rich = None
            _stop_renderer(self._s, rp)

    def _persist_active(self) -> None:
        """Record the active stage as one row inside the flow, through the
        same row renderer every other problem and receipt uses."""
        if self._active is None:
            return
        self._stop_live_row()
        kind, label, detail = self._active
        self._active = None
        self._activities.clear()
        self._transient = None
        self._plain.follow(None)
        step(_ROW_STATUS.get(kind, 'info'), label, detail=detail, persistent=True, stream=self._s)

    def _discard_active(self) -> None:
        self._stop_live_row()
        self._active = None
        self._activities.clear()
        self._transient = None
        self._settled = None
        self._plain.follow(None)

    def complete_stage(self, *, timed: bool = True) -> None:
        """Record a selected stage after its caller confirms completion.

        ``timed=False`` leaves the time to the closing verdict, for a stage
        that spans the whole run.
        """
        label = self._settled
        if not label:
            return
        elapsed = fmt_secs(max(0.0, time.monotonic() - self._stage_started)) if timed else None
        self._discard_active()
        step('ok', label, elapsed=elapsed, persistent=True, stream=self._s)

    def _suspend_for_output(self) -> None:
        if self._suspended or (self._active is None and not self._activities):
            return
        self._stop_live_row()
        self._suspended = True
        # A pending line would land inside the output or prompt that suspended
        # the flow; the step gets a fresh second once the flow resumes.
        self._plain.follow(None)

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

    def _update_progress(self, event) -> bool:
        """Let a full-screen owner render measured work, a ``ProgressEvent``, in its existing region."""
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

    def _relabel_activity(self, label: str, detail: str | None = None) -> None:
        """Move the current activity on to its next step, in place; the same
        step again changes nothing, so its time keeps running."""
        moved = (safe_text(label), safe_text(detail) if detail is not None else None)
        if not self._activities or self._activities[-1] == moved:
            return
        self._activities[-1] = moved
        self._set_live_state(reset_clock=True)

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
        self._plain.follow(None)
        if _ACTIVE_LIFECYCLE_FLOWS.get(id(self._s)) is self:
            _ACTIVE_LIFECYCLE_FLOWS.pop(id(self._s))
        if self._owns_live:
            self._owns_live = False
            _release_live(self._s)

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None) -> None:
        """Close the flow exactly once with a terminal lifecycle state.

        A flow with a title closes with a blank line, the verdict and ``detail``
        beneath it as a sentence. A flow without one (restart, enable, disable)
        closes with a single result line, the verdict with ``detail`` beside
        it, while the row holds it; a terminal too narrow moves the detail
        beneath, as for a titled flow. Without ``title`` the verdict is the
        flow's own word for ``status``, when it was given one.
        """
        if self._finished:
            return
        self._finished = True
        try:
            status = safe_text(status)
            detail = safe_text(detail) if detail is not None else None
            title = title if title is not None else self._verdicts.get(status)
            title = safe_text(title) if title is not None else None
            if status in {'complete', 'ready', 'memory-ready'}:
                self.complete_stage()
            elapsed = fmt_secs(max(0.0, time.monotonic() - self._t0))
            # The last active row is transient. In particular, an approval that
            # never advanced must not become a false granted-approval receipt.
            self._discard_active()
            lines = _verdict_lines(status, elapsed=elapsed, detail=detail, title=title,
                                   beside=self.title is None, stream=self._s, tty=self._tty)
            if self.title is not None:
                lines.insert(0, '')
            self._s.write('\n'.join(lines) + '\n')
            flush_terminal(self._s)
        finally:
            self._release()

    def hand_over(self) -> None:
        """End this process's part of the flow without a verdict.

        Another process continues the same screen through ``continue_screen`` and closes it, so
        rows already persisted stay, the live row goes, and nothing else is written here.
        """
        if self._finished:
            return
        self._finished = True
        try:
            self._discard_active()
            flush_terminal(self._s)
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
                    self.finish('failed', detail=reason(exc) if exc is not None else None)
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
        return False


def _verdict_lines(status: str, *, elapsed: str, detail: str | None, title: str | None, beside: bool,
                   stream, tty: bool) -> list[str]:
    """A closing verdict: its mark, words and time, with ``detail`` beneath it
    as a sentence, or ``beside`` it while the line fits the terminal."""
    verdict_text = title or _LIFECYCLE_VERDICTS.get(status, status.replace('-', ' ').capitalize())
    body = with_elapsed(verdict_line(_VERDICT_OUTCOMES.get(status), verdict_text, stream), elapsed, stream)
    width = live_width(stream)
    if beside and detail:
        inline = with_reason(body, detail, stream)
        # Captured output keeps the result one complete line, as on a wide terminal.
        if not tty or visible_len(inline) <= width:
            body, detail = inline, None
    # Titles may be outcome-specific; wrap under the verdict, never drop words.
    lines = [wrap_row(body, width, hang='  ') if tty else body]
    if detail:
        room = max(8, width - 2) if tty else 0
        lines.extend('  ' + marked(chunk, ('dim',), stream) for chunk in wrap_copy(as_sentence(detail), room))
    return lines


def cancelled(note: str = '', *, stream=None) -> None:
    """Close a command stopped outside a titled flow, by Ctrl-C or a declined plan.

    One result line after a blank one, as restart's reads: ``‒ Cancelled``,
    the command's time, and ``note``, what survived, beside it while it fits.
    Output defaults to stderr, because stdout may be piped data.
    """
    s = stream if stream is not None else sys.stderr
    started = COMMAND_STARTED.get()
    elapsed = fmt_secs(max(0.0, time.monotonic() - started)) if started is not None else ''
    try:
        tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 - unknown streams use captured form
        tty = False
    note = safe_text(note).strip()
    lines = _verdict_lines('interrupted', elapsed=elapsed, detail=note or None, title=None, beside=True,
                           stream=s, tty=tty)
    emit_text(s, '\n' + '\n'.join(lines) + '\n')


def lifecycle(title: str, *, stream=None, started: float | None = None,
              verdicts: dict[str, str] | None = None) -> LifecycleFlow:
    """Create the connected staged-flow register for one foreground verb.

    ``started`` is an earlier ``time.monotonic()`` reading, for a receipt
    rendered after the work it times. ``verdicts`` maps a closing status, such
    as ``complete`` or ``failed``, to the command's own verdict words.
    """
    return LifecycleFlow(title, stream=stream, started=started, verdicts=verdicts)


class ChildFlow:
    """Render composed child stages without opening or closing a parent flow.

    A parent lifecycle remains the sole owner of dependency-order kinds and
    the terminal verdict. Child stages become ordinary subordinate detail
    rows, so a refresh that restarts the daemon cannot jump the parent graph
    backward from apply to resolved/preflight or emit a second close glyph.
    """

    def __init__(self, *, stream=None) -> None:
        self._s = _resolve(stream)
        self._parent = _active_lifecycle_flow(self._s)
        self._started = time.monotonic()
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
        self._plain = _PlainLines(self._s)
        self.finished = False
        # A same-process child delegates to the already-active parent flow.
        # A connected subprocess has no such parent, so register this compact
        # flow to fold ordinary term.step/task/progress output into its loader.
        if self._parent is None:
            _ACTIVE_LIFECYCLE_FLOWS[id(self._s)] = self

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
        current = (safe_text(label), safe_text(detail) if detail is not None else None)
        if current == self._current:
            return  # The row already says this; its time keeps running.
        self._current = current
        if self._parent is not None:
            self._parent._show_transient(*current)
            return
        self._set_live_state(reset_clock=True)

    def complete_stage(self, *, timed: bool = True) -> None:
        """The parent owns completed major stages, not composed child work."""

    def _appear_at(self) -> float:
        return self._parent._appear_at() if self._parent is not None else appear_at(self._started)

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        self.finished = True
        self._plain.follow(None)
        if self._parent is None:
            try:
                self._stop_live_row()
            finally:
                if _ACTIVE_LIFECYCLE_FLOWS.get(id(self._s)) is self:
                    _ACTIVE_LIFECYCLE_FLOWS.pop(id(self._s))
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

    def _update_progress(self, event) -> bool:
        return self._parent is not None and self._parent._update_progress(event)

    def _set_live_state(self, *, reset_clock: bool = False) -> None:
        if self._finished:
            return
        state = self._display_state()
        if not self._live:
            # A child under a parent shows through it; on its own, a terminal
            # without animation, or whose renderer failed, gets a line per step.
            if self._tty and self._parent is None:
                self._plain.follow(None if self._suspended else state)
            return
        if self._suspended:
            return
        if state is None:
            # Nothing runs once the last activity ends; no finished row stays.
            self._stop_live_row()
            return
        label, detail = state
        if self._rich is None:
            if not self._owns_live:
                if not _acquire_live(self._s):
                    self._live = False
                    self._set_live_state()
                    return
                self._owns_live = True
            try:
                self._rich = _start_state_line(self._s, appear_at=self._appear_at())
            except BaseException as exc:
                _release_live(self._s)
                self._owns_live = False
                if not isinstance(exc, Exception):
                    raise
                self._live = False
                self._set_live_state()
                return
        rp, task_id = self._rich
        fields = {'description': label, 'detail': detail}
        if reset_clock:
            fields['t0'] = time.monotonic()
        try:
            rp.update(task_id, **fields)
            rp.refresh()
        except Exception:  # noqa: BLE001 - rendering cannot break child work
            self._stop_live_row()
            self._live = False
            self._set_live_state()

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
        self._plain.follow(None)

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

    def _relabel_activity(self, label: str, detail: str | None = None) -> None:
        """Move the current activity on to its next step, in place; the same
        step again changes nothing, so its time keeps running."""
        moved = (safe_text(label), safe_text(detail) if detail is not None else None)
        if not self._activities or self._activities[-1] == moved:
            return
        self._activities[-1] = moved
        self._set_live_state(reset_clock=True)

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


class _Wait:
    """The row of one wait: an activity in the flow that shows on its stream."""

    def __init__(self, flow) -> None:
        self._flow = flow

    def stage(self, kind: str, label: str, *, detail: str | None = None) -> None:
        """Move the wait on to its next step in the same row. ``kind`` is
        accepted, as a flow's stage takes it, and does not change the row."""
        self._flow._relabel_activity(label, detail)


@contextmanager
def waiting(label: str, *, stream=None):
    """Show the shared loader beside ``label`` while the body runs, for a wait
    whose result prints after it, such as a report.

    It leaves no row, a failure or Ctrl-C included: the command reports the
    outcome. The yielded wait's ``stage`` moves the row on to its next step, as
    a search that has to start Daecore first does. Inside another command's
    flow the wait is a step of that flow, removed when the wait ends.
    """
    s = _resolve(stream)
    parent = _active_lifecycle_flow(s)
    own = None
    try:
        if parent is None:
            own = ChildFlow(stream=s)
        flow = parent if own is None else own
        flow._begin_activity(label)
        try:
            yield _Wait(flow)
        finally:
            flow._end_activity()
    finally:
        if own is not None:
            own.finish('complete')


@contextmanager
def loading(label: str, *, flow):
    """Show the shared loader beside ``label`` in ``flow`` while the body runs.

    It leaves no row: the command reports the outcome, a failure included,
    so nothing is told twice. Without a flow, as under ``--json``, it shows
    nothing.
    """
    if flow is None:
        yield
        return
    flow._begin_activity(label)
    try:
        yield
    finally:
        flow._end_activity()


class _SuspendedLiveOutput:
    """Temporarily clear the active renderer around output that bypasses term."""

    def __init__(self, stream=None) -> None:
        self._s = _resolve(stream)
        self._token = (None, False)
        self._renderer = None

    def __enter__(self):
        try:
            self._token = _suspend_lifecycle_flow(self._s)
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
                _resume_lifecycle_flow(token)
        return False


def suspend_live_output(*, stream=None) -> _SuspendedLiveOutput:
    """Protect the active flow around inherited subprocess/direct output.

    Normal renderers already suspend automatically. Use this only when a
    child process or third-party library writes directly to the same stream.
    """
    return _SuspendedLiveOutput(stream)


# Model downloads draw their progress bar on stderr and ask for this through
# the leaf, so model loading code never imports the renderer.
live_output.register(lambda: suspend_live_output(stream=sys.stderr))
