"""Lifecycle flows: the staged register for foreground verbs.

A flow opens with a bold title. Its stream's one live row follows the work,
the shared loader beside what it is doing; selected completed stages,
anomalies and granted approvals persist as indented rows above the closing
verdict, which sits flush left after a blank line.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace

from daecore.exception_text import reason
from daecore.term.capabilities import style
from daecore.term.flow import Flow
from daecore.term.formatting import fmt_secs
from daecore.term.live_row import start_of, unmeasured
from daecore.term.output import emit_text
from daecore.term.rendering import step
from daecore.term.safety import safe_text
from daecore.term.verdicts import Verdict, _mark_interrupt_receipt, succeeded

# A stage of one of these kinds has already ended, so it persists as a row in the shared step vocabulary.
_ENDED = {'failed': 'fail', 'partial': 'warn', 'interrupted': 'skip', 'skip': 'skip'}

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


def continues_screen() -> bool:
    """Whether the next titled flow goes on under a title that the install code wrote."""
    return bool(_CONTINUED_FROM)


class LifecycleFlow(Flow):
    """The staged register for staged or mutating foreground verbs.

    The stream's live row follows routine stages in place. Selected completed
    stages and granted approvals persist above the closing verdict. Captured
    output keeps the same compact semantic record without cursor movement:
    title, persistent receipts, final state.
    """

    def __init__(self, title: str | None, *, stream=None, started: float | None = None,
                 verdicts: dict[str, str] | None = None) -> None:
        super().__init__(stream)
        self.title = safe_text(title) if title else None
        self._started = started
        self._verdicts = dict(verdicts or {})
        self._approving = False
        self._settled: str | None = None
        self._t0 = 0.0

    def __enter__(self) -> LifecycleFlow:
        # The first titled flow on stdout continues an install screen's title instead of its own.
        continued = self.title is not None and self._s is sys.stdout and continues_screen()
        if continued:
            self._t0 = _CONTINUED_FROM.pop()
        else:
            self._t0 = time.monotonic() if self._started is None else self._started
        try:
            self._open(self._t0)
            if self.title is not None and not continued:
                emit_text(self._s, style(self.title, 'bold', stream=self._s) + '\n')
        except BaseException:
            self._close()
            raise
        return self

    @property
    def stream(self):
        """Where this flow writes its rows and verdict."""
        return self._s

    @property
    def stage_label(self) -> str | None:
        """What the current stage is called."""
        return self._running.event.label if self._running is not None else None

    def stage(self, kind: str, label: str, *, detail: str | None = None, settled: str | None = None, numbered: str = '',
              began: float | None = None) -> None:
        """Advance a stage; an optional settled label records successful work.

        Only a successful advance or terminal success settles that label.
        Failure and cancellation never turn an unfinished stage into success.
        ``numbered`` is the stage's place in a command that numbers its steps,
        such as ``step 3 of 6``, and ``began`` its start when it began earlier.
        """
        kind = safe_text(kind)
        if kind in _ENDED:
            self.drop_stage()
            step(_ENDED[kind], label, detail=detail, persistent=True, stream=self._s)
            return
        if self._settled:
            self.complete_stage()
        elif self._approving:
            self._persist_approval()
        before = self._running
        self._running = unmeasured(label, detail, step=numbered, began=began or start_of(before, label))
        self._approving, self._settled = kind == 'approval', safe_text(settled) if settled else None
        self._use.row.swap(before, self._running)

    def describe(self, detail: str | None) -> None:
        """Say what the current stage does now. Its row and its time go on."""
        running = self._running
        if running is not None:
            running.update(replace(running.event, note=safe_text(detail or '')))
            self._use.row.swap(running, running)

    def approval_granted(self, *, detail: str) -> None:
        """Settle the active approval row with evidence of granted intent.

        Approval stages begin as prospective prompts and are persisted only
        when the command advances. Callers use this boundary after a positive
        decision so the durable receipt describes what was accepted, not what
        the prompt previously required.
        """
        if not self._approving:
            raise RuntimeError('no active approval stage to settle')
        self._running.update(replace(self._running.event, note=safe_text(detail)))
        self._persist_approval()

    def drop_stage(self) -> None:
        """Take the current stage off the row without a trace."""
        running, self._running = self._running, None
        self._approving, self._settled = False, None
        if running is not None:
            self._use.row.remove(running)

    def _persist_approval(self) -> None:
        """Record a granted approval as one neutral row."""
        label, detail = self._running.words
        self.drop_stage()
        step('info', label, detail=detail or None, persistent=True, stream=self._s)

    def complete_stage(self, *, timed: bool = True) -> None:
        """Record a selected stage after its caller confirms completion.

        ``timed=False`` leaves the time to the closing verdict, for a stage
        that spans the whole run.
        """
        if not self._settled:
            return
        label, began = self._settled, self._running.began
        self.drop_stage()
        elapsed = fmt_secs(max(0.0, time.monotonic() - began)) if timed else None
        step('ok', label, elapsed=elapsed, persistent=True, stream=self._s)

    def _show_transient(self, label: str, detail: str | None = None) -> None:
        """Show a routine success/info event until the next change."""
        self._use.row.mention(unmeasured(label, detail, passing=True), above=self._running)

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None, also: str = '') -> None:
        """Close the flow exactly once with a terminal lifecycle state.

        A flow with a title closes with a blank line, the verdict and ``detail``
        beneath it as a sentence. A flow without one (restart, enable, disable)
        closes with a single result line, the verdict with ``detail`` beside
        it, while the row holds it; a terminal too narrow moves the detail
        beneath, as for a titled flow. Without ``title`` the verdict is the
        flow's own word for ``status``, when it was given one. ``also`` follows
        it on the same line, set back.
        """
        if self._finished:
            return
        self._finished = True
        status, title = safe_text(status), title if title is not None else self._verdicts.get(status)
        try:
            if succeeded(status):
                self.complete_stage()
            elapsed = fmt_secs(max(0.0, time.monotonic() - self._t0))
            # The last active row is transient. In particular, an approval that
            # never advanced must not become a false granted-approval receipt.
            self.drop_stage()
        finally:
            self._close()
        verdict = Verdict(status, elapsed, title=safe_text(title) if title is not None else None,
                          detail=safe_text(detail) if detail is not None else None, also=safe_text(also))
        lines = verdict.lines(self._s, beside=self.title is None)
        emit_text(self._s, '\n'.join(['', *lines] if self.title is not None else lines) + '\n')

    def hand_over(self) -> None:
        """End this process's part of the flow without a verdict.

        Another process continues the same screen through ``continue_screen`` and closes it, so
        rows already persisted stay, the live row goes, and nothing else is written here.
        """
        if self._finished:
            return
        self._finished = True
        try:
            self.drop_stage()
        finally:
            self._close()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._finished:
            return False
        interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
        try:
            if interrupted or exc_type is None:
                # An interruption can carry what was left behind and how to go on.
                self.finish('interrupted', detail=str(exc or '') or None)
            else:
                self.finish('failed', detail=reason(exc) if exc is not None else None)
            if interrupted:
                _mark_interrupt_receipt()
        except Exception:  # noqa: BLE001 - closing output must preserve an existing work failure
            if exc_type is None:
                raise
        return False


def lifecycle(title: str, *, stream=None, started: float | None = None,
              verdicts: dict[str, str] | None = None) -> LifecycleFlow:
    """Create the connected staged-flow register for one foreground verb.

    ``started`` is an earlier ``time.monotonic()`` reading, for a receipt
    rendered after the work it times. ``verdicts`` maps a closing status, such
    as ``complete`` or ``failed``, to the command's own verdict words.
    """
    return LifecycleFlow(title, stream=stream, started=started, verdicts=verdicts)
