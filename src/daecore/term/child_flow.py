"""Work inside a command's screen: a composed command's steps, and the waits that leave no row."""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext

from daecore.term.capabilities import _resolve
from daecore.term.flow import Flow
from daecore.term.live_region import _active_lifecycle_flow
from daecore.term.live_row import Shown, start_of, unmeasured


class ChildFlow(Flow):
    """Render composed child stages without opening or closing a parent flow.

    A parent lifecycle remains the sole owner of dependency-order kinds and
    the terminal verdict. Child stages become ordinary subordinate detail
    rows, so a refresh that restarts the daemon cannot jump the parent graph
    backward from apply to resolved/preflight or emit a second close glyph.
    """

    def __init__(self, *, stream=None) -> None:
        super().__init__(stream)
        self._parent = _active_lifecycle_flow(self._s)
        # A same-process child delegates to the already-active parent flow.
        # A connected subprocess has no such parent, so register this compact
        # flow to fold ordinary term.step/task/progress output into its loader.
        if self._parent is None:
            self._open(time.monotonic())
        else:
            self._use = self._parent._use

    def stage(self, kind: str, label: str, *, detail: str | None = None, settled: str | None = None) -> None:
        if self._finished:
            return
        before = self._running
        following = unmeasured(label, detail, began=start_of(before, label))
        if before is not None and following.words == before.words:
            following = before  # The row already says this; its time keeps running.
        self._running = following
        if self._parent is None:
            self._use.row.swap(before, following)
        elif following is not before:
            self._parent._show_transient(label, detail)

    def complete_stage(self, *, timed: bool = True) -> None:
        """The parent owns completed major stages, not composed child work."""

    def finish(self, status: str, *, detail: str | None = None, title: str | None = None, also: str = '') -> None:
        if self._finished:
            return
        self._finished = True
        if self._parent is None:
            self._close()

    def __enter__(self) -> ChildFlow:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finish('failed' if exc_type is not None else 'complete')
        return False

    def _show_transient(self, label: str, detail: str | None = None) -> None:
        """A composed command names its work with routine rows, so each one is its next step."""
        self.stage('event', label, detail=detail)


def child_flow(*, stream=None) -> ChildFlow:
    """Create a subordinate renderer for a composed command."""
    return ChildFlow(stream=stream)


class _Wait:
    """The row of one wait: an activity in the flow that shows on its stream."""

    def __init__(self, shown: Shown) -> None:
        self._shown = shown

    def stage(self, kind: str, label: str, *, detail: str | None = None) -> None:
        """Move the wait on to its next step in the same row. ``kind`` is
        accepted, as a flow's stage takes it, and does not change the row."""
        self._shown.become(label, detail)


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
    with nullcontext(parent) if parent is not None else ChildFlow(stream=s) as flow, flow.showing(label) as shown:
        yield _Wait(shown)


def loading(label: str, *, flow=None, stream=None):
    """Show the shared loader beside ``label`` in ``flow`` while the body runs. Work that several commands share
    names its ``stream`` instead, and shows in the flow open there.

    It leaves no row: the command reports the outcome, a failure included, so nothing is told twice. Without a
    flow, as under ``--json`` or in the background service, it shows nothing.
    """
    if flow is None and stream is not None:
        flow = _active_lifecycle_flow(stream)
    return nullcontext() if flow is None else flow.showing(label)
