"""What every flow shares: its stream, that stream's row and the routine output it takes in."""
from __future__ import annotations

from daecore.term.capabilities import _resolve
from daecore.term.events import ProgressEvent
from daecore.term.live_region import _ACTIVE_LIFECYCLE_FLOWS
from daecore.term.live_row import RowUse, Shown, unmeasured
from daecore.term.running import Running


class Flow:
    """Work on one stream. While it is open, routine rows on the stream show in its live row instead."""

    def __init__(self, stream) -> None:
        self._s = _resolve(stream)
        self._finished = False
        self._use: RowUse | None = None
        self._outer = None
        # What the flow itself shows, beneath anything nested in it.
        self._running: Running | None = None
        # What another process does for this flow, above everything else on its row.
        self._elsewhere: Running | None = None

    @property
    def finished(self) -> bool:
        """Whether the flow has closed."""
        return self._finished

    @property
    def nested(self) -> tuple[Running, ...]:
        """The work in progress inside this flow's own stage, outermost first, for a screen that draws it itself."""
        if self._use is None:
            return ()
        return tuple(running for running in self._use.row.work if running is not self._running and not running.passing)

    def _open(self, began: float) -> None:
        self._use = RowUse(self._s, began=began)
        self._outer = _ACTIVE_LIFECYCLE_FLOWS.get(id(self._s))
        _ACTIVE_LIFECYCLE_FLOWS[id(self._s)] = self

    def _close(self) -> None:
        if _ACTIVE_LIFECYCLE_FLOWS.get(id(self._s)) is self:
            del _ACTIVE_LIFECYCLE_FLOWS[id(self._s)]
            if self._outer is not None and not self._outer.finished:
                _ACTIVE_LIFECYCLE_FLOWS[id(self._s)] = self._outer
        if self._use is not None:
            self._use.close()

    def show_elsewhere(self, event: ProgressEvent | None) -> None:
        """Show the step or count that another process reports, until it reports none."""
        if self._use is None:
            return
        before, row = self._elsewhere, self._use.row
        if before is not None and event is not None and (before.event.label, before.is_measured) == (
                event.label, event.done is not None):
            row.update(before, event)
            return
        self._elsewhere = None if event is None else Running(event)
        if self._elsewhere is not None:
            row.swap(before, self._elsewhere)
        elif before is not None:
            row.remove(before)

    def showing(self, label: str, detail: str | None = None) -> Shown:
        """Show one piece of work above this flow's own stage while the body runs. It leaves no row."""
        return Shown(self._use.row, unmeasured(label, detail))
