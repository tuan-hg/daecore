"""What every flow shares: its stream, that stream's row and the routine output it takes in."""
from __future__ import annotations

from daecore.term.capabilities import _resolve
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

    @property
    def finished(self) -> bool:
        """Whether the flow has closed."""
        return self._finished

    @property
    def working(self) -> Running | None:
        """The work in progress on this flow's stream, for a screen that draws it itself."""
        return self._use.row.top if self._use is not None else None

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

    def showing(self, label: str, detail: str | None = None) -> Shown:
        """Show one piece of work above this flow's own stage while the body runs. It leaves no row."""
        return Shown(self._use.row, unmeasured(label, detail))
