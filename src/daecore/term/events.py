"""What a piece of work reports about itself, and who hears it."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

_OBSERVER: ContextVar = ContextVar('daecore_progress_observer', default=None)


@dataclass(frozen=True)
class ProgressEvent:
    """A loader has no counts. A running tally has only a completed count.

    ``tally`` names what is counted, such as ``checks``; with a total it stands in place of the share and the time
    left. ``filled`` is how far the bar is when work that has not ended counts too. ``left`` is the seconds of work
    that remain, once an estimate is steady. ``remote`` says that the count comes from another computer all the time,
    so a silence is worth telling. ``step`` is this work's place in a command that numbers its steps, such as
    ``step 3 of 6``."""

    label: str
    done: int | None = None
    total: int | None = None
    note: str = ''
    unit: str | None = None
    tally: str | None = None
    place: str = ''
    heading: tuple[str, str | None] | None = None
    left: float | None = None
    remote: bool = False
    step: str = ''
    filled: float | None = None

    @property
    def reach(self) -> float:
        """How far its bar is, in units of its total."""
        return (self.done or 0) if self.filled is None else self.filled

    @property
    def tenth(self) -> int | None:
        """How many tenths of its total are done, or ``None`` without a total."""
        return int(self.reach * 10 // self.total) if self.total else None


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
    """Report this context's progress without passing observer errors to the work."""
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def _notify(observer, event: ProgressEvent) -> None:
    if observer is not None:
        with suppress(Exception):
            observer(event)
