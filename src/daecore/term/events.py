"""What a piece of work reports about itself, and who hears it."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

_OBSERVER: ContextVar = ContextVar('daecore_progress_observer', default=None)


@dataclass(frozen=True)
class ProgressEvent:
    """A loader has no counts. A running tally has only a completed count.

    ``left`` is the seconds of work that remain, once an estimate is steady. ``counts`` is false for a
    bar whose units mean nothing to a reader, which then shows only its percentage. ``remote`` says that the
    count comes from another computer all the time, so a silence is worth telling. ``step`` is this work's place in
    a command that numbers its steps, such as ``step 3 of 6``."""

    label: str
    done: int | None = None
    total: int | None = None
    note: str = ''
    unit: str | None = None
    tally: str | None = None
    place: str = ''
    heading: tuple[str, str | None] | None = None
    left: float | None = None
    counts: bool = True
    remote: bool = False
    step: str = ''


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
