"""Route progress observations and output within the current context."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

_OBSERVER: ContextVar = ContextVar('daecore_progress_observer', default=None)


@dataclass(frozen=True)
class ProgressEvent:
    """A loader has no counts. A running tally has only a completed count."""

    label: str
    done: int | None = None
    total: int | None = None
    note: str = ''
    unit: str | None = None
    tally: str | None = None
    place: str = ''
    heading: tuple[str, str | None] | None = None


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


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is captured
        return False
