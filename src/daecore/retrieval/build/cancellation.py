"""Cooperative Ctrl-C handling for durable candidate-build windows."""
from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager


@contextmanager
def defer_first_sigint() -> Iterator[Callable[[], bool]]:
    """Turn the first Ctrl-C into a cancellation request inside one window.

    The embedding loop observes the request immediately after its current
    transaction commits.  A second Ctrl-C always raises immediately.  Signal
    handlers can only be installed by Python's main thread; other callers keep
    ordinary interrupt behavior and receive a predicate that remains false.

    A request the window never observed (the signal landed after the loop's
    last cancellation check) re-raises as ``KeyboardInterrupt`` at window
    exit: every batch inside the window committed, so the unwind is safe, and
    silently discarding the operator's Ctrl-C would run the build's next
    stage anyway.
    """
    requested = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield requested.is_set
        return

    previous = signal.getsignal(signal.SIGINT)

    def _handle(_signum, _frame) -> None:
        if requested.is_set():
            raise KeyboardInterrupt
        requested.set()

    try:
        signal.signal(signal.SIGINT, _handle)
    except (OSError, RuntimeError, ValueError):
        # An embedded host may forbid signal replacement.  Regular
        # KeyboardInterrupt still unwinds safely through transactional writes.
        yield requested.is_set
        return
    try:
        yield requested.is_set
    finally:
        signal.signal(signal.SIGINT, previous)
    if requested.is_set():
        # Reached only on a clean (non-raising) window exit: the caller's
        # cancellation checks all ran before this late request landed.
        raise KeyboardInterrupt


__all__ = ["defer_first_sigint"]
