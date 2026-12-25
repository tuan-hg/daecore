"""Wait out a lock that another part of Daecore holds for a moment."""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager

from daecore._exclusive_lock import LockHeldError


def pauses(seconds: float, *, first: float = 0.01) -> Iterator[bool]:
    """Pause between tries, yielding after each pause, until ``seconds`` have passed."""
    deadline = time.monotonic() + seconds
    delay = first
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, 0.1)
        yield True


def when_free[Result](operation: Callable[[], Result], *, seconds: float) -> Result:
    """``operation()``, tried again while a lock it needs is held; after ``seconds`` the last LockHeldError is raised."""
    tries = pauses(seconds)
    while True:
        try:
            return operation()
        except LockHeldError:
            if not next(tries, False):
                raise


@contextmanager
def entered_when_free[Held](
    enter: Callable[[], AbstractContextManager[Held]], *, seconds: float,
) -> Iterator[Held]:
    """Enter ``enter()`` as :func:`when_free` calls it, and leave it at the end."""
    with ExitStack() as held:
        yield when_free(lambda: held.enter_context(enter()), seconds=seconds)


__all__ = ['entered_when_free', 'pauses', 'when_free']
