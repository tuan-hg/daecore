"""The worker slots that tool calls and HTTP searches share: a fixed number run at once, and the rest wait in turn."""
from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future

from daecore.relay_support import protocol

_lock = threading.Lock()
_active = 0
_waiting: deque[Future] = deque()


def reserve() -> Future:
    """A future that completes once its caller owns a slot."""
    global _active
    reservation = Future()
    with _lock:
        if _active < protocol.MAX_INFLIGHT_REQUESTS:
            _active += 1
            reservation.set_running_or_notify_cancel()
            reservation.set_result(None)
        else:
            _waiting.append(reservation)
    return reservation


def abandon(reservation: Future) -> None:
    with _lock:
        if reservation.cancel():
            _waiting.remove(reservation)
            return
    # Admission won the race. It owns a slot even if its result has not yet
    # reached the caller; release it exactly once when that grant completes.
    reservation.add_done_callback(lambda _future: release())


def release() -> None:
    global _active
    next_waiter = None
    with _lock:
        _active = max(0, _active - 1)
        if _waiting:
            next_waiter = _waiting.popleft()
            next_waiter.set_running_or_notify_cancel()
            _active += 1
    if next_waiter is not None:
        next_waiter.set_result(None)


def active() -> int:
    with _lock:
        return _active
