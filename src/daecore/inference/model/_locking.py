"""Shared bounded held-handle locking for managed-model maintenance."""
from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from daecore._exclusive_lock import LockHeldError, acquire_exclusive


@contextlib.contextmanager
def retry_exclusive(
    lock_path: Path,
    thread_lock: threading.Lock,
    *,
    timeout: float,
    poll: float,
    contention_message: str,
    timeout_message: str,
) -> Iterator[IO]:
    """Acquire one thread/process lock pair with a bounded contention wait.

    Only acquisition-time ``LockHeldError`` is retried. The caller's body is
    deliberately outside that catch: if the protected operation itself raises
    ``LockHeldError``, the original exception propagates instead of being
    swallowed by a contextmanager that then attempts to yield twice.
    """

    deadline = time.monotonic() + timeout
    remaining = max(0.0, deadline - time.monotonic())
    if not thread_lock.acquire(timeout=remaining):
        raise TimeoutError(timeout_message)
    stack = contextlib.ExitStack()
    try:
        while True:
            try:
                handle = stack.enter_context(
                    acquire_exclusive(
                        lock_path,
                        contention_message=contention_message,
                    )
                )
                break
            except LockHeldError:
                stack.close()
                stack = contextlib.ExitStack()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(timeout_message) from None
                time.sleep(min(poll, remaining))
        try:
            yield handle
        finally:
            stack.close()
    finally:
        thread_lock.release()


__all__ = ["retry_exclusive"]
