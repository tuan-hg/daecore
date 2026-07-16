"""Process-local encrypted-store lock state for diagnostic-only startup."""
from __future__ import annotations

import threading
from dataclasses import dataclass


class StoreLockedError(RuntimeError):
    """Content access was attempted while the master key is unavailable."""


@dataclass(frozen=True)
class LockSnapshot:
    locked: bool
    reason: str | None = None


_lock = threading.RLock()
_snapshot = LockSnapshot(False, None)


def set_locked(reason: str) -> None:
    global _snapshot
    with _lock:
        _snapshot = LockSnapshot(True, str(reason))


def clear_locked() -> None:
    global _snapshot
    with _lock:
        _snapshot = LockSnapshot(False, None)


def snapshot() -> LockSnapshot:
    with _lock:
        return _snapshot


def assert_unlocked() -> None:
    state = snapshot()
    if state.locked:
        raise StoreLockedError(
            'store locked: master key unavailable — check the OS keychain, '
            f'then run `daecore doctor` ({state.reason or "no detail"})'
        )


__all__ = [
    'LockSnapshot',
    'StoreLockedError',
    'assert_unlocked',
    'clear_locked',
    'set_locked',
    'snapshot',
]
