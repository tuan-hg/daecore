"""Installation-wide exclusion between canonical writes and store replacement.

``MemoryStore._locked()`` serializes canonical mutations against each other,
but its lock file lives inside the store directory that a restore or import
replaces wholesale — a replacement cannot hold the very lock it is about to
delete. This lease sits at the home root instead, outside every artifact the
destructive operations touch, and is the only authority both sides share:

  * every canonical mutation holds it for the duration of its write;
  * restore and continuity-transfer publication hold it across their entire
    snapshot -> replace -> verify -> rollback sequence.

Without it, an operation that snapshots for rollback and then replaces the
store has an open window: a separate process can commit and acknowledge a
record in between, and that record survives in neither the restored data nor
the rollback snapshot. The daemon is already excluded from that window by the
maintenance lease (it refuses while ``daemon.lock`` is held), so the writer
this closes over is a standalone CLI process.

Exclusive rather than shared by design. Mutations already serialize on the
store lock, so an exclusive lease costs them no concurrency they had, and it
avoids a shared-mode implementation that the Windows locking primitive
(``msvcrt.locking``) cannot express.

Lock ordering is fixed: this lease is always acquired BEFORE the store lock,
never after. A caller already holding it re-enters by depth count rather than
reopening the file — a second handle on the same path deadlocks against its
own process.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from daecore._exclusive_lock import LockHeldError

ACCESS_LOCK_FILENAME = '.store-access.lock'
DEFAULT_ACCESS_TIMEOUT_SECONDS = 5.0
_RETRY_INTERVAL_SECONDS = 0.05

# Windows byte-range locks block other handles' reads of the locked bytes, so
# the lock byte sits past EOF where no reader looks. Mirrors _exclusive_lock.py.
_WIN32_LOCK_BYTE = 0xFFFFFFFE

_registry_guard = threading.Lock()
_path_locks: dict[str, threading.RLock] = {}
_held: dict[str, list] = {}


class StoreAccessBusyError(LockHeldError):
    """Another process owns the canonical store for a replacing operation."""


def store_access_lock_path(home: str | Path) -> Path:
    return Path(home) / ACCESS_LOCK_FILENAME


def _try_lock(handle: IO) -> bool:
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(_WIN32_LOCK_BYTE)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: IO) -> None:
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(_WIN32_LOCK_BYTE)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def store_access(
    home: str | Path,
    *,
    operation: str,
    timeout_seconds: float = DEFAULT_ACCESS_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Hold the installation-wide canonical-store lease.

    Re-entrant within a process: nested acquisitions of the same path share
    one handle and release when the outermost context exits.

    Raises :class:`StoreAccessBusyError` when another process holds the lease
    past ``timeout_seconds``. A mutation that cannot acquire must fail rather
    than proceed — the whole point is that its write would otherwise land in a
    window where nothing preserves it.
    """
    path = store_access_lock_path(home).resolve(strict=False)
    key = str(path)
    with _registry_guard:
        guard = _path_locks.get(key)
        if guard is None:
            guard = threading.RLock()
            _path_locks[key] = guard

    # Threads of one process serialize here rather than on the file lock: a
    # second handle on the same path conflicts with this process's own lock, so
    # two threads holding their own handles would deadlock each other out to
    # the timeout. The RLock also supplies reentrancy, and it is per-thread —
    # a process-wide depth count would let a second thread mistake another
    # thread's hold for its own and proceed unserialized.
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    if not guard.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise StoreAccessBusyError(
            f'{operation} timed out after {timeout_seconds:.3f}s '
            f'waiting for the canonical store lease {path}; '
            'another thread is replacing or writing the store'
        )
    opened: IO | None = None
    try:
        with _registry_guard:
            entry = _held.get(key)
        if entry is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open('a+b')
            try:
                if handle.tell() == 0:
                    handle.write(b'\0')
                    handle.flush()
                while not _try_lock(handle):
                    if time.monotonic() >= deadline:
                        raise StoreAccessBusyError(
                            f'{operation} timed out after {timeout_seconds:.3f}s '
                            f'waiting for the canonical store lease {path}; '
                            'another process is replacing or writing the store'
                        )
                    time.sleep(_RETRY_INTERVAL_SECONDS)
            except BaseException:
                handle.close()
                raise
            opened = handle
            with _registry_guard:
                _held[key] = [handle, 1]
        else:
            with _registry_guard:
                entry[1] += 1
        try:
            yield
        finally:
            # Release against the handle this frame opened, never against
            # whatever the registry currently maps. A stranded handle keeps the
            # OS lock AND, on Windows, blocks deletion of the directory holding
            # it — surfacing later as an unrelated cleanup failure.
            drop_handle: IO | None = None
            with _registry_guard:
                entry = _held.get(key)
                if entry is not None:
                    entry[1] -= 1
                    if entry[1] <= 0:
                        drop_handle = entry[0]
                        _held.pop(key, None)
            if drop_handle is not None:
                try:
                    _unlock(drop_handle)
                finally:
                    drop_handle.close()
                    opened = None
    finally:
        if opened is not None and opened.closed is False and key not in _held:
            opened.close()
        guard.release()


__all__ = [
    'ACCESS_LOCK_FILENAME',
    'DEFAULT_ACCESS_TIMEOUT_SECONDS',
    'StoreAccessBusyError',
    'store_access',
    'store_access_lock_path',
]
