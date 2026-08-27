"""Held-handle file lock — the shared single-writer primitive.

An OS-exclusive lock held for the life of a file handle: released when the
handle closes or the owning process dies, never by an elapsed timer. Liveness
is decided from the JSON body's recorded pid, not the file mtime, so a crashed
holder reads as stale regardless of age (no TTL). A non-blocking acquire
returns ``None`` on contention — the caller defers, it never queues.

Mirrors the semantics of ``daecore.daemon.update``'s update lock (the
shipped side-by-side-update primitive) so every other single-writer caller —
reclassify, native-import consent, watcher state, registry and authority
transactions, doctor sessions — reuses the platform dance rather than
re-deriving it.
"""
from __future__ import annotations

import errno
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _platform_lock_ops() -> tuple[Callable[[int], None], Callable[[int], None]]:
    """Return ``(lock, unlock)`` non-blocking exclusive-lock fns for this OS."""
    if os.name == 'nt':
        import msvcrt

        # Lock a sentinel byte far past the JSON body (written at offset 0), not
        # byte 0 itself: Windows byte-range locks are MANDATORY, so locking the
        # data region makes a reader's `read_text` of a held lock fail. A high
        # sentinel keeps the state readable while the lock is held — which
        # `lock_is_fresh` (and the update-lock interplay) depend on.
        lock_pos = 1 << 30

        def _lock(fd: int) -> None:
            os.lseek(fd, lock_pos, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

        def _unlock(fd: int) -> None:
            os.lseek(fd, lock_pos, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        def _lock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def _unlock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)

    return _lock, _unlock


def _write_state(handle: Any, payload: dict[str, Any]) -> None:
    handle.seek(0)
    handle.write(json.dumps(payload).encode('utf-8'))
    handle.truncate()
    handle.flush()
    os.fsync(handle.fileno())


@dataclass
class HeldFileLock:
    """An acquired held-handle lock; ``release`` closes the handle (frees the OS lock)."""

    path: Path
    _handle: Any
    _unlock: Callable[[int], None]
    _released: bool = False

    @property
    def is_held(self) -> bool:
        return not self._released

    def touch(self) -> None:
        """Refresh the lock mtime as a non-authoritative progress hint."""
        if self._released:
            return
        try:
            os.utime(self.path, None)
        except OSError:
            pass

    def release(self) -> None:
        if self._released:
            return
        try:
            try:
                _write_state(self._handle, {'pid': None, 'state': 'idle'})
            except OSError:
                pass
            try:
                stale = time.time() - 3600
                os.utime(self.path, (stale, stale))
            except OSError:
                pass
        finally:
            try:
                self._unlock(self._handle.fileno())
            except OSError:
                pass
            finally:
                self._handle.close()
                self._released = True

    def __enter__(self) -> HeldFileLock:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def acquire_held_lock(lock_path: Path) -> HeldFileLock | None:
    """Non-blocking acquire. Returns the lock, or ``None`` if another holder has it.

    The file is never unlinked: OS-held ownership is the exclusion, and the
    written ``{"pid", "state": "active"}`` body is what a reader keys on via
    :func:`lock_is_fresh`.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _lock, _unlock = _platform_lock_ops()
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
    raw_fd = os.open(lock_path, flags, 0o600)
    try:
        handle = os.fdopen(raw_fd, 'r+b')
    except OSError:
        os.close(raw_fd)
        raise
    try:
        handle.seek(0)
        try:
            _lock(handle.fileno())
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                handle.close()
                return None
            raise
        try:
            _write_state(handle, {'pid': os.getpid(), 'state': 'active'})
        except OSError:
            try:
                _unlock(handle.fileno())
            finally:
                handle.close()
            raise
    except Exception:
        if not handle.closed:
            handle.close()
        raise
    return HeldFileLock(path=lock_path, _handle=handle, _unlock=_unlock)


def read_lock_state(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def pid_is_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes

        synchronize = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, pid)
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def lock_is_fresh(path: Path) -> bool:
    """Fresh iff the state is ``active`` AND its recorded pid is alive.

    A crashed holder reads as stale regardless of file age (no TTL), so a
    caller never waits on a dead process's lock.
    """
    state = read_lock_state(path)
    if not state or state.get('state') != 'active':
        return False
    return pid_is_alive(state.get('pid'))
