"""Held-handle file lock — the shared single-writer primitive.

An OS-exclusive lock held for the life of a file handle: released when the
handle closes or the owning process dies, never by an elapsed timer. Liveness
is decided from the JSON body's recorded pid, not the file mtime, so a crashed
holder reads as stale regardless of age (no TTL). A non-blocking acquire
returns ``None`` on contention — the caller defers, it never queues.

This is the primitive behind ``daecore.daemon.update_ownership``'s update lock (the
shipped side-by-side-update primitive), so every other single-writer caller —
native-import consent, watcher state, registry and authority
transactions, doctor sessions — reuses the platform dance rather than
re-deriving it. The state reader and the pid probe live in
``daecore.relay_support.identity``, which the relay bundles to read the same
lock without importing this module.
"""
from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.private_files import control_descriptor, control_directory
from daecore.relay_support.custody import held_file_replaced


def _platform_lock_ops() -> tuple[Callable[[int], None], Callable[[int], None]]:
    """Return ``(lock, unlock)`` non-blocking exclusive-lock fns for this OS."""
    if os.name == 'nt':
        import msvcrt

        # Lock a sentinel byte far past the JSON body (written at offset 0), not
        # byte 0 itself: Windows byte-range locks are MANDATORY, so locking the
        # data region makes a reader's `read_text` of a held lock fail. A high
        # sentinel keeps the state readable while the lock is held, which the
        # update-lock readers depend on.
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
    _custody: ExitStack
    _released: bool = False

    @property
    def is_held(self) -> bool:
        return not self._released

    def release(self) -> None:
        if self._released:
            return
        try:
            try:
                _write_state(self._handle, {'pid': None, 'state': 'idle'})
            except OSError:
                pass
        finally:
            try:
                self._unlock(self._handle.fileno())
            except OSError:
                pass
            finally:
                try:
                    self._handle.close()
                finally:
                    self._custody.close()
                    self._released = True

    def __enter__(self) -> HeldFileLock:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def acquire_held_lock(lock_path: Path, *, purpose: str | None = None) -> HeldFileLock | None:
    """Non-blocking acquire. Returns the lock, or ``None`` if another holder has it.

    OS-held ownership is the exclusion, and the written ``{"pid", "state":
    "active"}`` body is what a reader keys on via
    ``daecore.relay_support.identity.read_lock_state``. A lock taken on a file
    that a purge removed meanwhile is dropped and taken on the current file.
    """
    with control_directory(lock_path.parent, create=True):
        pass
    _lock, _unlock = _platform_lock_ops()
    for _attempt in range(2):
        custody = ExitStack()
        raw_fd = custody.enter_context(control_descriptor(lock_path, create=True, writable=True))
        try:
            handle = os.fdopen(raw_fd, 'r+b', closefd=False)
        except BaseException:
            custody.close()
            raise
        try:
            handle.seek(0)
            try:
                _lock(handle.fileno())
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    handle.close()
                    custody.close()
                    return None
                raise
            if held_file_replaced(handle.fileno(), lock_path):
                _unlock(handle.fileno())
                handle.close()
                custody.close()
                continue
            try:
                state = {'pid': os.getpid(), 'state': 'active'}
                if purpose is not None:
                    state['purpose'] = purpose
                _write_state(handle, state)
            except OSError:
                try:
                    _unlock(handle.fileno())
                finally:
                    handle.close()
                raise
        except Exception:
            if not handle.closed:
                handle.close()
            custody.close()
            raise
        return HeldFileLock(path=lock_path, _handle=handle, _unlock=_unlock, _custody=custody)
    return None


def lock_is_held(path: Path) -> bool:
    """Check an existing OS lock without creating or changing its state file."""
    lock, unlock = _platform_lock_ops()
    with path.open('r+b') as handle:
        try:
            lock(handle.fileno())
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                return True
            raise
        unlock(handle.fileno())
    return False


@contextmanager
def hold_file_lock(handle):
    """Hold an OS lock on an already-open ephemeral file; do not publish state."""
    lock, unlock = _platform_lock_ops()
    lock(handle.fileno())
    try:
        yield
    finally:
        unlock(handle.fileno())
