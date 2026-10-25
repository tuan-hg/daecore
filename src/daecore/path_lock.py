"""Serialize access to one path across threads and processes.

A persistent hidden sibling lock file carries the cross-process lock, so the
data file itself stays free for atomic replacement on Windows. Telemetry
logs, audit trails and failure logs share this lock; its file name and the
locked byte are what every runtime version agrees on.
"""
from __future__ import annotations

import errno
import os
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import file_probe
from daecore.private_files import control_descriptor, control_directory

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
# A diagnostic write on a reply's path gives up sooner and counts the lost
# row instead. Readers hold a log's lock about 0.1 s for its largest rotated
# set (four 10 MiB files, measured 2026-10-22), so only a stall reaches this.
SERVING_LOCK_TIMEOUT_SECONDS = 1.0

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_LOCK_DEPTH = threading.local()


def lock_path_for(path: Path) -> Path:
    """The persistent coordination file for one serialized data path."""
    path = Path(path)
    return path.with_name(f'.{path.name}.lock')


@contextmanager
def serialized_path(
    path: Path,
    *,
    timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Serialize access to one path across threads and processes.

    A persistent hidden sibling lock file is used; the data file itself is
    never locked, so atomic replacement remains available on Windows.
    Re-entry by the same thread is supported.
    """
    path = Path(path)
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    thread_lock = _thread_lock_for(key)
    if not thread_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise TimeoutError(
            errno.ETIMEDOUT,
            f'timed out waiting for telemetry lock for {path}',
        )

    depths = getattr(_LOCK_DEPTH, 'paths', None)
    if depths is None:
        depths = {}
        _LOCK_DEPTH.paths = depths
    depth = depths.get(key, 0)
    depths[key] = depth + 1
    try:
        if depth:
            yield
            return
        lock_path = lock_path_for(path)
        if not file_probe.path_is_dir(lock_path.parent):
            # The first lock may create the Daecore home itself; control
            # custody keeps other accounts' inherited write access out of it.
            with control_directory(lock_path.parent, create=True):
                pass
        with _cross_process_lock(lock_path, deadline=deadline):
            yield
    finally:
        next_depth = depths.get(key, 1) - 1
        if next_depth:
            depths[key] = next_depth
        else:
            depths.pop(key, None)
        thread_lock.release()


def _thread_lock_for(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def _cross_process_lock(path: Path, *, deadline: float) -> Iterator[None]:
    custody = ExitStack()
    fd = custody.enter_context(control_descriptor(path, create=True, writable=True))
    try:
        handle = os.fdopen(fd, 'r+b', closefd=False)
    except BaseException:
        custody.close()
        raise
    locked = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        while True:
            handle.seek(0)
            try:
                _lock_one_byte(handle)
                locked = True
                break
            except OSError as exc:
                if not _lock_is_busy(exc):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        errno.ETIMEDOUT,
                        f'timed out waiting for telemetry lock {path}',
                    ) from exc
                time.sleep(0.01)
        yield
    finally:
        try:
            if locked:
                handle.seek(0)
                _unlock_one_byte(handle)
        finally:
            try:
                handle.close()
            finally:
                custody.close()


def _lock_one_byte(handle) -> None:
    if os.name == 'nt':
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_one_byte(handle) -> None:
    if os.name == 'nt':
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _lock_is_busy(exc: OSError) -> bool:
    return (
        exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}
        or getattr(exc, 'winerror', None) in {32, 33, 36}
    )


__all__ = [
    'DEFAULT_LOCK_TIMEOUT_SECONDS',
    'serialized_path',
    'lock_path_for',
]
