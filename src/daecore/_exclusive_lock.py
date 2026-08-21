"""Cross-platform held-handle exclusive file lock."""
from __future__ import annotations

import contextlib
import datetime
import errno
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO


class LockHeldError(RuntimeError):
    """Raised when another process holds an exclusive lock."""


# A past-EOF byte lets Windows diagnostic readers inspect file content while
# the lock remains authoritative for cooperating writers.
_WIN32_LOCK_BYTE = 0xFFFFFFFE

# Errnos that mean "another holder has this lock", as opposed to "this
# filesystem cannot lock at all". POSIX flock/lockf report contention as
# EWOULDBLOCK/EAGAIN *or* EACCES (Python maps EACCES to PermissionError, not
# BlockingIOError); Windows msvcrt LK_NBLCK reports EACCES, and a detected
# deadlock EDEADLK.
_CONTENTION_ERRNOS = frozenset(
    {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}
)


@contextlib.contextmanager
def acquire_exclusive(
    lock_path: Path,
    *,
    contention_message: str = "exclusive lock held by another process",
) -> Iterator[IO]:
    """Acquire a non-blocking OS lock and hold it through the file handle."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                fh.seek(_WIN32_LOCK_BYTE)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                # Same contention discipline as the POSIX branch: a syscall
                # fault that does not signal contention is a real error, and
                # reporting it as "held" would make waiters poll a permanent
                # fault for the full stage-wait bound.
                fh.close()
                if exc.errno in _CONTENTION_ERRNOS:
                    raise LockHeldError(contention_message) from exc
                raise
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                # Contention can surface as EACCES (PermissionError), which
                # is not a BlockingIOError; anything else is a real fault.
                fh.close()
                if exc.errno in _CONTENTION_ERRNOS:
                    raise LockHeldError(contention_message) from exc
                raise

        timestamp = datetime.datetime.now(datetime.UTC).isoformat()
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n{timestamp}\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
        yield fh
    finally:
        with contextlib.suppress(Exception):
            fh.close()


def exclusive_lock_held(lock_path: Path) -> bool:
    """True when another process currently holds ``lock_path``.

    A pure probe for read-only surfaces: it never creates the lock file,
    never writes to it, and releases its momentary probe lock immediately.
    It also never raises: a missing file means nothing can be holding it. Any
    other uncertainty reads as held. That fail-closed answer matters because
    callers use this probe to decide whether staging scratch is safe to touch;
    an unreadable lock or unsupported lock syscall cannot prove that no other
    process owns the stage. The probe's own unlock is best-effort: closing the
    handle releases the momentary lock on both platforms.
    """
    try:
        fh = open(lock_path, "r+b")
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                fh.seek(_WIN32_LOCK_BYTE)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            with contextlib.suppress(OSError):
                fh.seek(_WIN32_LOCK_BYTE)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            return False
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    finally:
        with contextlib.suppress(Exception):
            fh.close()


__all__ = [
    "LockHeldError",
    "_WIN32_LOCK_BYTE",
    "acquire_exclusive",
    "exclusive_lock_held",
]
