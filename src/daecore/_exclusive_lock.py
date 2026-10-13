"""Cross-platform held-handle exclusive file lock."""
from __future__ import annotations

import contextlib
import ctypes
import datetime
import errno
import os
import sys
from collections.abc import Callable, Iterator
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


def lock_operations(*, exclusive: bool, offset: int = 0, blocking: bool = False) -> tuple[Callable[[int], None], Callable[[int], None]]:
    """Default to immediate refusal; blocking callers wait in the OS without polling."""
    if os.name != "nt":
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH

        def lock(fd: int) -> None:
            fcntl.flock(fd, mode | (0 if blocking else fcntl.LOCK_NB))

        def unlock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)

        return lock, unlock

    import msvcrt
    from ctypes import wintypes

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    lock_file = kernel32.LockFileEx
    lock_file.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    lock_file.restype = wintypes.BOOL
    unlock_file = kernel32.UnlockFileEx
    unlock_file.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    unlock_file.restype = wintypes.BOOL
    flags = (0 if blocking else 0x1) | (0x2 if exclusive else 0x0)
    overlapped = OVERLAPPED()
    overlapped.Offset = offset & 0xFFFFFFFF
    overlapped.OffsetHigh = offset >> 32

    def lock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not lock_file(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            raise OSError(code, "file lease is held", None, code)

    def unlock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not unlock_file(handle, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            raise OSError(code, "file lease unlock failed", None, code)

    return lock, unlock



@contextlib.contextmanager
def acquire_lease(lock_path: Path, *, exclusive: bool, create: bool = True,
                  offset: int = _WIN32_LOCK_BYTE, descriptor: int | None = None) -> Iterator[IO]:
    """Lease a handle without changing file data.

    Windows supports separate byte ranges in one control file. POSIX leases
    cover the whole file; callers needing ranges must select that platform.
    A supplied descriptor transfers ownership and leases the already-created
    file instead of reopening its mutable pathname.
    """
    from daecore.private_files import control_descriptor

    writable = exclusive or create
    custody = contextlib.ExitStack()
    if descriptor is None:
        descriptor = custody.enter_context(control_descriptor(lock_path, create=create, writable=writable))
    else:
        custody.callback(os.close, descriptor)
    try:
        handle = os.fdopen(descriptor, 'r+b' if writable else 'rb', closefd=False)
    except BaseException:
        custody.close()
        raise
    try:
        lock, _unlock = lock_operations(exclusive=exclusive, offset=offset)
        try:
            lock(handle.fileno())
        except OSError as exc:
            if exc.errno in _CONTENTION_ERRNOS or getattr(exc, 'winerror', None) in {32, 33}:
                raise LockHeldError('an owner or reader holds the lease') from exc
            raise
        yield handle
    finally:
        # Closing the owning handle releases the OS lease on both platforms,
        # including after a failed acquisition. No second unlock can obscure
        # the operation's exception or leave a descriptor open on setup failure.
        try:
            handle.close()
        finally:
            custody.close()


@contextlib.contextmanager
def acquire_exclusive(
    lock_path: Path,
    *,
    contention_message: str = "exclusive lock held by another process",
    lock: Callable[[int], bool] | None = None,
) -> Iterator[IO]:
    """Acquire a non-blocking OS lock and hold it through the file handle.

    ``lock`` replaces the platform lock with a caller's kernel that takes a descriptor and returns
    whether it won; the record and the release stay the same.
    """
    from daecore.private_files import control_descriptor, control_directory

    with control_directory(lock_path.parent, create=True):
        pass
    custody = contextlib.ExitStack()
    descriptor = custody.enter_context(control_descriptor(lock_path, create=True, writable=True))
    try:
        fh = os.fdopen(descriptor, 'r+', encoding='utf-8', closefd=False)
    except BaseException:
        custody.close()
        raise
    try:
        if lock is not None:
            if not lock(fh.fileno()):
                raise LockHeldError(contention_message)
        elif sys.platform == "win32":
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
        custody.close()


def probe_lock_held(fh) -> bool:
    """Return True if another process holds the OS lock on *fh*, False if free.

    Uses the same per-platform primitive as ``acquire_exclusive``:

    - Windows: ``msvcrt.locking`` at ``_WIN32_LOCK_BYTE`` with ``LK_NBLCK``.
      Success means the byte was not locked; the probe holds it momentarily.
      Release it immediately with ``LK_UNLCK`` before returning.
    - POSIX: ``fcntl.flock`` with ``LOCK_EX | LOCK_NB``.
      ``BlockingIOError`` means the lock is held; success means it was free.
      Release with ``LOCK_UN`` immediately.

    On unexpected OSError the exception propagates to the caller; see
    :func:`exclusive_lock_held` for the fail-closed probe by path.
    """
    if sys.platform == "win32":
        import msvcrt
        fh.seek(_WIN32_LOCK_BYTE)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            # LK_NBLCK raises OSError when locked by another process.
            return True
        # Acquired by this probe — release immediately so the next caller is not blocked.
        fh.seek(_WIN32_LOCK_BYTE)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return False
    else:
        import fcntl
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Another process holds the lock.
            return True
        # Acquired by this probe — release immediately.
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False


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
    from daecore.private_files import control_descriptor

    custody = contextlib.ExitStack()
    try:
        descriptor = custody.enter_context(control_descriptor(lock_path, writable=True))
        fh = os.fdopen(descriptor, 'r+b', closefd=False)
    except FileNotFoundError:
        custody.close()
        return False
    except OSError:
        custody.close()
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
        custody.close()


__all__ = [
    "LockHeldError",
    "acquire_exclusive",
    "acquire_lease",
    "exclusive_lock_held",
    "probe_lock_held",
]
