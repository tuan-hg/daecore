"""Cross-platform held-handle exclusive file lock, and the faults Daecore reports when a lock cannot be taken."""
from __future__ import annotations

import contextlib
import ctypes
import datetime
import errno
import io
import os
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO


class LockHeldError(RuntimeError):
    """Raised when another process holds an exclusive lock."""


# A holder record is a pid, a UTC time and an optional operation, one per line.
# Only that shape is reported, so a replaced or damaged file can never put
# arbitrary text into a refusal.
_HOLDER_RECORD_LIMIT = 256
_HOLDER_PID = re.compile(r'[0-9]{1,10}')
_HOLDER_OPERATION = re.compile(r'[a-z][a-z0-9 _.-]{0,63}')


@dataclass(frozen=True)
class LockHolder:
    """The process, and the operation it named, that a lock file last recorded."""

    pid: int
    since: datetime.datetime
    operation: str | None = None

    @property
    def since_utc(self) -> str:
        return self.since.astimezone(datetime.UTC).replace(microsecond=0).isoformat().replace('+00:00', 'Z')

    def describe(self, show: Callable[[datetime.datetime], str] | None = None) -> str:
        """The holder in words, its start time rendered by ``show`` (UTC by default)."""
        since = self.since_utc if show is None else show(self.since)
        return f'{self.operation or "an operation"} in process {self.pid} since {since}'

    def __str__(self) -> str:
        return self.describe()


def record_holder(handle: IO, operation: str | None = None, *, durable: bool = False) -> LockHolder:
    """Record this process in the held lock file: pid, UTC time and any operation.

    The record outlives its holder until the next holder overwrites it, so a
    waiter can only call it the last recorded holder. ``durable`` also syncs
    it to disk, for records that outlast a crash.
    """
    from daecore.time_utils import utc_now

    holder = LockHolder(os.getpid(), utc_now(), operation)
    lines = [str(holder.pid), holder.since.isoformat(), *([operation] if operation is not None else [])]
    text = ''.join(f'{line}\n' for line in lines)
    handle.seek(0)
    handle.truncate()
    # The handle's own mode decides, so a wrapper around a text handle still receives text.
    binary = not isinstance(handle, io.TextIOBase) and 'b' in getattr(handle, 'mode', 'b')
    handle.write(text.encode('utf-8') if binary else text)
    handle.flush()
    if durable:
        with contextlib.suppress(OSError):
            os.fsync(handle.fileno())
    return holder


def read_holder(lock_path: Path) -> LockHolder | None:
    """The holder ``lock_path`` last recorded, or None without a well-formed record.

    Windows lock bytes sit past EOF, so the record stays readable while held.
    """
    from daecore.private_files import control_descriptor

    try:
        with control_descriptor(lock_path) as descriptor, os.fdopen(descriptor, 'rb', closefd=False) as handle:
            lines = handle.read(_HOLDER_RECORD_LIMIT).decode('utf-8').split('\n')
        since = datetime.datetime.fromisoformat(lines[1])
        # Converted here, so an offset time with no UTC equivalent is malformed too.
        since = None if since.tzinfo is None else since.astimezone(datetime.UTC)
    except (OSError, UnicodeDecodeError, IndexError, ValueError, OverflowError):
        return None
    # Only finished lines count, so a record read while it is rewritten cannot shorten one.
    if len(lines) < 3 or not _HOLDER_PID.fullmatch(lines[0]) or since is None:
        return None
    operation = lines[2] if len(lines) > 3 and _HOLDER_OPERATION.fullmatch(lines[2]) else None
    return LockHolder(int(lines[0]), since, operation)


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
# LockFileEx reports a held range as ERROR_LOCK_VIOLATION (33), and an open
# conflict as ERROR_SHARING_VIOLATION (32).
_CONTENTION_WINERRORS = frozenset({32, 33})


def lock_contended(exc: OSError) -> bool:
    """Whether a failed non-blocking lock signals another holder.

    Anything else is a fault of the lock itself, which waiting cannot cure:
    reporting it as held would make a caller poll a permanent fault to its
    deadline and then call it busy. A Windows code decides when present,
    because ERROR_ACCESS_DENIED shares contention's EACCES; msvcrt and POSIX
    report contention by errno alone.
    """
    winerror = getattr(exc, 'winerror', None)
    if winerror is not None:
        return winerror in _CONTENTION_WINERRORS
    return exc.errno in _CONTENTION_ERRNOS


class LockFault(OSError):
    """A coordination lock that failed for a reason other than another holder, such as an access denial.

    It is Daecore's own fault, which only the operator can repair, so it is never retryable and never reads
    as busy. It proves only that this acquisition failed. Its text names no path but does name the repair,
    so any message that shows it tells the operator what to do; MCP, HTTP retrieval, the command line and
    Doctor report it as itself, whatever error wraps it.
    """

    code: str
    noun: str
    retryable = False
    # The repair alone, for a screen that adds its own command to run again.
    repair = "repair access to Daecore's coordination files"
    action = f"{repair}, then run `daecore doctor` and retry"

    def __init__(self, lock: str, number: int | None, winerror: int | None = None):
        super().__init__(number, f'the {lock} could not be taken')
        self.lock = lock
        self.winerror = winerror

    @classmethod
    def from_fault(cls, lock: str, exc: OSError):
        """``lock`` failed because of ``exc``, keeping its numeric causes on every platform."""
        return cls(lock, exc.errno, getattr(exc, 'winerror', None))

    @property
    def problem(self) -> str:
        """The failure without its repair, for a screen that shows the repair on its own line."""
        return f'{self._failure()}.'

    def _failure(self) -> str:
        name = errno.errorcode.get(self.errno) if self.errno is not None else None
        return f"Daecore could not acquire its {self.noun} lock" + (f" ({name})" if name else "")

    def __str__(self) -> str:
        return f'{self._failure()}; {self.action}.'


class OperationAdmissionLockError(LockFault):
    """An operation admission lock; the command may have changed something before it."""

    code = 'operation_lock_failed'
    noun = 'operation'


class LifecycleLockError(LockFault):
    """The lifecycle lease's lock."""

    code = 'lifecycle_lock_failed'
    noun = 'lifecycle'


class ExecutionQueueLockError(LockFault):
    """The native model execution queue's control or native lock, independent of the model and its provider."""

    code = 'execution_queue_lock_failed'
    noun = 'model execution'

    def to_payload(self):
        return {'lock': self.lock, 'errno': self.errno, 'winerror': self.winerror}

    @classmethod
    def from_payload(cls, value):
        if (not isinstance(value, dict) or set(value) != {'lock', 'errno', 'winerror'}
                or value['lock'] not in ('control', 'native')
                or any(number is not None and (type(number) is not int or not 0 <= number <= 0xffffffff)
                       for number in (value['errno'], value['winerror']))):
            raise ValueError('invalid execution queue lock fault')
        return cls(value['lock'], value['errno'], value['winerror'])


def lock_fault(exc: BaseException | None) -> LockFault | None:
    """``exc`` when it is a lock fault, or the lock fault it was explicitly raised from.

    A group's members count as its causes, since a group can carry the failure a wrapper names.
    """
    pending, seen = [exc], set()
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        if isinstance(exc, LockFault):
            return exc
        seen.add(id(exc))
        pending.append(exc.__cause__)
        if isinstance(exc, BaseExceptionGroup):
            pending.extend(reversed(exc.exceptions))
    return None


def lock_operations(*, exclusive: bool, offset: int = 0, blocking: bool = False,
                    length: int = 1) -> tuple[Callable[[int], None], Callable[[int], None]]:
    """Default to immediate refusal; blocking callers wait in the OS without polling.

    On Windows ``length`` bytes from ``offset`` are locked; POSIX locks the whole file.
    """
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

    low, high = length & 0xFFFFFFFF, length >> 32

    def lock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not lock_file(handle, flags, 0, low, high, ctypes.byref(overlapped)):
            # The code says whether another holder has it or the lock itself failed.
            code = ctypes.get_last_error()
            raise OSError(code, "file lock could not be taken", None, code)

    def unlock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not unlock_file(handle, 0, low, high, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            raise OSError(code, "file lease unlock failed", None, code)

    return lock, unlock



@contextlib.contextmanager
def acquire_lease(lock_path: Path, *, exclusive: bool, create: bool = True,
                  offset: int = _WIN32_LOCK_BYTE, descriptor: int | None = None,
                  others_may_write: bool = False) -> Iterator[IO]:
    """Lease a handle without changing file data.

    Windows supports separate byte ranges in one control file. POSIX leases
    cover the whole file; callers needing ranges must select that platform.
    A supplied descriptor transfers ownership and leases the already-created
    file instead of reopening its mutable pathname. ``others_may_write`` leases
    another program's lock file, as :func:`control_descriptor` describes.
    """
    from daecore.private_files import control_descriptor

    writable = exclusive or create
    custody = contextlib.ExitStack()
    if descriptor is None:
        descriptor = custody.enter_context(control_descriptor(
            lock_path, create=create, writable=writable, others_may_write=others_may_write))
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
            if lock_contended(exc):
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
    whether it won; the record and the release stay the same. A lock taken on a file that a purge
    removed meanwhile is dropped and taken on the current file.
    """
    from daecore.private_files import control_descriptor, control_directory
    from daecore.relay_support.custody import held_file_replaced

    with control_directory(lock_path.parent, create=True):
        pass
    for _attempt in range(2):
        custody = contextlib.ExitStack()
        descriptor = custody.enter_context(control_descriptor(lock_path, create=True, writable=True))
        try:
            fh = os.fdopen(descriptor, 'r+', encoding='utf-8', closefd=False)
        except BaseException:
            custody.close()
            raise
        try:
            _take_exclusive(fh, lock, contention_message)
            replaced = held_file_replaced(fh.fileno(), lock_path)
        except BaseException:
            with contextlib.suppress(Exception):
                fh.close()
            custody.close()
            raise
        if not replaced:
            break
        # Closing releases the lock on the removed file.
        with contextlib.suppress(Exception):
            fh.close()
        custody.close()
    else:
        raise LockHeldError(contention_message)
    try:
        record_holder(fh, durable=True)
        yield fh
    finally:
        with contextlib.suppress(Exception):
            fh.close()
        custody.close()


def _take_exclusive(fh: IO, lock: Callable[[int], bool] | None, contention_message: str) -> None:
    """Take the exclusive lock on ``fh``, raising ``LockHeldError`` when another holder has it."""
    if lock is not None:
        if not lock(fh.fileno()):
            raise LockHeldError(contention_message)
        return
    if sys.platform == "win32":
        import msvcrt

        try:
            fh.seek(_WIN32_LOCK_BYTE)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if lock_contended(exc):
                raise LockHeldError(contention_message) from exc
            raise
        return
    import fcntl

    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # Contention can surface as EACCES (PermissionError), which
        # is not a BlockingIOError.
        if lock_contended(exc):
            raise LockHeldError(contention_message) from exc
        raise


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
    "ExecutionQueueLockError",
    "LifecycleLockError",
    "LockFault",
    "LockHeldError",
    "LockHolder",
    "OperationAdmissionLockError",
    "acquire_exclusive",
    "acquire_lease",
    "exclusive_lock_held",
    "lock_contended",
    "lock_fault",
    "probe_lock_held",
    "read_holder",
    "record_holder",
]
