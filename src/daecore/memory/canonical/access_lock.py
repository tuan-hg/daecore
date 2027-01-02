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

from daecore._exclusive_lock import (
    LockHeldError,
    LockHolder,
    lock_contended,
    read_holder,
    record_holder,
)
from daecore.memory.canonical.errors import (
    MemoryStoreLockError,
    MemoryStoreLockTimeout,
    MemoryWriteTimeError,
)
from daecore.observability.rolling import record_store_lease_hold
from daecore.stage_timings import stage

ACCESS_LOCK_FILENAME = '.store-access.lock'
DEFAULT_ACCESS_TIMEOUT_SECONDS = 5.0
_RETRY_INTERVAL_SECONDS = 0.05

# Windows byte-range locks block other handles' reads of the locked bytes, so
# the lock byte sits past EOF, leaving the holder record readable to waiters.
# Mirrors _exclusive_lock.py.
_WIN32_LOCK_BYTE = 0xFFFFFFFE

_registry_guard = threading.Lock()
_path_locks: dict[str, threading.RLock] = {}
# Each held path's open handle, nesting depth and the holder it recorded, then when and by which operation the
# lease was taken: the hold belongs to the lease, whichever nested frame happens to release it last.
_held: dict[str, list] = {}


class StoreAccessBusyError(LockHeldError):
    """Another process owns the canonical store for a replacing operation."""

    def __init__(self, message: str, *, holder: LockHolder | None = None) -> None:
        super().__init__(message)
        self.holder = holder
        self.waited: str | None = None
        self.thread = False


    @classmethod
    def held(cls, waited: str, holder: LockHolder | None, *, thread: bool = False) -> StoreAccessBusyError:
        """The refusal after ``waited``, naming ``holder``, a thread of this process when ``thread``."""
        error = cls('', holder=holder)
        error.waited, error.thread = waited, thread
        error.args = (error.describe(),)
        return error

    def describe(self, show=None) -> str:
        """This refusal with its holder's start time rendered by ``show`` (UTC by default)."""
        if self.waited is None:
            return str(self)
        if self.holder is None:
            return f'{self.waited}; another process is replacing or writing the store'
        if self.thread:
            since = self.holder.since_utc if show is None else show(self.holder.since)
            return f'{self.waited}; another thread holds it for {self.holder.operation} since {since}'
        return f'{self.waited}; its last recorded holder is {self.holder.describe(show)}'


# Each is raised only when acquiring the store fails, before an attempt writes:
# the first two because another holder has it, the last because the lock itself
# failed. A mutation defers them to its invocation's boundary, which rolls the
# attempt back before describing it as unapplied.
MEMORY_STORE_ACQUISITION_ERRORS = (StoreAccessBusyError, MemoryStoreLockTimeout, MemoryStoreLockError)


def shown_message(error: BaseException, show) -> str:
    """An error's message with the times a busy store's holder or a clock refusal carries rendered by
    ``show``, and any other message as written.

    A failure that wraps such a refusal, quoting its text and raised from it, shows that quote rendered
    by ``show`` too.
    """
    timed = StoreAccessBusyError | MemoryWriteTimeError
    if isinstance(error, timed):
        return error.describe(show)
    text, cause = str(error), error.__cause__
    if isinstance(cause, timed) and str(cause) in text:
        return text.replace(str(cause), cause.describe(show))
    return text


def store_access_lock_path(home: str | Path) -> Path:
    return Path(home) / ACCESS_LOCK_FILENAME


def _try_lock(handle: IO) -> bool:
    """Whether the lease was taken; False only when another holder has it."""
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(_WIN32_LOCK_BYTE)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if lock_contended(exc):
            return False
        raise
    return True


def _busy(path: Path, waited: str) -> StoreAccessBusyError:
    """The refusal naming the lease file's last recorded holder, when it has a well-formed one."""
    return StoreAccessBusyError.held(waited, read_holder(path))


@stage('store_wait')
def _wait_for_thread(guard: threading.RLock, path: Path, deadline: float, waited: str) -> None:
    """Wait until no other thread of this process holds the lease, or refuse in the name of what does."""
    if guard.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return
    with _registry_guard:
        entry = _held.get(str(path))
    if entry is None:
        # The thread holding the guard is itself still waiting for the
        # lease, so the file's record names what actually holds it.
        raise _busy(path, waited)
    raise StoreAccessBusyError.held(waited, entry[2], thread=True)


@stage('store_wait')
def _take(path: Path, operation: str, deadline: float, waited: str) -> tuple[IO, LockHolder]:
    """Open, lock and record the lease, closing the handle on any failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Read-write without append, so the holder record replaces the last one.
    handle = open(path, 'r+b', opener=lambda name, flags: os.open(name, flags | os.O_CREAT, 0o666))
    try:
        while not _try_lock(handle):
            if time.monotonic() >= deadline:
                raise _busy(path, waited)
            time.sleep(_RETRY_INTERVAL_SECONDS)
        return handle, record_holder(handle, operation)
    except BaseException:
        handle.close()
        raise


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
    past ``timeout_seconds``, and :class:`MemoryStoreLockError` at once when the
    lease itself fails. A mutation that cannot acquire must fail rather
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
    waited = f'{operation} timed out after {timeout_seconds:.3f}s waiting for the canonical store lease {path}'
    _wait_for_thread(guard, path, deadline, waited)
    opened: IO | None = None
    try:
        with _registry_guard:
            entry = _held.get(key)
        if entry is None:
            try:
                handle, holder = _take(path, operation, deadline, waited)
            except OSError as exc:
                # Contention arrives as StoreAccessBusyError; any OS failure
                # here is a fault of the lease that waiting cannot cure.
                raise MemoryStoreLockError.from_fault(
                    f'{operation} could not take the canonical store lease {path}', exc,
                ) from exc
            opened = handle
            with _registry_guard:
                _held[key] = [handle, 1, holder, time.monotonic(), operation]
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
            dropped: list | None = None
            with _registry_guard:
                entry = _held.get(key)
                if entry is not None:
                    entry[1] -= 1
                    if entry[1] <= 0:
                        dropped = _held.pop(key)
            if dropped is not None:
                drop_handle, _depth, _holder, taken_at, taken_by = dropped
                try:
                    _unlock(drop_handle)
                finally:
                    drop_handle.close()
                    opened = None
                record_store_lease_hold(taken_by, time.monotonic() - taken_at)
    finally:
        if opened is not None and opened.closed is False and key not in _held:
            opened.close()
        guard.release()


__all__ = [
    'ACCESS_LOCK_FILENAME',
    'DEFAULT_ACCESS_TIMEOUT_SECONDS',
    'MEMORY_STORE_ACQUISITION_ERRORS',
    'StoreAccessBusyError',
    'shown_message',
    'store_access',
    'store_access_lock_path',
]
