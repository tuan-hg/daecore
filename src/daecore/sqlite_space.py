"""Page-space observations and budgets, independent of database/key ownership."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread

from daecore.sqlite_identity import read_snapshot

_STEP_PAGES = 256
_CHECKPOINT_BACKLOG_BYTES = 64 << 20
_PRESSURE_FREE_BYTES = 512 << 20


def database_family_paths(path: Path) -> list[Path]:
    """The database and WAL coordination files in the supported storage layout."""
    return [path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')]


@dataclass(frozen=True, slots=True)
class PageUsage:
    page_size: int
    page_count: int
    free_pages: int
    auto_vacuum: int

    def __post_init__(self):
        if (any(type(value) is not int for value in
                (self.page_size, self.page_count, self.free_pages, self.auto_vacuum))
                or self.page_size not in {1 << shift for shift in range(9, 17)}
                or not 0 <= self.free_pages <= self.page_count <= 2**32 - 1
                or self.auto_vacuum not in {0, 1, 2}):
            raise ValueError('invalid SQLite page-space evidence')

    @property
    def live_bytes(self) -> int:
        return (self.page_count - self.free_pages) * self.page_size

    @property
    def reusable_bytes(self) -> int:
        return self.free_pages * self.page_size


def observe_pages(connection) -> PageUsage:
    """Read page metadata only; no checkpoint, layout change or table scan."""
    with read_snapshot(connection):
        return PageUsage(*(int(connection.execute(f'PRAGMA {name}').fetchone()[0])
                           for name in ('page_size', 'page_count', 'freelist_count', 'auto_vacuum')))


@dataclass(frozen=True, slots=True)
class PageReclamation:
    status: str
    reason: str
    before: PageUsage
    after: PageUsage


def retained_pages(usage: PageUsage, available_bytes: int | None) -> int:
    """Keep reusable room normally; a measured low-space condition reduces it."""
    retained = (1 << 20 if available_bytes is not None and available_bytes < _PRESSURE_FREE_BYTES
                else max(16 << 20, min(64 << 20, usage.live_bytes // 10)))
    return (retained + usage.page_size - 1) // usage.page_size


def settle_wal(connection, page_size: int, *, deadline: float | None = None) -> str | None:
    """Bound native checkpoint work as well as SQL waiting.

    The backlog check is admission evidence, not exclusion of later writers.
    SQLite checks interrupt between checkpoint pages, but does not invoke its
    VM progress handler there. A scoped guard cancels that native work at the
    deadline; it stops and joins before the connection can be reused or closed.
    OS page writes/fsync are still not preemptible. A cancelled checkpoint keeps
    none of its progress, so callers pass their whole budget; without one the
    work is bounded at 100 ms.
    """
    if deadline is None:
        deadline = time.monotonic() + .1
    if time.monotonic() >= deadline:
        return 'database checkpoint budget exhausted'
    # An unknown NOOP argument on an older SQLite could mean PASSIVE, which
    # would perform the work that this preflight is meant to bound.
    version = tuple(int(part) for part in connection.execute('SELECT sqlite_version()').fetchone()[0].split('.'))
    if version < (3, 51, 0):
        return 'this SQLite cannot inspect write-log progress without checkpointing'
    busy, frames, copied = connection.execute('PRAGMA wal_checkpoint(NOOP)').fetchone()
    if busy:
        return 'another database checkpoint is active'
    if max(0, frames - copied) * page_size > _CHECKPOINT_BACKLOG_BYTES:
        return 'write-log backlog exceeds bounded maintenance; the normal writer must checkpoint it first'
    finished = Event()

    def interrupt_late_work():
        if not finished.wait(max(0, deadline - time.monotonic())):
            # Repeat until completion: a preempted caller can begin the native
            # checkpoint after the first interrupt ran while SQLite was idle.
            while not finished.is_set():
                connection.interrupt()
                finished.wait(.001)

    guard = Thread(target=interrupt_late_work, name='daecore-checkpoint-deadline', daemon=True)
    guard.start()
    try:
        busy, _frames, _copied = connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
    except Exception as exc:
        if (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff == sqlite3.SQLITE_INTERRUPT and time.monotonic() >= deadline:
            return 'database checkpoint budget exhausted; unfinished work remains in the write log'
        raise
    finally:
        finished.set()
        guard.join()
    return 'a reader or writer still pins the write log' if busy else None


def clear_wal(connection) -> bool:
    """Give back the space of a write log its writer has finished with; False while another connection uses it.

    SQLite does this itself only when the last connection closes. Pages are copied before the writer lock is
    taken, and the lock then waits for nobody, so a search or an edit running now is never held up.
    """
    waits = int(connection.execute('PRAGMA busy_timeout').fetchone()[0])
    connection.execute('PRAGMA busy_timeout=0')
    try:
        connection.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone()
        return not connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]
    finally:
        connection.execute(f'PRAGMA busy_timeout={waits}')


def reclaim_pages(connection, *, deadline: float, available_bytes: int | None,
                  max_pages: int = 4096) -> PageReclamation:
    """Reclaim in small SQL steps; owners retain connection and close custody.

    The connection must be outside a transaction and use zero busy waiting.
    Its owner supplies any progress deadline from opening through close. A
    Work limits bound SQL pages and native checkpoint duration, not OS fsync
    latency. The checkpoint backlog threshold is admission evidence only.
    Physical file-family observations belong to the caller, not this result.
    """
    if type(max_pages) is not int or not 1 <= max_pages <= 4096:
        raise ValueError('invalid incremental reclamation page limit')
    if connection.in_transaction or int(connection.execute('PRAGMA busy_timeout').fetchone()[0]) != 0:
        raise ValueError('incremental reclamation requires an idle, nonwaiting connection')
    before = observe_pages(connection)
    if before.auto_vacuum != 2:
        return PageReclamation('unsupported', 'database layout does not support incremental reclamation', before, before)
    if time.monotonic() >= deadline:
        return PageReclamation('deferred', 'database maintenance budget exhausted', before, before)
    wal = connection.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'wal'
    if wal and (reason := settle_wal(connection, before.page_size, deadline=deadline)):
        return PageReclamation('deferred', reason, before, before)
    keep = retained_pages(before, available_bytes)
    remaining = min(max_pages, max(0, before.free_pages - keep))
    # Half of what is left stays for the closing checkpoint of these pages.
    vacuum_until = time.monotonic() + (deadline - time.monotonic()) / 2
    while remaining and time.monotonic() < vacuum_until:
        batch = min(_STEP_PAGES, remaining)
        connection.execute(f'PRAGMA incremental_vacuum({batch})').fetchall()
        remaining -= batch
    after = observe_pages(connection)
    if wal and (reason := settle_wal(connection, after.page_size, deadline=deadline)):
        # This pass's work stays in the write log; the next pass settles it before adding more.
        return PageReclamation('pending', reason, before, after)
    if after.free_pages > retained_pages(after, available_bytes):
        return PageReclamation('pending', 'free-page backlog will continue in a later maintenance pass', before, after)
    return PageReclamation('complete', 'remaining free pages are retained for ordinary reuse', before, after)


def reclaim_for_owner(connection, directory: Path, *, deadline: float | None = None) -> PageReclamation:
    """One pass of :func:`reclaim_pages`, 100 ms unless told otherwise, on a connection its owner lends while idle.

    The connection's own waiting and checkpoint settings return afterwards. ``directory`` names the volume.
    """
    from daecore.disk_capacity import free_bytes

    try:
        available = free_bytes(directory)
    except OSError:
        available = None
    waits = int(connection.execute('PRAGMA busy_timeout').fetchone()[0])
    checkpoint = int(connection.execute('PRAGMA wal_autocheckpoint').fetchone()[0])
    connection.execute('PRAGMA busy_timeout=0')
    connection.execute('PRAGMA wal_autocheckpoint=0')
    try:
        return reclaim_pages(connection, deadline=time.monotonic() + .1 if deadline is None else deadline,
                             available_bytes=available)
    finally:
        connection.execute(f'PRAGMA busy_timeout={waits}')
        connection.execute(f'PRAGMA wal_autocheckpoint={checkpoint}')


def install_pointer_map(connection) -> None:
    """Let a new database return its empty pages in small steps from the start; run before anything is stored.

    SQLCipher has already initialized its encrypted header, so an empty-database vacuum installs the pointer map.
    """
    connection.execute('PRAGMA auto_vacuum=INCREMENTAL')
    connection.execute('VACUUM')
