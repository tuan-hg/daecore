"""SQLCipher integration for Daecore encrypted canonical storage.

Public helpers wrap the bundled SQLCipher driver with the PRAGMA chain
required by the storage layer (composition with the concurrency spec):

  PRAGMA key = "x'<hex>'"          -- 256-bit raw key
  PRAGMA cipher_compatibility = 4  -- pin SQLCipher 4.x format
  PRAGMA journal_mode = WAL        -- composition with concurrency spec
  PRAGMA synchronous = NORMAL|FULL -- derived index default | canonical store
  PRAGMA wal_autocheckpoint = 1000 -- unchanged from open_db()

Failure modes (F-encstore-*) surface as
:class:`EncryptedDbUnavailable` so callers can map to operator-visible
remediation. The driver-specific exceptions
are wrapped at the boundary; callers use this module's exception groups.

Higher layers choose durability by role: the canonical generated-memory store
uses ``FULL`` so an acknowledged write survives abrupt process or power loss;
the rebuildable retrieval index uses ``NORMAL``. This module does not decide
store-key derivation, keystore selection, or WAL-checkpoint cadence.
"""
from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.request_deadline import current_read_budget

try:
    from daecore_core import sqlcipher as _sqlcipher
except ImportError as _exc:  # pragma: no cover — exercised via test_encrypted_open
    _sqlcipher = None
    _sqlcipher_import_error: ImportError | None = _exc
else:
    _sqlcipher_import_error = None


# Unified DB-error classes for SQLCipher serving connections and the narrow
# stdlib sqlite probes used to prove that encrypted artifacts are unreadable
# without a key. This is an exception boundary, not a plaintext serving path:
# SQLCipher's hierarchy does NOT subclass stdlib sqlite3.Error.
DB_ERRORS: tuple[type[BaseException], ...] = (
    (sqlite3.Error, _sqlcipher.Error) if _sqlcipher is not None else (sqlite3.Error,)
)
DB_OPERATIONAL_ERRORS: tuple[type[BaseException], ...] = (
    (sqlite3.OperationalError, _sqlcipher.OperationalError)
    if _sqlcipher is not None
    else (sqlite3.OperationalError,)
)
# A failure of the database itself (corrupt, malformed, not a database), as
# distinct from a missing key or driver, which raise EncryptedDbUnavailable.
DB_DATABASE_ERRORS: tuple[type[BaseException], ...] = (
    (sqlite3.DatabaseError, _sqlcipher.DatabaseError)
    if _sqlcipher is not None
    else (sqlite3.DatabaseError,)
)

_READ_BUSY_WAIT_SEC = .1
# At capacity the bundled driver evicts the newest once-used statement on a miss.
# Leave room for recurring queries after schema setup. A rotation that outgrows
# the cache can still evict each new statement before its next execution.
_STATEMENT_CACHE_SIZE = 256
# The stop each connection carries in the current scope, by connection identity.
_PROGRESS: ContextVar[Mapping[int, Callable[[], int]] | None] = ContextVar('sql_read_progress', default=None)


@contextmanager
def sql_read_budget(connections, *, until: float | None = None):
    """Interrupt leased statements at the enclosing read's cooperative stop.

    Scopes nest: an inner scope on a connection also runs the outer scope's
    stop, and leaving it puts the outer stop back rather than removing it.
    """
    budget = current_read_budget()
    if budget is None:
        yield
        return
    leased = tuple(dict.fromkeys(conn for conn in connections if conn is not None))
    enclosing = _PROGRESS.get() or {}
    installed = dict(enclosing)
    waits = []
    stopped = None
    token = None

    def check():
        budget.check()
        if until is not None and time.monotonic() >= until:
            raise TimeoutError('the database observation deadline expired')

    def progress_after(outer):
        def progress():
            nonlocal stopped
            try:
                check()
            except BaseException as exc:  # noqa: BLE001 -- SQLite must interrupt before the original stop can escape
                stopped = exc
                return 1
            return outer() if outer is not None else 0
        return progress

    try:
        check()
        for conn in leased:
            previous = int(conn.execute('PRAGMA busy_timeout').fetchone()[0])
            remaining = budget.remaining()
            if until is not None:
                remaining = min(remaining, max(0.0, until - time.monotonic()))
            # SQLite's busy handler does not call the progress hook. Keep
            # even a reused handle's native wait short after other work has
            # spent part of this scope's remaining time.
            wait = min(previous, int(_READ_BUSY_WAIT_SEC * 1000), max(1, math.ceil(remaining * 1000)))
            conn.execute(f'PRAGMA busy_timeout={wait}')
            waits.append((conn, previous))
            installed[id(conn)] = progress_after(enclosing.get(id(conn)))
            conn.set_progress_handler(installed[id(conn)], 1_000)
        token = _PROGRESS.set(installed)
        yield
    except BaseException as exc:  # noqa: BLE001 -- preserve the stop even if a database adapter wrapped interruption
        if stopped is not None:
            raise stopped from exc
        if is_database_interruption(exc):
            check()
        raise
    finally:
        if token is not None:
            _PROGRESS.reset(token)
        for conn in leased:
            outer = enclosing.get(id(conn))
            if outer is None:
                conn.set_progress_handler(None, 0)
            else:
                conn.set_progress_handler(outer, 1_000)
        for conn, previous in waits:
            conn.execute(f'PRAGMA busy_timeout={previous}')


class EncryptedDbUnavailable(RuntimeError):
    """Raised when an encrypted database cannot be opened or verified.

    Covers the operator-actionable F-encstore-* failure modes
    (page-checksum mismatch, wrong key, missing driver, corrupt header).
    The message is intended to surface in `daecore doctor` and CLI errors;
    keep it operator-readable.
    """


def require_storage_driver() -> None:
    """Raise :class:`EncryptedDbUnavailable` when this runtime lacks its storage driver.

    The driver ships in the compiled core, so its absence is a damaged runtime,
    which `daecore update` rebuilds; no store or key is at fault.
    """
    if _sqlcipher is None:
        raise EncryptedDbUnavailable(
            'this Daecore runtime is missing its storage driver, so it cannot open encrypted '
            'storage; run `daecore update` to repair the runtime (the import failed: '
            f'{exception_text.reason(_sqlcipher_import_error)}).'
        )


def format_key_pragma(key: bytes) -> str:
    """Format a raw key into the SQLCipher ``PRAGMA key`` string.

    SQLCipher accepts a hex-string with the ``x'...'`` literal prefix so
    no key-derivation runs on driver-side. The 32-byte input length matches
    SQLCipher's 256-bit AES-CBC key contract.
    """
    if not isinstance(key, bytes | bytearray):
        raise TypeError(
            f'encryption key must be bytes-like; got {type(key).__name__}'
        )
    if len(key) != 32:
        raise ValueError(
            f'encryption key must be exactly 32 bytes; got {len(key)} bytes'
        )
    return "x'" + bytes(key).hex() + "'"


def is_database_interruption(exc: BaseException) -> bool:
    """Contention or cancellation does not establish database corruption, even once wrapped."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff in {
            sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT,
        }:
            return True
        exc = exc.__cause__
    return False


def _apply_pragma_chain(
    conn: Any,
    key: bytes,
    *,
    writable: bool = True,
    durability: str = 'normal',
    before_write: Callable[[Any], None] | None = None,
    checkpoint_pages: int = 1000,
) -> None:
    """Apply the standard PRAGMA chain to an open connection.

    Key pragma MUST run first — any other statement against an encrypted
    database before ``PRAGMA key`` raises ``file is not a database``.
    In writable mode a wrong key can surface when ``journal_mode`` first
    touches a page. Recovery mode defers that page read to
    :func:`_verify_key_works`. Driver errors raised here are wrapped so callers
    see :class:`EncryptedDbUnavailable` uniformly.
    """
    key_pragma = format_key_pragma(key)
    try:
        conn.execute(f'PRAGMA key = "{key_pragma}"')
        conn.execute('PRAGMA cipher_compatibility = 4')
        if writable:
            if before_write is not None:
                from daecore.sqlite_identity import read_snapshot

                conn.execute('PRAGMA query_only=ON')
                with read_snapshot(conn):
                    before_write(conn)
                conn.execute('PRAGMA query_only=OFF')
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute(
                'PRAGMA synchronous=FULL'
                if durability == 'full'
                else 'PRAGMA synchronous=NORMAL'
            )
            conn.execute(f'PRAGMA wal_autocheckpoint={checkpoint_pages}')
        else:
            conn.execute('PRAGMA query_only=ON')
    except _sqlcipher.DatabaseError as exc:
        if is_database_interruption(exc):
            raise
        raise EncryptedDbUnavailable(
            f'PRAGMA chain failed after PRAGMA key — the supplied key '
            f'is likely wrong for this database, or the file is not a '
            f'SQLCipher store ({exc}).'
        ) from exc


def _verify_key_works(conn: Any) -> None:
    """Probe the key by issuing a cheap SELECT against sqlite_master.

    A wrong-key open succeeds at the ``connect()`` boundary; the actual
    cryptographic check happens on first page-read. Surface the failure
    as :class:`EncryptedDbUnavailable` so callers see the same exception
    type for both "missing driver" and "wrong key" paths.
    """
    try:
        conn.execute('SELECT count(*) FROM sqlite_master').fetchone()
    except _sqlcipher.DatabaseError as exc:
        if is_database_interruption(exc):
            raise
        raise EncryptedDbUnavailable(
            f'encrypted database open succeeded but key verification failed '
            f'({exc}). The provided key is incorrect, or the file is corrupted '
            f'or not a SQLCipher database.'
        ) from exc


def store_home_for_db(path: Path) -> Path:
    """Derive the guarded home from a database path.

    Canonical ``<home>/projects/<project>/store.enc`` paths guard ``<home>``.
    Other encrypted database paths guard their immediate parent directory.
    """
    if path.name == 'store.enc' and path.parent.parent.name == 'projects':
        return path.parent.parent.parent
    return path.parent


def open_encrypted_db(
    path: Path,
    key: bytes,
    *,
    mode: str = 'active',
    durability: str = 'normal',
    connection_factory_builder: Callable[[type, type], type] | None = None,
    before_write: Callable[[Any], None] | None = None,
    deadline: float | None = None,
) -> Any:
    """Open a SQLCipher database at ``path`` with the given key and access mode.

    ``active`` mode creates the parent when needed, enforces filesystem safety,
    and configures the standard writable WAL PRAGMA chain. ``recovery-ro``
    bypasses the active-use guard, never creates a path, opens via SQLite's
    read-only URI mode, and enables ``query_only`` without changing the journal.
    ``snapshot-ro`` additionally avoids creating SQLite sidecars. Its caller
    must hold a frozen snapshot; a non-empty WAL is refused, never ignored.

    ``before_write`` admits an authoritative schema without changing it. For
    an existing file it first runs on a read-only handle, preserving rejected
    files even when SQLite would need journal recovery. It runs again on the
    writer before WAL setup, so a replacement between opens is checked too.

    ``connection_factory_builder`` receives the driver's connection and cursor
    classes and returns the connection class to open with, for a caller that
    extends the connection without reaching the driver itself.

    ``deadline`` is an absolute monotonic SQL deadline, installed before any
    page access and retained for subsequent queries. Readers wait at most
    100 ms or the remaining budget; bounded writers never wait on SQL locks
    and leave checkpoints to their maintenance owner. It does not preempt
    filesystem/key-provider calls or close-time checkpoints. An owner needing
    bounded close keeps a read-only handle open until its writer has closed.

    Raises :class:`EncryptedDbUnavailable` when the driver is missing,
    the parent directory is unwritable, the key has the wrong length, or
    the supplied key cannot decrypt an existing database file.
    """
    require_storage_driver()
    connection_factory = (
        connection_factory_builder(_sqlcipher.Connection, _sqlcipher.Cursor)
        if connection_factory_builder is not None
        else None
    )
    path = Path(path)
    if mode not in {'active', 'recovery-ro', 'snapshot-ro'}:
        raise ValueError(
            f"encrypted database mode must be 'active', 'recovery-ro', or 'snapshot-ro'; got {mode!r}"
        )
    if durability not in {'normal', 'full'}:
        raise ValueError(
            "encrypted database durability must be 'normal' or 'full'; "
            f'got {durability!r}'
        )

    writable = mode == 'active'
    inherited_deadline = False
    budget = current_read_budget() if not writable else None
    if budget is not None:
        budget.check()
        stop = time.monotonic() + budget.remaining()
        inherited_deadline = deadline is None
        deadline = stop if deadline is None else min(deadline, stop)
    if before_write is not None and not writable:
        raise ValueError('before_write requires an active database opener')
    if writable and before_write is not None and file_probe.path_exists(path):
        from daecore.sqlite_identity import read_snapshot

        preview = open_encrypted_db(path, key, mode='recovery-ro', deadline=deadline)
        try:
            with read_snapshot(preview):
                before_write(preview)
        finally:
            preview.close()
    if writable:
        from daecore.storage.database.fs_probe import read_virtualization_ack
        from daecore.storage.database.fs_safety import ensure_active_store_fs

        store_home = store_home_for_db(path)
        ack_present = read_virtualization_ack() is not None
        ensure_active_store_fs(store_home, ack_present=ack_present)
        path.parent.mkdir(parents=True, exist_ok=True)
        connect_target = str(path)
        connect_kwargs = {'check_same_thread': False}
    else:
        connect_target = path.resolve().as_uri() + '?mode=ro'
        if mode == 'snapshot-ro':
            wal = Path(str(path) + '-wal')
            if file_probe.path_exists(wal) and wal.stat().st_size:
                raise EncryptedDbUnavailable('immutable snapshot has uncheckpointed WAL data')
            connect_target += '&immutable=1'
        connect_kwargs = {'check_same_thread': False, 'uri': True}
    if connection_factory is not None:
        connect_kwargs['factory'] = connection_factory
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if budget is not None:
                budget.check()
            raise TimeoutError('encrypted database deadline expired')
        connect_kwargs['timeout'] = 0 if writable else min(_READ_BUSY_WAIT_SEC, remaining)
    try:
        conn = _sqlcipher.connect(connect_target, cached_statements=_STATEMENT_CACHE_SIZE, **connect_kwargs)
    except _sqlcipher.OperationalError as exc:
        raise EncryptedDbUnavailable(
            f'cannot open encrypted database at {path}: {exc}'
        ) from exc
    # The bundled driver has its own Row class; sqlite3.Row is incompatible
    # with its cursors and raises TypeError on coercion.
    conn.row_factory = _sqlcipher.Row
    try:
        if deadline is not None:
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        _apply_pragma_chain(
            conn, key, writable=writable, durability=durability,
            before_write=before_write,
            checkpoint_pages=0 if deadline is not None else 1000,
        )
        _verify_key_works(conn)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('encrypted database deadline expired')
    except BaseException:
        conn.close()
        if budget is not None:
            budget.check()
        raise
    if inherited_deadline:
        # The opener's temporary clock must not remain on a pooled handle.
        # Its next admitted reader installs its own cooperative SQL stop.
        conn.set_progress_handler(None, 0)
    return conn


def verify_page_integrity(conn: Any) -> bool:
    """Run ``PRAGMA cipher_integrity_check`` against an open connection.

    Returns True when every page passes the per-page HMAC check, False
    on any reported mismatch. Raises :class:`EncryptedDbUnavailable` on
    driver-level failure (e.g., connection closed mid-check).

    SQLCipher's integrity check returns one row per failing page; the
    sentinel row ``('database file is undefined',)`` appears for
    in-memory databases (no on-disk pages). Treat that sentinel as a
    pass-through "not applicable" rather than a failure — only file-
    backed databases produce meaningful integrity verdicts.
    """
    require_storage_driver()
    try:
        rows = conn.execute('PRAGMA cipher_integrity_check').fetchall()
    except _sqlcipher.DatabaseError as exc:
        raise EncryptedDbUnavailable(
            f'cipher_integrity_check failed: {exc}'
        ) from exc
    # An empty result OR the in-memory sentinel both count as "no failure".
    for row in rows:
        # row is a sqlite3.Row OR tuple; coerce to text uniformly.
        value = row[0] if hasattr(row, '__getitem__') else str(row)
        if isinstance(value, str) and value.strip().lower().startswith(
            'database file is undefined'
        ):
            continue
        return False
    return True


__all__ = [
    'EncryptedDbUnavailable',
    'is_database_interruption',
    'open_encrypted_db',
    'store_home_for_db',
    'verify_page_integrity',
]
