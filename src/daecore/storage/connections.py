"""Connection lifecycle for the encrypted index database.

Writer and evidence-only read openers, database-error classification across
the SQLCipher driver boundary, and verified whole-index snapshot copies.
Generational resolution happens at this boundary: a logical index base
resolves through the active pointer before any file is opened.
"""
import sqlite3
from pathlib import Path


def _load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension via the package attribute.

    Resolved at call time so callers that rebind ``storage.sqlite_vec``
    (stub vs real C extension) or patch its ``load`` are honored on every
    connection this module opens.
    """
    from daecore import storage as _pkg

    _pkg.sqlite_vec.load(conn)


def open_db(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
) -> sqlite3.Connection:
    """Open a connection with sqlite-vec loaded. Caller owns lifecycle.

    `check_same_thread=False`: the MCP server holds a singleton searcher
    whose connection is reused across asyncio worker threads. Writes are
    serialized through `_rebuild_lock` upstream; reads are concurrent
    under the GIL. Default `True` raises ProgrammingError on cross-thread
    access — surfaced to clients as "thread-isolation error".

    ``encryption_key`` is an explicit 32-byte test/recovery override. When
    omitted, the installation-global index key is resolved. Plaintext index
    artifacts are refused.

    sqlite-vec loads against the SQLCipher driver's SQLite-compatible surface.

    Generational resolution: when a ``<db_path>.pointer.json`` sibling exists
    (see :mod:`daecore.storage.index_generations`), the connection opens the
    generation file the pointer names instead of ``db_path`` itself. This is
    what lets every consumer keep passing the logical ``config.index_path``
    while builds install side-by-side generations; explicit temp/generation
    paths, direct isolated databases, and SQLite's exact ``:memory:`` target
    pass through untouched.
    """
    from daecore.storage.index_generations import logical_index_base, resolve_index_path
    from daecore.storage.index_key import key_for_open

    requested_path = Path(db_path)
    in_memory = str(db_path) == ':memory:'
    logical_base = (
        requested_path if in_memory else logical_index_base(requested_path)
    )
    resolved_path = (
        requested_path
        if in_memory or requested_path != logical_base
        else resolve_index_path(logical_base)
    )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=resolved_path,
        )
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(resolved_path, encryption_key)
    conn.enable_load_extension(True)
    _load_sqlite_vec(conn)
    conn.enable_load_extension(False)
    # WAL mode persists at the database level; idempotent on re-open.
    # synchronous=NORMAL and wal_autocheckpoint are connection-scoped; safe to
    # set every open. Together these cut fsync stalls without sacrificing
    # crash-consistency: WAL+NORMAL guarantees durability after the next
    # checkpoint even if the process is killed mid-write.
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA wal_autocheckpoint=1000')
    # Writers retry briefly instead of failing with an immediate SQLITE_BUSY
    # when another writer (full rebuild vs the drainer's projection conn)
    # holds the write lock — freshness is not silently dropped under
    # momentary contention.
    conn.execute('PRAGMA busy_timeout=5000')
    return conn


def open_db_readonly(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
) -> sqlite3.Connection:
    """Open an existing index for evidence-only reads without disk mutation.

    Unlike :func:`open_db`, this boundary never creates a parent/database,
    changes journal mode, sets writer pragmas, or opens a write-capable
    connection. It is intended for planning, applicability, and diagnostic
    probes that run before operator approval. By default it refuses a
    non-empty WAL so forensic evidence cannot silently depend on unsettled
    sidecars. ``allow_wal=True`` reads SQLite's committed WAL snapshot and is
    required for any read of a generation that may be served: a running
    daemon holds a non-empty WAL almost continuously, so the default answers
    "refused" for the whole time it is up. The connection remains URI
    read-only and ``query_only`` either way.
    """
    from daecore.storage.index_generations import logical_index_base, resolve_index_path
    from daecore.storage.index_key import key_for_open

    requested_path = Path(db_path)
    logical_base = logical_index_base(requested_path)
    resolved = (
        requested_path
        if requested_path != logical_base
        else resolve_index_path(logical_base)
    ).resolve(strict=False)
    wal_path = Path(f'{resolved}-wal')
    if not allow_wal and wal_path.exists() and wal_path.stat().st_size:
        raise sqlite3.OperationalError(
            'read-only evidence probe refused an index with uncheckpointed WAL data'
        )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=resolved,
        )
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(resolved, encryption_key, mode='recovery-ro')
    try:
        conn.enable_load_extension(True)
        _load_sqlite_vec(conn)
        conn.enable_load_extension(False)
        conn.execute('PRAGMA busy_timeout=5000')
    except Exception:
        conn.close()
        raise
    return conn


def is_database_error(exc: BaseException) -> bool:
    """Return whether *exc* is a database-driver integrity/SQL failure.

    SQLCipher is a CPython fork of sqlite whose exception hierarchy is not a
    subclass of :mod:`sqlite3`.  Storage consumers that classify corrupt data
    must therefore use this boundary instead of an ``isinstance`` check
    against only ``sqlite3.DatabaseError``.  Key availability remains wrapped
    as ``EncryptedDbUnavailable`` and deliberately does not match.
    """
    if isinstance(exc, sqlite3.DatabaseError):
        return True
    try:
        from daecore.storage.encrypted import _sqlcipher
    except ImportError:
        return False
    return bool(
        _sqlcipher is not None
        and isinstance(exc, _sqlcipher.DatabaseError)
    )


def snapshot_index_copy(
    source_path: str | Path,
    target_path: str | Path,
) -> Path:
    """Create and verify a self-contained encrypted index snapshot."""
    from daecore.storage.index_key import (
        is_plaintext_sqlite,
        key_for_open,
    )

    source = Path(source_path).resolve(strict=True)
    target = Path(target_path).resolve(strict=False)
    if source == target:
        raise ValueError('index snapshot source and target must differ')
    target.parent.mkdir(parents=True, exist_ok=True)
    for residue in (
        target,
        Path(str(target) + '-wal'),
        Path(str(target) + '-shm'),
    ):
        residue.unlink(missing_ok=True)

    key = key_for_open(logical_base=source, resolved_path=source)
    from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity

    conn = open_encrypted_db(source, key)
    conn.enable_load_extension(True)
    _load_sqlite_vec(conn)
    conn.enable_load_extension(False)
    attached = False
    try:
        escaped = str(target).replace("'", "''")
        conn.execute(
            f"ATTACH DATABASE '{escaped}' AS snapshot "
            f"KEY \"x'{key.hex()}'\""
        )
        attached = True
        conn.execute("SELECT sqlcipher_export('snapshot')").fetchone()
        conn.execute('DETACH DATABASE snapshot')
        attached = False
    finally:
        if attached:
            try:
                conn.execute('DETACH DATABASE snapshot')
            except Exception:
                pass
        conn.close()
    if is_plaintext_sqlite(target):
        target.unlink(missing_ok=True)
        raise RuntimeError('encrypted index snapshot unexpectedly has a plaintext header')
    verify = open_encrypted_db(target, key, mode='recovery-ro')
    try:
        if not verify_page_integrity(verify):
            raise RuntimeError('encrypted index snapshot failed cipher integrity')
        row = verify.execute('PRAGMA quick_check').fetchone()
        if not row or str(row[0]) != 'ok':
            raise RuntimeError(
                'encrypted index snapshot failed quick_check: '
                f'{row[0] if row else "no result"}'
            )
    finally:
        verify.close()
    return target
