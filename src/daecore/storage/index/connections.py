"""Connection lifecycle for the encrypted index database.

Writer and evidence-only read openers, database-error classification across
the SQLCipher driver boundary, and verified whole-index snapshot copies.
Generational resolution happens at this boundary: a logical index base
resolves through the active pointer before any file is opened.
"""
import sqlite3
import time
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path

from daecore import file_probe
from daecore.request_deadline import current_read_budget
from daecore.stage_timings import stage


def _check_vector_storage(conn) -> None:
    """Refuse unsupported storage before SQLite tries to load a removed extension."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name='vec_chunks'").fetchone()
    if row and row[0] and 'VIRTUAL TABLE' in ' '.join(row[0].upper().split()):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index uses unsupported virtual-vector storage. '
                                  'Run `daecore refresh --all` to rebuild; all passages will be re-embedded.')


def open_db(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
) -> sqlite3.Connection:
    """Open an encrypted index writer. Caller owns lifecycle.

    The encrypted opener configures WAL and NORMAL durability. Connections
    can move between threads; callers serialize writer access. Retrieval
    acquires separate read connections for concurrent snapshots.

    ``encryption_key`` is an explicit 32-byte test/recovery override. When
    omitted, the installation-global index key is resolved. Plaintext index
    artifacts are refused.

    Generational resolution: when a ``<db_path>.pointer.json`` sibling exists
    (see :mod:`daecore.storage.index.pointer`), the connection opens the
    generation file the pointer names instead of ``db_path`` itself. This is
    what lets every consumer keep passing the logical ``config.index_path``
    while builds install side-by-side generations; explicit temp/generation
    paths and direct isolated databases pass through untouched. Retrieval
    storage requires a file-backed descriptor for durable payload ownership.
    """
    from daecore.storage.index.key import key_for_open
    from daecore.storage.index.pointer import logical_index_base, resolve_index_path

    if str(db_path) == ':memory:':
        raise ValueError('retrieval storage requires a file-backed index descriptor')
    requested_path = Path(db_path)
    logical_base = logical_index_base(requested_path)
    resolved_path = (
        requested_path
        if requested_path != logical_base
        else resolve_index_path(logical_base)
    )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=resolved_path,
        )
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.lexical import connection_factory

    conn = open_encrypted_db(resolved_path, encryption_key,
                             connection_factory_builder=connection_factory)
    try:
        conn.execute('PRAGMA foreign_keys=ON')
        if conn.execute('PRAGMA foreign_keys').fetchone()[0] != 1:
            raise RuntimeError('search-index foreign-key enforcement is unavailable')
        _check_vector_storage(conn)
        with stage('bind_payloads'):
            conn.bind_payloads(resolved_path, encryption_key)
        # Writers retry briefly instead of failing with an immediate SQLITE_BUSY
        # when another writer (full rebuild vs the drainer's projection conn)
        # holds the write lock — freshness is not silently dropped under
        # momentary contention.
        conn.execute('PRAGMA busy_timeout=5000')
    except BaseException:
        conn.close()
        raise
    return conn


def open_db_readonly(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
    metadata_only: bool = False,
    require_current_schema: bool = False,
    deadline: float | None = None,
) -> sqlite3.Connection:
    """Open an existing index for evidence-only reads without database mutation.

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
    SQLite may materialize an empty WAL and shared-memory coordination file;
    this never grants a database write or provisions an application authority.
    ``deadline`` governs the descriptor connection. Bounded metadata observers
    use ``metadata_only=True`` to avoid opening the separate payload catalog.
    A reader that interprets the served layout passes
    ``require_current_schema=True`` and gets ``SchemaMismatchError`` for a
    generation another layout version wrote, as between an update and the
    rebuild it schedules. Diagnostics and rebuild planning read any version.
    """
    from daecore.storage.index.key import key_for_open
    from daecore.storage.index.pointer import logical_index_base, resolve_index_path

    budget = current_read_budget()
    key_deadline = deadline
    if budget is not None:
        budget.check()
        stop = time.monotonic() + budget.remaining()
        key_deadline = stop if deadline is None else min(deadline, stop)
    requested_path = Path(db_path)
    logical_base = logical_index_base(requested_path)
    resolved = (
        requested_path
        if requested_path != logical_base
        else resolve_index_path(logical_base)
    ).resolve(strict=False)
    wal_path = Path(f'{resolved}-wal')
    if not allow_wal and file_probe.path_exists(wal_path) and wal_path.stat().st_size:
        raise sqlite3.OperationalError(
            'read-only evidence probe refused an index with uncheckpointed WAL data'
        )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=resolved,
            deadline=key_deadline,
        )
    from daecore.storage.database import open_encrypted_db, sql_read_budget
    from daecore.storage.index.lexical import connection_factory

    conn = open_encrypted_db(resolved, encryption_key, mode='recovery-ro',
                             connection_factory_builder=connection_factory, deadline=deadline)
    try:
        if deadline is None and budget is None:
            conn.execute('PRAGMA busy_timeout=5000')
        # Explicit observer deadlines stay installed on the returned handle;
        # ordinary pooled readers use the current request while admitting it.
        with sql_read_budget((conn,)) if deadline is None else nullcontext():
            if require_current_schema:
                from daecore.storage.index.errors import SchemaMismatchError
                from daecore.storage.index.schema import schema_version_fault

                fault = schema_version_fault(conn)
                if fault is not None:
                    raise SchemaMismatchError(fault)
            if not metadata_only:
                conn.bind_payloads(resolved, encryption_key, readonly=True)
    except BaseException:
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
    from daecore.storage.database import DB_DATABASE_ERRORS

    return isinstance(exc, DB_DATABASE_ERRORS)


def snapshot_index_copy(
    source_path: str | Path,
    target_path: str | Path,
    *,
    source_snapshot: bool = False,
) -> Path:
    """Copy encrypted metadata and independently protect its payloads.

    ``source_snapshot`` is for a frozen rollback descriptor held by its owner.
    Live sources retain WAL-aware snapshot reads.
    """
    from daecore.storage.index.key import (
        is_plaintext_sqlite,
        key_for_open,
    )

    source = Path(source_path).resolve(strict=True)
    target = Path(target_path).resolve(strict=False)
    if source == target:
        raise ValueError('index snapshot source and target must differ')
    target.parent.mkdir(parents=True, exist_ok=True)
    if any(file_probe.path_exists(p) for p in (target, Path(str(target) + '-wal'), Path(str(target) + '-shm'))):
        raise FileExistsError(f'index snapshot target already exists: {target}')

    key = key_for_open(logical_base=source, resolved_path=source)
    from daecore.storage.database import open_encrypted_db, verify_page_integrity

    # A saved rollback descriptor is immutable evidence. Even changing its
    # journal mode would invalidate the recovery plan's snapshot digest.
    conn = open_encrypted_db(source, key, mode='snapshot-ro' if source_snapshot else 'recovery-ro')
    ownership = ExitStack()
    try:
        # The first SELECT pins one read view for the binding, backup and
        # retained references. BEGIN alone does not pin SQLite's snapshot.
        conn.execute('BEGIN')
        owner = None
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone():
            from daecore.storage.index.payloads import IndexPayloads

            owner = ownership.enter_context(IndexPayloads(conn, source, key))
        with closing(open_encrypted_db(target, key, durability='full')) as destination:
            conn.backup(destination)
            if owner is not None:
                from daecore.storage.index.payloads import reference_batches
                from daecore.storage.index.shared_objects import path_locator

                catalog = owner.catalog
                protection = ownership.enter_context(catalog.create_root(target))
                for references in reference_batches(conn):
                    protection.link(references)
                destination.execute('UPDATE shared_payloads SET catalog=?,root=? WHERE id=1',
                                    (path_locator(catalog.path, target.parent), protection.identity))
            destination.commit()
            # Publish one settled metadata file, as sqlcipher_export did.
            # Ordinary later inspection must not create mutable WAL sidecars
            # inside the retained snapshot tree.
            if destination.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete':
                raise RuntimeError('encrypted index snapshot did not settle its journal')
    finally:
        try:
            if conn.in_transaction:
                conn.rollback()
        finally:
            try:
                ownership.close()
            finally:
                conn.close()
    if is_plaintext_sqlite(target):
        target.unlink(missing_ok=True)
        raise RuntimeError('encrypted index snapshot unexpectedly has a plaintext header')
    verify = open_db_readonly(target, encryption_key=key, allow_wal=True)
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
