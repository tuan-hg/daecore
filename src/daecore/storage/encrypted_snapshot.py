"""Consistent SQLCipher online snapshots of an encrypted store, and its one compact rewrite.

A pinned read transaction fixes one database snapshot; the online backup API
copies it into a separately keyed destination, which is checkpointed,
cipher-verified and compared by semantic digest before durable publication.
Backups, checkpoints, restores and the memory store share this one copy.

:func:`compact_encrypted_store` rewrites a store in place of itself, without
its empty pages, under the same replacement rules.
"""
from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._durable_file import durable_replace
from daecore.sqlite_identity import semantic_database_digest

_LOG = logging.getLogger(__name__)
# What a compact rewrite leaves free beside its copy.
_COMPACT_MARGIN_BYTES = 64 << 20


class BackupRestoreError(RuntimeError):
    """An encrypted snapshot or restore primitive could not complete safely."""


class EncryptedStoreSnapshot:
    """Pin a read view before copying it, without retaining a caller's writer lock.

    The caller must prevent store replacement for this context's lifetime.
    Checkpoint creation does so through operation admission; ordinary WAL
    writers can commit after every database in the checkpoint has been pinned.
    """

    def __init__(self, source_path: Path, key: bytes):
        self.path, self._key = Path(source_path), key
        self._connection = None

    def __enter__(self):
        from daecore.storage.database import StoreFsUnsafeError, open_encrypted_db

        if self._connection is not None:
            raise BackupRestoreError('encrypted snapshot is already open')
        if not file_probe.path_exists(self.path):
            raise BackupRestoreError(f'encrypted store not found: {self.path}')
        try:
            self._connection = open_encrypted_db(self.path, self._key, mode='recovery-ro')
            self._connection.execute('BEGIN')
            # BEGIN alone is deferred. Read a page now so every later digest
            # and online backup sees this exact snapshot, including its WAL.
            self._connection.execute('SELECT rootpage FROM sqlite_master LIMIT 1').fetchone()
        except BaseException as exc:
            self.__exit__(None, None, None)
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, StoreFsUnsafeError):
                raise BackupRestoreError(
                    'source store filesystem is unsafe; relocate with '
                    f'`daecore relocate` before backing up: {exc}'
                ) from exc
            raise BackupRestoreError(f'could not pin encrypted snapshot of {self.path}: {exc}') from exc
        return self

    def __exit__(self, *_exc):
        source, self._connection = self._connection, None
        if source is not None:
            try:
                if source.in_transaction:
                    source.rollback()
            finally:
                source.close()

    def backup_to(self, destination: Path, *, owner_home: Path | None = None,
                  on_copy: Callable[[int, int], None] | None = None) -> Path:
        if self._connection is None:
            raise BackupRestoreError('encrypted snapshot is not open')
        return _copy_encrypted_store(
            self._connection, self.path, destination, self._key, owner_home=owner_home, on_copy=on_copy,
        )


def backup_encrypted_store(
    source_path: Path,
    dest_path: Path,
    key: bytes,
    *,
    owner_home: Path | None = None,
    caller_verifies: bool = False,
    on_copy: Callable[[int, int], None] | None = None,
) -> Path:
    """Create a consistent SQLCipher online snapshot and publish it atomically.

    A source read transaction pins one database snapshot. SQLCipher's online
    backup API copies that snapshot into a separately keyed destination, so a
    writer may continue committing without a split main-file/WAL race. The
    destination is checkpointed, cipher-verified, and compared with the pinned
    source using a full user-table semantic digest before durable publication.
    Ciphertext bytes are not expected to match because the destination has its
    own page encryption state.

    A caller whose destination is private, and that proves all of this on it
    before anything relies on it, passes ``caller_verifies`` to skip both reads.
    During the page copy, ``on_copy`` receives bytes copied and the pinned database's total bytes.

    Raises :class:`BackupRestoreError` if the source does not exist, the online
    snapshot/checkpoint fails, or the destination fails integrity or semantic
    verification.
    """
    source_path = Path(source_path)
    if not file_probe.path_exists(source_path):
        raise BackupRestoreError(f'encrypted store not found: {source_path}')
    return _copy_encrypted_store(None, source_path, dest_path, key, owner_home=owner_home,
                                 caller_verifies=caller_verifies, on_copy=on_copy)


def _verify_snapshot(partial_path: Path, key: bytes, source_digest: str) -> None:
    """Check both physical cipher integrity and logical snapshot equivalence."""
    from daecore.storage.database import open_encrypted_db, verify_page_integrity

    try:
        conn_verify = open_encrypted_db(partial_path, key, mode='recovery-ro')
        try:
            if not verify_page_integrity(conn_verify):
                raise BackupRestoreError(
                    f'cipher_integrity_check failed on backup at {partial_path}'
                )
            destination_digest = semantic_database_digest(conn_verify)
            if destination_digest != source_digest:
                raise BackupRestoreError(
                    'backup semantic digest differs from the pinned source snapshot'
                )
        finally:
            conn_verify.close()
    except BackupRestoreError:
        raise
    except Exception as exc:
        raise BackupRestoreError(
            f'post-backup integrity verification failed for {partial_path}: {exc}'
        ) from exc


def _require_no_wal(path: Path) -> None:
    """Replacing a database while an older WAL can still replay is unsafe; its last user must close it first."""
    wal = Path(str(path) + '-wal')
    if file_probe.path_exists(wal) and wal.stat().st_size:
        raise BackupRestoreError('snapshot destination has a WAL; close and checkpoint it first')


def _checkpoint(connection) -> None:
    """Move every committed page into the database file, or refuse."""
    checkpoint = connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
    if checkpoint is None or len(checkpoint) < 3:
        raise BackupRestoreError('the WAL checkpoint returned no completion verdict')
    busy, log_frames, checkpointed = (int(value) for value in checkpoint[:3])
    if busy or (log_frames >= 0 and checkpointed < log_frames):
        raise BackupRestoreError(
            'the WAL checkpoint did not complete: '
            f'busy={busy}, log={log_frames}, checkpointed={checkpointed}'
        )


def _publish(partial_path: Path, dest_path: Path) -> None:
    """Move a verified, self-contained copy into place; no independently copied WAL goes with it."""
    try:
        durable_replace(partial_path, dest_path)
    except OSError as exc:
        raise BackupRestoreError(
            f'backup publication to {dest_path} could not confirm durability; '
            f'the destination may already contain the verified snapshot: {exc}'
        ) from exc
    for sidecar in (Path(str(path) + suffix) for path in (dest_path, partial_path) for suffix in ('-wal', '-shm')):
        try:
            sidecar.unlink(missing_ok=True)
        except OSError as exc:
            # The verified main database is already published. A transient
            # scanner/AV lock on cleanup is not an atomic-publication failure;
            # later opens/checkpoints can retire the inert sidecar.
            _LOG.warning(
                "encrypted backup published but sidecar cleanup failed for %s: %s",
                sidecar,
                exception_text.type_name(exc),
            )


def _hold_alone(connection) -> None:
    """Merge the write log into the file, and keep every other process out until this connection closes.

    SQLite leaves write-ahead logging only for a connection that shares the file with nobody, so this also
    proves that no other connection is open, not even an idle one. Elsewhere than on Windows, such a reader
    would go on reading the replaced file.
    """
    from daecore.storage.database import is_database_interruption

    try:
        alone = connection.execute('PRAGMA journal_mode=DELETE').fetchone()[0] == 'delete'
        connection.execute('PRAGMA locking_mode=EXCLUSIVE')
        connection.execute('BEGIN EXCLUSIVE')
        connection.execute('COMMIT')
    except Exception as exc:
        if not is_database_interruption(exc):
            raise
        alone = False
    if not alone:
        raise BackupRestoreError('another process has the store open')


def _require_same_contents(source, copy) -> None:
    """Refuse a copy whose schema or rows differ, in value, order or row number."""
    def read(connection, sql):
        cursor = connection.cursor()
        cursor.row_factory = None
        return cursor.execute(sql)

    def require(sql, what):
        if any(one != other for one, other in zip_longest(read(source, sql), read(copy, sql))):
            raise BackupRestoreError(f'the compact copy holds a different {what}')

    require('SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name', 'schema')
    # A virtual table's rows are in its shadow tables. Every other table is read in its own key order.
    for name, without_rowid in read(source, "SELECT name,wr FROM pragma_table_list WHERE schema='main' "
                                            "AND type IN ('table','shadow') AND name<>'sqlite_schema'").fetchall():
        quoted = '"' + name.replace('"', '""') + '"'
        require(f"SELECT {'' if without_rowid else 'rowid,'}* FROM {quoted} NOT INDEXED", f'{name} table')


def compact_encrypted_store(path: Path, key: bytes, *, owner_home: Path,
                            validate: Callable[[Any], None]) -> tuple[int, int]:
    """Rewrite a store without its empty pages, in the layout that returns later ones in small steps.

    Returns the file's size in bytes before and after. The caller has closed its own connections and keeps
    every writer out until this returns; a connection anyone else has open refuses the rewrite. The copy
    replaces the store only once every table holds the same rows under the same row numbers, which a word index
    finds its text by, and ``validate`` accepts it. A failure raises :class:`BackupRestoreError` and leaves a
    whole store: the one that was there, or its verified copy.
    """
    from daecore.disk_capacity import free_bytes
    from daecore.operation_files import WorkArea
    from daecore.sqlite_space import observe_pages
    from daecore.storage.database import open_encrypted_db
    from daecore.testing.crashpoints import crashpoint

    path = Path(path)
    try:
        with contextlib.closing(open_encrypted_db(path, key, mode='recovery-ro')) as source:
            needed = observe_pages(source).live_bytes + _COMPACT_MARGIN_BYTES
        if free_bytes(path.parent) < needed:
            raise BackupRestoreError('the disk has no room for a compact copy of the store')
        area = WorkArea.for_publication(owner_home, path)
        with area.allocate('encrypted-snapshot', reason='unpublished compact store') as work:
            work.payload.mkdir()
            partial = work.payload / 'snapshot.enc'
            with contextlib.closing(open_encrypted_db(path, key, durability='full')) as source:
                _hold_alone(source)
                source.execute('PRAGMA auto_vacuum=INCREMENTAL')
                source.execute('VACUUM INTO ?', (str(partial),))
                with contextlib.closing(open_encrypted_db(partial, key, durability='full')) as copy:
                    if observe_pages(copy).auto_vacuum != 2:
                        raise BackupRestoreError('the compact copy cannot return its empty pages later')
                    _require_same_contents(source, copy)
                    validate(copy)
                    _checkpoint(copy)
            _require_no_wal(path)
            with partial.open('r+b') as written:
                os.fsync(written.fileno())
            before, after = path.stat().st_size, partial.stat().st_size
            crashpoint('store-compact-copy-verified')
            _publish(partial, path)
            crashpoint('store-compact-copy-published')
            return before, after
    except BackupRestoreError:
        raise
    except Exception as exc:
        raise BackupRestoreError(f'the store could not be compacted: {exc}') from exc


def _copy_encrypted_store(source, source_path: Path, dest_path: Path, key: bytes,
                          *, owner_home: Path | None, caller_verifies: bool = False,
                          on_copy: Callable[[int, int], None] | None = None) -> Path:
    from daecore.storage.database import open_encrypted_db

    dest_path = Path(dest_path)

    from daecore._atomic_file import publication_area
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files import WorkArea, WorkError

    if source_path.resolve() == dest_path.resolve() or (
        file_probe.path_exists(dest_path) and source_path.samefile(dest_path)
    ):
        raise BackupRestoreError('the snapshot destination is the source database')
    _require_no_wal(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        area = (WorkArea.for_publication(owner_home, dest_path)
                if owner_home is not None else publication_area(dest_path))
        with area.allocate('encrypted-snapshot', reason='unpublished encrypted snapshot') as work, contextlib.ExitStack() as readers:
            work.payload.mkdir()
            partial_path = work.payload / 'snapshot.enc'
            source_digest: str | None = None
            try:
                if source is None:
                    source = readers.enter_context(EncryptedStoreSnapshot(source_path, key))._connection
                if not caller_verifies:
                    source_digest = semantic_database_digest(source)
                destination = open_encrypted_db(
                    partial_path,
                    key,
                    durability='full',
                )
                try:
                    if on_copy is None:
                        source.backup(destination)
                    else:
                        page_size = int(source.execute('PRAGMA page_size').fetchone()[0])
                        pages = int(source.execute('PRAGMA page_count').fetchone()[0])
                        on_copy(0, pages * page_size)

                        def copied(_status, remaining, total):
                            if total > 0:
                                on_copy((total - remaining) * page_size, total * page_size)

                        source.backup(destination, pages=256, progress=copied)
                    _checkpoint(destination)
                finally:
                    destination.close()
            except BackupRestoreError:
                raise
            except Exception as exc:
                raise BackupRestoreError(
                    f'online SQLCipher snapshot of {source_path} failed: {exc}'
                ) from exc

            if source_digest is not None:
                _verify_snapshot(partial_path, key, source_digest)

            _publish(partial_path, dest_path)
            return dest_path
    except (OSError, WorkError, LockHeldError) as exc:
        raise BackupRestoreError(f'encrypted snapshot work could not be acquired: {exc}') from exc
