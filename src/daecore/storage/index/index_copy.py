"""Copies of one index file and the protection of the shared payloads that each copy refers to.

A copy takes the file's bytes once its write log is folded in. While another user keeps the log in use, the copy is
made page by page instead, which takes far longer for a large index.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from pathlib import Path

from daecore import file_probe
from daecore.storage.index.exact_copy import copy_open_database, journal_may_hold_pages
from daecore.storage.index.shared_layout import path_locator

_SETTLE_SECONDS = 10.0
# Folding the log in holds writers back while it waits for readers, and a save gives up after 5 s.
_SETTLE_WAIT_MS = 1000
_LET_WRITERS_IN = 0.15


def copy_index(source: str | Path, target: str | Path) -> Path:
    """Start another index from this one, with payload protection of its own, so that either can be removed alone.

    The source may be in use. The new index is checked in full when it is published.
    """
    source, target, key = _admit(source, target)
    with ExitStack() as held:
        conn = _settled_view(held, source, key)
        if conn is not None:
            copy = partial(copy_open_database, source, target)
        else:
            conn = _view(held, source, key, mode='recovery-ro')
            copy = partial(_copy_pages, conn, target, key)
        _copy_with_protection(held, _payload_owner(held, conn, source, key), target, key, copy)
    return target


def export_index(source: str | Path, target: str | Path, *, frozen: bool = False) -> Path:
    """Copy page by page and check the result, with payload protection of its own.

    ``frozen`` is for a saved copy. Recovery compares that file's digest, so not even its journal mode may change.
    """
    from daecore.storage.index.connections import open_db_readonly

    source, target, key = _admit(source, target)
    with ExitStack() as held:
        conn = _view(held, source, key, mode='snapshot-ro' if frozen else 'recovery-ro')
        owner = _payload_owner(held, conn, source, key)
        _copy_with_protection(held, owner, target, key, partial(_copy_pages, conn, target, key))
    with closing(open_db_readonly(target, encryption_key=key, allow_wal=True)) as copied:
        _require_sound(copied)
    return target


def save_exact_copy(source: str | Path, target: str | Path) -> bool:
    """Save the index for a rollback that puts the same bytes back; False while another user keeps its log in use.

    The copy uses its original's payload protection. No payload is released as long as the copy's file exists.
    """
    source, target, key = _admit(source, target)
    with ExitStack() as held:
        conn = _settled_view(held, source, key)
        if conn is None:
            return False
        owner = _payload_owner(held, conn, source, key)
        if owner is not None:
            owner.root.protect_file(target)
        copy_open_database(source, target)
    return True


@contextmanager
def protect_exact_copy(copy: Path, original: Path, place: Path):
    """Keep an exact copy's payloads while it moves to ``place``, or while it becomes the original again.

    The copy still names its payload file as seen from the folder of ``original``.
    """
    from daecore.storage.index.key import key_for_open
    from daecore.storage.index.payloads import IndexPayloads

    key = key_for_open(logical_base=copy, resolved_path=copy)  # The original may be damaged or gone.
    with ExitStack() as held:
        # The copy is closed again before it moves: Windows renames no folder with an open file in it.
        with ExitStack() as reading:
            conn = _view(reading, copy, key, mode='snapshot-ro')
            if _is_bound(conn):
                held.enter_context(IndexPayloads(conn, original, key)).root.protect_file(place)
        yield


def _admit(source: str | Path, target: str | Path) -> tuple[Path, Path, bytes]:
    from daecore.storage.index.key import key_for_open

    source, target = Path(source).resolve(strict=True), Path(target).resolve(strict=False)
    if source == target:
        raise ValueError('index snapshot source and target must differ')
    target.parent.mkdir(parents=True, exist_ok=True)
    if any(file_probe.path_exists(Path(str(target) + suffix)) for suffix in ('', '-wal', '-shm')):
        raise FileExistsError(f'index snapshot target already exists: {target}')
    return source, target, key_for_open(logical_base=source, resolved_path=source)


def _view(held: ExitStack, path: Path, key: bytes, *, mode: str):
    """A connection that keeps reading one state of the index."""
    from daecore.storage.database import open_encrypted_db

    conn = open_encrypted_db(path, key, mode=mode)
    held.callback(_close, conn)
    _fix_state(conn)
    return conn


def _fix_state(conn) -> None:
    conn.execute('BEGIN')
    _is_bound(conn)  # BEGIN alone fixes no state; the first read does.


def _settled_view(held: ExitStack, source: Path, key: bytes):
    """Fold the write log in and keep the whole index in its one file, or None while another user prevents it.

    SQLite changes the file only when it folds the log in, and it does not do that under a view which started on an
    empty log.
    """
    from daecore.storage.database import open_encrypted_db

    with ExitStack() as opened:
        conn = _view(opened, source, key, mode='recovery-ro')
        if journal_may_hold_pages(source):
            conn.rollback()
            # Opening a writer changes the journal mode, so an index without a log never gets one here.
            with closing(open_encrypted_db(source, key)) as writer:
                if not _start_on_empty_log(conn, writer, source):
                    return None
        held.push(opened.pop_all())
    return conn


def _start_on_empty_log(conn, writer, source: Path) -> bool:
    """Empty the log, and start the view while no one can write to the log again."""
    writer.execute(f'PRAGMA busy_timeout={_SETTLE_WAIT_MS}')
    give_up = time.monotonic() + _SETTLE_SECONDS
    while time.monotonic() < give_up:
        writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        if _holds_writer_slot(writer):
            try:
                if not journal_may_hold_pages(source):
                    _fix_state(conn)
                    return True
            finally:
                writer.rollback()
        time.sleep(_LET_WRITERS_IN)
    return False


def _holds_writer_slot(writer) -> bool:
    from daecore.storage.database import DB_ERRORS, is_database_interruption

    try:
        writer.execute('BEGIN IMMEDIATE')
    except DB_ERRORS as exc:
        if not is_database_interruption(exc):
            raise
        return False
    return True


def fold_in_log(index: Path) -> None:
    """Move the write log's pages into the index file, unless another user needs the log."""
    from daecore.sqlite_space import clear_wal
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.key import key_for_open

    if journal_may_hold_pages(index):
        with closing(open_encrypted_db(index, key_for_open(logical_base=index, resolved_path=index))) as writer:
            clear_wal(writer)


def _close(conn) -> None:
    try:
        if conn.in_transaction:
            conn.rollback()
    finally:
        conn.close()


def _is_bound(conn) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone() is not None


def _payload_owner(held: ExitStack, conn, path: Path, key: bytes):
    from daecore.storage.index.payloads import IndexPayloads

    return held.enter_context(IndexPayloads(conn, path, key)) if _is_bound(conn) else None


def _copy_with_protection(held: ExitStack, owner, target: Path, key: bytes, copy: Callable[[], None]) -> None:
    """Copy an index whose payloads ``owner`` keeps, and let the copy protect them by itself."""
    binding = None
    if owner is not None:
        protection = held.enter_context(owner.catalog.create_root(target))
        binding = owner.catalog.path, protection.identity
    copy()
    if owner is not None:
        protection.share_protection(owner.root.identity)
    _settle_copy(target, key, binding)


def _copy_pages(conn, target: Path, key: bytes) -> None:
    from daecore.storage.database import open_encrypted_db

    with closing(open_encrypted_db(target, key, durability='full')) as copy:
        conn.backup(copy)


def _settle_copy(target: Path, key: bytes, binding: tuple[Path, str] | None) -> None:
    """Name the copy's own payload protection, and leave one file without a write log beside it."""
    from daecore.storage.database import open_encrypted_db

    with closing(open_encrypted_db(target, key, durability='full')) as copy:
        if binding is not None:
            catalog, root = binding
            copy.execute('UPDATE shared_payloads SET catalog=?,root=? WHERE id=1',
                         (path_locator(catalog, target.parent), root))
            copy.commit()
        if copy.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete':
            raise RuntimeError('the copied index did not settle its journal')


def require_intact_pages(path: Path) -> None:
    """Refuse a saved copy that the disk damaged since it was made."""
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.key import key_for_open

    with closing(open_encrypted_db(path, key_for_open(logical_base=path, resolved_path=path), mode='snapshot-ro')) as conn:
        _require_page_integrity(conn)


def _require_page_integrity(conn) -> None:
    from daecore.storage.database import verify_page_integrity

    if not verify_page_integrity(conn):
        raise RuntimeError('encrypted index snapshot failed cipher integrity')


def _require_sound(copied) -> None:
    _require_page_integrity(copied)
    row = copied.execute('PRAGMA quick_check').fetchone()
    if not row or str(row[0]) != 'ok':
        raise RuntimeError(f'encrypted index snapshot failed quick_check: {row[0] if row else "no result"}')
