"""Checkpoint identity for re-embedding an unpublished index generation."""
from __future__ import annotations

import json
from pathlib import Path

from daecore import storage
from daecore.retrieval.build.state import BuildStateIntegrityError, clear_finalized_build_receipt
from daecore.storage.search_atoms import search_revision

_CHECKPOINT_KEY = 'reembed_checkpoint'


class ReembedSourceChanged(RuntimeError):
    """The serving input changed before its replacement could be published."""


def source_identity(conn, source_path: str | Path) -> dict:
    """Read the source watermark in one SQLite snapshot owned by the caller."""
    return {
        'path': str(Path(source_path).resolve()),
        'rebuild_nonce': storage.get_meta(conn, 'rebuild_nonce'),
        'search_revision': search_revision(conn),
    }


def read_source_identity(source_path: str | Path) -> dict:
    conn = storage.open_db_readonly(source_path, allow_wal=True)
    try:
        conn.execute('BEGIN')
        return source_identity(conn, source_path)
    finally:
        conn.close()


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def read_checkpoint(conn, identity: dict) -> bool | None:
    """Return ready/unfinished only for this exact operation identity."""
    raw = storage.get_meta(conn, _CHECKPOINT_KEY)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {'identity', 'ready'}
                or type(value['ready']) is not bool
                or _json(value['identity']) != _json(identity)):
            return None
        return value['ready']
    except (ValueError, TypeError):
        return None


def verify_coverage(conn) -> int:
    """Every exact text, including memory-only text, must have one vector and its sign code."""
    count = int(conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0])
    vectors = int(conn.execute('SELECT count(*) FROM vec_chunks').fetchone()[0])
    codes = int(conn.execute('SELECT count(*) FROM vec_codes').fetchone()[0])
    missing = conn.execute(
        'SELECT 1 FROM search_atoms a LEFT JOIN vec_chunks v ON v.rowid=a.atom_id '
        'LEFT JOIN vec_codes c ON c.rowid=a.atom_id '
        'WHERE v.rowid IS NULL OR c.rowid IS NULL LIMIT 1',
    ).fetchone()
    if vectors != count or codes != count or missing is not None:
        raise BuildStateIntegrityError('re-embed did not cover every search text')
    return count


def compatible_candidate(path: Path, identity: dict) -> bool:
    """Environmental read errors propagate; mismatched work is not reused."""
    from daecore.storage.chunk_projection import vector_schema_matches

    conn = storage.open_db_readonly(path, allow_wal=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='daecore_meta'").fetchone() is None:
            return False
        ready = read_checkpoint(conn, identity)
        if ready is None:
            return False
        if not vector_schema_matches(conn, identity['dimension']):
            return False
        if conn.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            return False
        if ready:
            try:
                verify_coverage(conn)
            except BuildStateIntegrityError:
                return False
        return True
    finally:
        conn.close()


def initialize(conn, identity: dict) -> None:
    """Clear inherited vectors and bind the replacement in one transaction."""
    orphan = conn.execute(
        'SELECT 1 FROM search_atoms a WHERE NOT EXISTS ('
        'SELECT 1 FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id '
        'WHERE r.atom_id=a.atom_id) LIMIT 1',
    ).fetchone()
    if orphan is not None:
        raise BuildStateIntegrityError('search text has no canonical occurrence; rebuild the index')
    conn.execute('BEGIN')
    try:
        storage.recreate_vec_chunks(conn, identity['dimension'])
        # A copied full-build receipt describes the old vectors and model.
        clear_finalized_build_receipt(conn)
        write_checkpoint(conn, identity, ready=False)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def write_checkpoint(conn, identity: dict, *, ready: bool) -> None:
    """Caller commits this with the state transition it describes."""
    storage.set_meta(conn, _CHECKPOINT_KEY, _json({'identity': identity, 'ready': ready}))
