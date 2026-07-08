"""Pre-rebuild index snapshot and restore.

Safety net for in-place index refreshes: snapshots a populated index to a
`.bak` sidecar via `VACUUM INTO` (consistent under a concurrent WAL
reader/writer) before a rebuild wipes it, and swaps the snapshot back —
clearing stale WAL/SHM sidecars — when the rebuild fails. Best-effort by
design: a snapshot failure degrades to "no safety net", never blocks the
rebuild itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import storage


def _maybe_snapshot_existing_index(db_path: str) -> Path | None:
    """Snapshot db_path to db_path.bak if the existing index has chunks.

    Returns the backup path on success, None when nothing to snapshot
    (file missing, empty, or unreadable). Best-effort: a snapshot failure
    falls back to "no safety net" rather than blocking the rebuild.

    Uses ``VACUUM INTO`` (not a file copy): it produces a fully-checkpointed,
    self-contained snapshot even when another process (a live daemon) holds the
    index open with un-checkpointed ``-wal`` frames. A plain copy of the main
    ``.db`` would lose those frames — the ``.bak`` then opens as "no such table:
    chunks", and the restore-on-failure net would swap an EMPTY index over the
    live one. VACUUM INTO reads a consistent WAL snapshot, so it is correct
    under a concurrent reader/writer. (sqlite_vec must be loaded for the schema
    replay to recreate the ``vec_chunks`` vec0 table — ``storage.open_db`` does
    that.)
    """
    import sqlite3 as _sqlite3
    p = Path(db_path)
    if not p.exists():
        return None
    try:
        ro_conn = _sqlite3.connect(
            f'file:{db_path}?mode=ro', uri=True, check_same_thread=False,
        )
        try:
            row = ro_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not row:
                return None
            count = ro_conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            if count == 0:
                return None
        finally:
            ro_conn.close()
    except _sqlite3.Error:
        return None

    backup_path = p.with_suffix(p.suffix + '.bak')
    # VACUUM INTO refuses to overwrite an existing target; clear any stale .bak.
    if backup_path.exists():
        try:
            backup_path.unlink()
        except OSError:
            pass
    try:
        snap_conn = storage.open_db(db_path)
        try:
            snap_conn.execute('VACUUM INTO ?', (str(backup_path),))
        finally:
            snap_conn.close()
    except (_sqlite3.Error, OSError) as e:
        print(
            f"  WARNING: could not snapshot {p.name} -> {backup_path.name}: {e}; "
            f"refresh will proceed without atomic safety",
            file=sys.stderr,
        )
        return None
    print(
        f"  snapshot: {p.name} -> {backup_path.name} ({count} chunks); "
        f"will restore on failure",
        file=sys.stderr,
    )
    return backup_path


def _restore_index_snapshot(db_path: str, backup_path: Path) -> None:
    """Restore db_path from backup. Caller is unwinding an exception.

    Clears the destination's stale WAL/SHM sidecars before swapping the
    snapshot in. The failed in-place rebuild had already reset the corpus and
    written into a WAL; a leftover ``-wal`` would re-attach to the restored
    snapshot on next open and surface the index as empty — the exact mechanism
    that stranded a 0-chunk live index after a hung refresh.

    On Windows the destination may be locked if the conn wasn't closed
    cleanly; in that case the .bak survives and the user is told to
    move it back manually.
    """
    import shutil
    p = Path(db_path)
    try:
        if p.exists():
            p.unlink()
        for suffix in ('-wal', '-shm'):
            try:
                Path(str(p) + suffix).unlink()
            except FileNotFoundError:
                pass
        shutil.move(str(backup_path), str(p))
    except OSError as e:
        print(
            f"  WARNING: could not restore {p.name} from {backup_path.name}: {e}; "
            f"manually move {backup_path.name} back to {p.name} when safe",
            file=sys.stderr,
        )
        return
    print(
        f"  restored: {p.name} from {backup_path.name} "
        f"(build failed; original index preserved)",
        file=sys.stderr,
    )
