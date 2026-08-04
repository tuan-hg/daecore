"""Durable row staging and source-revision reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from daecore import storage
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    complete_stage,
    read_stage,
    verify_stage_membership,
)


@dataclass(frozen=True)
class RowStageMetrics:
    staged: int
    reused: int


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _corpus_membership(conn):
    rows = conn.execute(
        "SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id"
    )
    return (str(row[0]) for row in rows)


def begin_row_staging(conn) -> bool:
    """Prepare a complete desired-membership walk; return false if already done."""
    if read_stage(conn, "rows") is not None:
        verify_stage_membership(
            conn,
            stage="rows",
            actual_item_ids=_corpus_membership(conn),
            ordered_unique=True,
        )
        return False
    conn.execute("DELETE FROM build_desired_chunks")
    conn.commit()
    return True


def stage_chunk_batch(
    conn,
    chunks,
    *,
    now_epoch: int,
    checkpoint_cadence=None,
    ingestion_entries=(),
) -> RowStageMetrics:
    """Stage one bounded chunk batch with its desired-membership evidence."""
    unique: dict[str, dict] = {}
    for chunk in chunks:
        chunk_id = storage.chunk_id(
            chunk["content"],
            chunk.get("source_path", ""),
            chunk.get("section_path"),
            workspace_id=chunk.get("workspace_id"),
        )
        unique.setdefault(chunk_id, chunk)
    if not unique:
        if ingestion_entries:
            raise ValueError(
                "ingestion-only writes require stage_ingestion_entry_batch"
            )
        return RowStageMetrics(staged=0, reused=0)

    staged = 0
    reused = 0
    conn.execute("BEGIN")
    try:
        storage.upsert_ingestion_entries(conn, tuple(ingestion_entries))
        for chunk_id, chunk in unique.items():
            desired_insert = conn.execute(
                "INSERT OR IGNORE INTO build_desired_chunks(id) VALUES (?)",
                (chunk_id,),
            )
            if desired_insert.rowcount == 0:
                # Deduplication is build-wide, not window-local. The first
                # source occurrence owns derived metadata for this walk.
                continue
            exists = conn.execute(
                "SELECT rowid FROM chunks WHERE id = ?",
                (chunk_id,),
            ).fetchone()
            if exists is not None:
                reused += 1
                # Chunk identity excludes derived metadata. Refresh the row and
                # FTS payload while retaining its already-compatible vector.
                conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid = ?",
                    (int(exists[0]),),
                )
            storage.stage_chunk(conn, chunk=chunk, now_epoch=now_epoch)
            if exists is None:
                staged += 1
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    from daecore.testing.crashpoints import crashpoint

    crashpoint("build-row-window-committed")
    if checkpoint_cadence is not None:
        checkpoint_cadence.after_batch(conn)
    return RowStageMetrics(staged=staged, reused=reused)


def stage_ingestion_entry_batch(
    conn,
    entries,
    *,
    checkpoint_cadence=None,
) -> None:
    """Commit a bounded evidence-only batch without fabricating a chunk window."""

    entries = tuple(entries)
    if not entries:
        return
    conn.execute("BEGIN")
    try:
        storage.upsert_ingestion_entries(conn, entries)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    from daecore.testing.crashpoints import crashpoint

    crashpoint("build-row-window-committed")
    if checkpoint_cadence is not None:
        checkpoint_cadence.after_batch(conn)


def finalize_row_staging(
    conn,
    *,
    completed_at: str | None = None,
    delete_batch_size: int = 512,
) -> int:
    """Delete non-members, seal exact corpus membership, and return removals."""
    if delete_batch_size < 1:
        raise ValueError("row deletion batch size must be positive")
    conn.execute("BEGIN")
    try:
        removed = 0
        while True:
            stale = conn.execute(
                "SELECT rowid FROM chunks WHERE memory_id IS NULL "
                "AND id NOT IN (SELECT id FROM build_desired_chunks) "
                "ORDER BY rowid LIMIT ?",
                (delete_batch_size,),
            ).fetchall()
            if not stale:
                break
            for row in stale:
                rowid = int(row[0])
                conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid,))
                conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (rowid,))
                conn.execute("DELETE FROM chunks WHERE rowid = ?", (rowid,))
            removed += len(stale)

        missing = conn.execute(
            "SELECT id FROM build_desired_chunks "
            "EXCEPT SELECT id FROM chunks WHERE memory_id IS NULL"
        ).fetchone()
        unexpected = conn.execute(
            "SELECT id FROM chunks WHERE memory_id IS NULL "
            "EXCEPT SELECT id FROM build_desired_chunks"
        ).fetchone()
        if missing is not None or unexpected is not None:
            raise BuildStateIntegrityError(
                "staged corpus rows do not match the desired source membership"
            )
        complete_stage(
            conn,
            stage="rows",
            item_ids=_corpus_membership(conn),
            completed_at=completed_at or _now(),
            ordered_unique=True,
        )
        conn.execute("DELETE FROM build_desired_chunks")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return removed


__all__ = [
    "RowStageMetrics",
    "begin_row_staging",
    "finalize_row_staging",
    "stage_chunk_batch",
    "stage_ingestion_entry_batch",
]
