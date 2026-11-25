"""Durable row staging and source-revision reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    complete_stage,
    corpus_membership,
    read_stage,
    verify_stage_membership,
)
from daecore.storage.index import chunk_projection, file_ledger, ingestion_reports
from daecore.storage.index.document_writers import delete_document_by_id, write_document


@dataclass(frozen=True)
class RowStageMetrics:
    staged: int
    reused: int


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def begin_row_staging(conn) -> bool:
    """Prepare a complete desired-membership walk; return false if already done.

    A fresh walk also clears the ledger rows the candidate inherited, so no file
    keeps a verdict its new passages have not earned yet.
    """
    if read_stage(conn, "rows") is not None:
        verify_stage_membership(
            conn,
            stage="rows",
            actual_item_ids=corpus_membership(conn),
            ordered_unique=True,
        )
        return False
    conn.execute("DELETE FROM build_desired_chunks")
    conn.execute("DELETE FROM build_desired_chunk_parents")
    conn.execute("DELETE FROM build_desired_documents")
    file_ledger.clear_all(conn)
    conn.commit()
    return True


def stage_chunk_batch(
    conn,
    chunks,
    *,
    now_epoch: int,
    checkpoint_cadence=None,
    ingestion_entries=(),
    overflow_parents=(),
    documents=(),
    ledger_rows=(),
) -> RowStageMetrics:
    """Stage one bounded chunk batch with its desired-membership evidence.

    ``documents`` are the source documents of the files whose first passages
    this batch holds, and ``ledger_rows`` the rows of files this batch finishes
    or that store no passages; they commit in the same transaction.
    """
    unique: dict[str, dict] = {}
    for chunk in chunks:
        chunk_id = chunk_projection.resolve_chunk_id(chunk)
        unique.setdefault(chunk_id, chunk)
    unique_parents: dict[str, dict] = {}
    for parent in overflow_parents:
        parent_id = str(parent.get("id") or parent.get("parent_id") or "")
        if not parent_id:
            raise ValueError("overflow parent requires a stable parent id")
        unique_parents.setdefault(parent_id, parent)
    if not unique and not unique_parents:
        if ingestion_entries or documents or ledger_rows:
            raise ValueError(
                "ingestion-only writes require stage_ingestion_entry_batch"
            )
        return RowStageMetrics(staged=0, reused=0)

    staged = 0
    reused = 0
    from daecore.storage.index.payloads import payloads

    payloads(conn).prepare_texts(chunk['content'] for chunk in unique.values())
    conn.execute("BEGIN")
    try:
        ingestion_reports.upsert_ingestion_entries(conn, tuple(ingestion_entries))
        file_ledger.write_files(conn, ledger_rows)
        for parent_id, parent in unique_parents.items():
            desired_insert = conn.execute(
                "INSERT OR IGNORE INTO build_desired_chunk_parents(id) VALUES (?)",
                (parent_id,),
            )
            if desired_insert.rowcount:
                chunk_projection.stage_chunk_parent(
                    conn,
                    chunk=parent,
                    now_epoch=now_epoch,
                )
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
            chunk_projection.stage_chunk(
                conn, chunk=chunk, now_epoch=now_epoch,
            )
            if exists is None:
                staged += 1
        for document in documents:
            desired_insert = conn.execute(
                "INSERT OR IGNORE INTO build_desired_documents(id) VALUES (?)",
                (document.id,),
            )
            if desired_insert.rowcount:
                # Like its passages, the first source occurrence of a file owns
                # its document for this walk.
                write_document(conn, document)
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
    ledger_rows=(),
) -> None:
    """Commit a bounded evidence-only batch, with the ledger rows of files that store no passages."""

    entries = tuple(entries)
    if not entries and not ledger_rows:
        return
    conn.execute("BEGIN")
    try:
        ingestion_reports.upsert_ingestion_entries(conn, entries)
        file_ledger.write_files(conn, ledger_rows)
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
                conn.execute("DELETE FROM chunks WHERE rowid = ?", (rowid,))
            removed += len(stale)

        conn.execute(
            "DELETE FROM chunk_parents WHERE id NOT IN (SELECT id FROM build_desired_chunk_parents)"
        )
        # Mirrored note documents follow memory projection, not the corpus walk.
        for (document,) in conn.execute(
            "SELECT id FROM documents WHERE origin = 'corpus' "
            "AND id NOT IN (SELECT id FROM build_desired_documents)"
        ).fetchall():
            delete_document_by_id(conn, str(document))

        missing = conn.execute(
            "SELECT id FROM build_desired_chunks "
            "EXCEPT SELECT id FROM chunks WHERE memory_id IS NULL"
        ).fetchone()
        unexpected = conn.execute(
            "SELECT id FROM chunks WHERE memory_id IS NULL "
            "EXCEPT SELECT id FROM build_desired_chunks"
        ).fetchone()
        missing_parent = conn.execute(
            "SELECT id FROM build_desired_chunk_parents EXCEPT SELECT id FROM chunk_parents"
        ).fetchone()
        unexpected_parent = conn.execute(
            "SELECT id FROM chunk_parents EXCEPT SELECT id FROM build_desired_chunk_parents"
        ).fetchone()
        missing_document = conn.execute(
            "SELECT id FROM build_desired_documents EXCEPT SELECT id FROM documents"
        ).fetchone()
        if (
            missing is not None
            or unexpected is not None
            or missing_parent is not None
            or unexpected_parent is not None
            or missing_document is not None
        ):
            raise BuildStateIntegrityError(
                "staged corpus rows do not match the desired source membership"
            )
        complete_stage(
            conn,
            stage="rows",
            item_ids=corpus_membership(conn),
            completed_at=completed_at or _now(),
            ordered_unique=True,
        )
        conn.execute("DELETE FROM build_desired_chunks")
        conn.execute("DELETE FROM build_desired_chunk_parents")
        conn.execute("DELETE FROM build_desired_documents")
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
