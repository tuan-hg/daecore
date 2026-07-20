"""Bounded, transactional vector stages for an unserved index candidate."""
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
class VectorStageMetrics:
    embedded: int = 0
    reused: int = 0
    bytes_copied: int = 0


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def reuse_serving_vectors(
    candidate,
    serving,
    *,
    batch_size: int = 512,
    checkpoint_cadence=None,
) -> VectorStageMetrics:
    """Copy compatible serving vectors into the candidate as packed bytes."""
    if batch_size < 1:
        raise ValueError("vector-copy batch size must be positive")
    copied = 0
    bytes_copied = 0
    last_rowid = 0
    while True:
        pending = candidate.execute(
            "SELECT chunks.rowid, chunks.id FROM chunks "
            "LEFT JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            "WHERE chunks.rowid > ? AND vec_chunks.rowid IS NULL "
            "AND chunks.memory_id IS NULL "
            "ORDER BY chunks.rowid LIMIT ?",
            (last_rowid, batch_size),
        ).fetchall()
        if not pending:
            break
        last_rowid = int(pending[-1][0])
        ids = [str(row[1]) for row in pending]
        placeholders = ",".join("?" for _ in ids)
        serving_rows = serving.execute(
            "SELECT chunks.id, vec_chunks.embedding FROM chunks "
            "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            f"WHERE chunks.id IN ({placeholders})",
            ids,
        ).fetchall()
        packed_by_id = {str(row[0]): bytes(row[1]) for row in serving_rows}
        inserts = [
            (int(row[0]), packed_by_id[str(row[1])])
            for row in pending
            if str(row[1]) in packed_by_id
        ]
        if not inserts:
            continue
        candidate.execute("BEGIN")
        try:
            storage.insert_vector_batch(candidate, inserts)
            candidate.commit()
        except BaseException:
            candidate.rollback()
            raise
        if checkpoint_cadence is not None:
            checkpoint_cadence.after_batch(candidate)
        copied += len(inserts)
        bytes_copied += sum(len(packed) for _, packed in inserts)
    return VectorStageMetrics(reused=copied, bytes_copied=bytes_copied)


def _vector_membership(conn):
    rows = conn.execute(
        "SELECT chunks.id FROM chunks "
        "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
        "WHERE chunks.memory_id IS NULL "
        "ORDER BY chunks.id"
    )
    return (str(row[0]) for row in rows)


_MISSING_VECTOR_ORDER_TABLE = "build_missing_vector_order"


def _prepare_missing_vector_order(candidate) -> int:
    """Materialize a compact, connection-local order for pending vectors.

    Keeping the original ordered SELECT cursor open across model inference would
    pin a read statement while each batch commits. SQLite then refuses the WAL
    checkpoint used to bound repeated work. A TEMP table preserves longest-first
    ordering without retaining chunk text or publishing build-only state.
    """
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")
    candidate.execute(
        f"CREATE TEMP TABLE {_MISSING_VECTOR_ORDER_TABLE} ("
        "sequence INTEGER PRIMARY KEY, "
        "chunk_rowid INTEGER NOT NULL UNIQUE, "
        "chunk_id TEXT NOT NULL, "
        "content_length INTEGER NOT NULL)"
    )
    candidate.execute(
        f"INSERT INTO {_MISSING_VECTOR_ORDER_TABLE} "
        "(chunk_rowid, chunk_id, content_length) "
        "SELECT chunks.rowid, chunks.id, length(chunks.content) "
        "FROM chunks LEFT JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
        "WHERE vec_chunks.rowid IS NULL AND chunks.memory_id IS NULL "
        "ORDER BY length(chunks.content) DESC, chunks.rowid"
    )
    candidate.commit()
    return int(
        candidate.execute(
            f"SELECT COUNT(*) FROM temp.{_MISSING_VECTOR_ORDER_TABLE}"
        ).fetchone()[0]
    )


def _ordered_missing_vectors(
    candidate,
    *,
    after_sequence: int,
    limit: int,
):
    """Return one closed, bounded page from the pending-vector order."""
    if limit < 1:
        raise ValueError("missing-vector page size must be positive")
    rows = candidate.execute(
        f"SELECT sequence, chunk_rowid, chunk_id, content_length "
        f"FROM temp.{_MISSING_VECTOR_ORDER_TABLE} "
        "WHERE sequence > ? ORDER BY sequence LIMIT ?",
        (after_sequence, limit),
    ).fetchall()
    return rows


def _drop_missing_vector_order(candidate) -> None:
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")


def _hydrate_vector_window(candidate, ordered_rows):
    rowids = [int(row[0]) for row in ordered_rows]
    placeholders = ",".join("?" for _ in rowids)
    content_by_rowid = {
        int(row[0]): str(row[1])
        for row in candidate.execute(
            f"SELECT rowid, content FROM chunks WHERE rowid IN ({placeholders})",
            rowids,
        ).fetchall()
    }
    return [
        (int(row[0]), str(row[1]), content_by_rowid[int(row[0])])
        for row in ordered_rows
    ]


def embed_missing_vectors(
    candidate,
    embedder,
    *,
    batch_size: int,
    checkpoint_cadence=None,
    governor=None,
) -> VectorStageMetrics:
    """Embed candidate misses in bounded, independently durable windows."""
    if batch_size < 1:
        raise ValueError("embedding batch size must be positive")
    if read_stage(candidate, "embed") is not None:
        verify_stage_membership(
            candidate,
            stage="embed",
            actual_item_ids=_vector_membership(candidate),
            ordered_unique=True,
        )
        return VectorStageMetrics()

    embedded = 0
    pending_count = _prepare_missing_vector_order(candidate)
    try:
        sequence = 0
        while sequence < pending_count:
            effective_batch = batch_size
            if governor is not None:
                effective_batch = max(
                    1,
                    min(batch_size, int(governor.before_batch())),
                )
            ordered_page = _ordered_missing_vectors(
                candidate,
                after_sequence=sequence,
                limit=effective_batch,
            )
            if not ordered_page:
                raise BuildStateIntegrityError(
                    "pending-vector order ended before its recorded item count"
                )
            sequence = int(ordered_page[-1][0])
            ordered_rows = [row[1:] for row in ordered_page]
            window = _hydrate_vector_window(candidate, ordered_rows)
            rowids = [int(row[0]) for row in window]
            texts = [str(row[2]) for row in window]
            outputs = list(
                embedder.embed(texts, batch_size=len(texts), parallel=None)
            )
            if len(outputs) != len(window):
                raise BuildStateIntegrityError(
                    "embedder returned a different number of vectors than inputs"
                )
            packed = [storage.pack_float32(output) for output in outputs]
            candidate.execute("BEGIN")
            try:
                storage.insert_vector_batch(
                    candidate,
                    zip(rowids, packed, strict=True),
                )
                candidate.commit()
            except BaseException:
                candidate.rollback()
                raise
            from daecore.testing.crashpoints import crashpoint

            crashpoint("build-embed-batch-committed")
            if checkpoint_cadence is not None:
                checkpoint_cadence.after_batch(candidate)
            embedded += len(window)
    finally:
        _drop_missing_vector_order(candidate)

    chunk_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
        ).fetchone()[0]
    )
    vector_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks "
            "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            "WHERE chunks.memory_id IS NULL"
        ).fetchone()[0]
    )
    if vector_count != chunk_count:
        raise BuildStateIntegrityError(
            "embedding stage ended without one vector per candidate chunk"
        )
    candidate.execute("BEGIN")
    try:
        complete_stage(
            candidate,
            stage="embed",
            item_ids=_vector_membership(candidate),
            completed_at=_now(),
            ordered_unique=True,
        )
        candidate.commit()
    except BaseException:
        candidate.rollback()
        raise
    return VectorStageMetrics(embedded=embedded)


__all__ = [
    "VectorStageMetrics",
    "_hydrate_vector_window",
    "_ordered_missing_vectors",
    "_prepare_missing_vector_order",
    "embed_missing_vectors",
    "reuse_serving_vectors",
]
