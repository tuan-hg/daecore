"""Bounded projection of canonical memory records into a candidate index."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import storage
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.policy import TERMINAL_STATES


@dataclass(frozen=True)
class MemoryProjectionMetrics:
    projected: int
    reused: int
    embedded: int
    degraded: bool = False
    error_type: str | None = None


class MemoryProjectionCleanupError(RuntimeError):
    """Raised when stale candidate memory rows cannot be removed safely."""


def _serving_embeddings(serving, records) -> dict[str, tuple[str, bytes]]:
    if serving is None or not records:
        return {}
    ids = [record.id for record in records]
    placeholders = ",".join("?" for _ in ids)
    try:
        rows = serving.execute(
            "SELECT chunks.memory_id, chunks.content, vec_chunks.embedding "
            "FROM chunks JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            "WHERE chunks.memory_id IN (" + placeholders + ")",
            ids,
        ).fetchall()
    except Exception:
        return {}
    return {
        str(row[0]): (str(row[1]), bytes(row[2]))
        for row in rows
        if row[0] is not None and row[2] is not None
    }


def _projectable(records):
    return [
        record
        for record in records
        if record.state not in TERMINAL_STATES
        and (getattr(record, "metadata", None) or {}).get("scanner_flagged")
        is not True
    ]


def _next_projected_memory_window(conn, *, batch_size: int):
    return conn.execute(
        "SELECT rowid, content, section_path FROM chunks "
        "WHERE memory_id IS NOT NULL ORDER BY rowid LIMIT ?",
        (batch_size,),
    ).fetchall()


def _delete_projected_memory_rows(conn, *, batch_size: int) -> None:
    if batch_size < 1:
        raise ValueError("memory deletion batch size must be positive")
    while True:
        rows = _next_projected_memory_window(conn, batch_size=batch_size)
        if not rows:
            return
        for row in rows:
            conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path) "
                "VALUES('delete', ?, ?, ?)",
                (row[0], row[1], row[2]),
            )
            conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (row[0],))
            conn.execute("DELETE FROM chunks WHERE rowid = ?", (row[0],))


def clear_projected_memory_rows(conn, *, batch_size: int = 256) -> None:
    """Durably remove every projected memory row or raise a typed blocker."""
    try:
        conn.execute("BEGIN")
        _delete_projected_memory_rows(conn, batch_size=batch_size)
        conn.commit()
    except BaseException as cleanup_error:
        conn.rollback()
        raise MemoryProjectionCleanupError(
            "failed memory projection could not clear stale candidate rows"
        ) from cleanup_error


def project_memory_records(
    conn,
    *,
    serving,
    record_batches,
    embedder,
    embedder_factory=None,
    embed_batch_size: int,
    delete_batch_size: int = 256,
    now_epoch: int,
) -> MemoryProjectionMetrics:
    """Replace memory rows using bounded record windows and packed vectors.

    The whole projection is one transaction. A failed or interrupted pass
    therefore leaves no partial memory surface in a publishable candidate.
    """
    projected = 0
    reused = 0
    embedded = 0
    conn.execute("BEGIN")
    try:
        _delete_projected_memory_rows(conn, batch_size=delete_batch_size)

        for batch in record_batches:
            live = _projectable(batch)
            if not live:
                continue
            cached = _serving_embeddings(serving, live)
            misses = [
                record
                for record in live
                if record.id not in cached
                or cached[record.id][0] != record.content
            ]
            miss_vectors: dict[str, bytes] = {}
            if misses:
                if embedder is None:
                    if embedder_factory is None:
                        raise RuntimeError(
                            "memory projection requires an embedder for uncached records"
                        )
                    embedder = embedder_factory()
                iterator = embedder.embed(
                    [record.content for record in misses],
                    batch_size=embed_batch_size,
                    parallel=None,
                )
                for record, vector in zip(misses, iterator, strict=True):
                    miss_vectors[record.id] = storage.pack_float32(vector)
                embedded += len(misses)
            for record in live:
                cached_item = cached.get(record.id)
                if cached_item is not None and cached_item[0] == record.content:
                    vector = cached_item[1]
                    reused += 1
                else:
                    vector = miss_vectors[record.id]
                storage.upsert_memory_chunk(
                    conn,
                    chunk=record_to_chunk(record),
                    embedding=vector,
                    now_epoch=now_epoch,
                )
                projected += 1
        conn.commit()
    except BaseException:
        conn.rollback()
        # A resumed candidate may contain an older, complete projection. Do
        # not let fail-soft projection restore and publish that stale view.
        # Corpus retrieval remains valid with zero projected memory rows.
        clear_projected_memory_rows(conn, batch_size=delete_batch_size)
        raise
    return MemoryProjectionMetrics(
        projected=projected,
        reused=reused,
        embedded=embedded,
    )


__all__ = [
    "MemoryProjectionCleanupError",
    "MemoryProjectionMetrics",
    "clear_projected_memory_rows",
    "project_memory_records",
]
