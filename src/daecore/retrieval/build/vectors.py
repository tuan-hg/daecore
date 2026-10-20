"""Bounded, transactional vector stages for an unserved index candidate."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    complete_stage,
    read_stage,
    vector_membership,
    verify_stage_membership,
)
from daecore.storage.index import chunk_projection, vector_encoding
from daecore.storage.index.search_atoms import chunk_vector_relation


@dataclass(frozen=True)
class VectorStageMetrics:
    embedded: int = 0
    reused: int = 0
    bytes_reused: int = 0


class BuildCancelled(KeyboardInterrupt):
    """A cooperative build cancellation observed at a durable boundary."""


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def reuse_serving_vectors(
    candidate,
    serving,
    *,
    batch_size: int = 512,
    checkpoint_cadence=None,
) -> VectorStageMetrics:
    """Reuse the registered embedder's vectors for byte-identical corpus text.

    The caller proves the embedding fingerprint first. The current text
    lookup also handles single-passage renames, without a full-corpus scan.
    The exact text digest is the shared payload identity. Reuse verifies and
    preserves packed vector bytes without re-reading the same text twice.
    """
    if batch_size < 1:
        raise ValueError("vector-copy batch size must be positive")
    chunk_vector_relation(serving, for_reuse=True)
    copied = 0
    bytes_reused = 0

    def _commit(inserts) -> None:
        nonlocal copied, bytes_reused
        if not inserts:
            return
        candidate.execute("BEGIN")
        try:
            written = chunk_projection.insert_vector_batch(candidate, inserts)
            candidate.commit()
        except BaseException:
            candidate.rollback()
            raise
        if checkpoint_cadence is not None:
            checkpoint_cadence.after_batch(candidate)
        copied += written
        # The vector table enforces one encoded width. Duplicate
        # occurrences share an entry and must not inflate copied-byte metrics.
        bytes_reused += written * len(inserts[0][1])

    last_atom = 0
    while True:
        pending = candidate.execute(
            'SELECT a.atom_id, a.text_sha256_bytes, c.rowid FROM search_atoms a '
            'JOIN chunks c ON c.id=('
            'SELECT r.chunk_id FROM chunk_search_atoms r JOIN chunks occurrence ON occurrence.id=r.chunk_id '
            'WHERE r.atom_id=a.atom_id AND occurrence.memory_id IS NULL ORDER BY r.chunk_id LIMIT 1) '
            'LEFT JOIN vec_chunks v ON v.rowid=a.atom_id '
            'WHERE a.atom_id>? AND v.rowid IS NULL ORDER BY a.atom_id LIMIT ?',
            (last_atom, batch_size),
        ).fetchall()
        if not pending:
            break
        last_atom = int(pending[-1][0])
        placeholders = ','.join('?' for _ in pending)
        found = serving.execute(
            'SELECT a.text_sha256_bytes, v.embedding_ref FROM search_atoms a '
            'JOIN vec_chunks v ON v.rowid=a.atom_id '
            f'WHERE a.text_sha256_bytes IN ({placeholders}) AND EXISTS ('
            'SELECT 1 FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id '
            'WHERE r.atom_id=a.atom_id AND c.memory_id IS NULL)',
            [row[1] for row in pending],
        ).fetchall()
        from daecore.storage.index.payloads import payloads

        vectors = payloads(candidate).reuse(payloads(serving), (row[1] for row in found))
        by_text = {row[0]: vector for row, vector in zip(found, vectors, strict=True)}
        _commit([
            (int(chunk_rowid), by_text[digest])
            for _atom_id, digest, chunk_rowid in pending
            if digest in by_text
        ])
    return VectorStageMetrics(reused=copied, bytes_reused=bytes_reused)


_MISSING_VECTOR_ORDER_TABLE = "build_missing_vector_order"


def _prepare_missing_vector_order(candidate, *, include_memory: bool = False) -> int:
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
    occurrence_filter = "" if include_memory else " AND c.memory_id IS NULL"
    candidate.execute(
        f"INSERT INTO {_MISSING_VECTOR_ORDER_TABLE} "
        "(chunk_rowid, chunk_id, content_length) "
        "SELECT chunks.rowid, chunks.id, a.content_length "
        "FROM search_atoms a LEFT JOIN vec_chunks v ON v.rowid=a.atom_id "
        "JOIN chunks ON chunks.id=(SELECT r.chunk_id FROM chunk_search_atoms r "
        "JOIN chunks c ON c.id=r.chunk_id WHERE r.atom_id=a.atom_id "
        f"{occurrence_filter} ORDER BY r.chunk_id LIMIT 1) "
        "WHERE v.rowid IS NULL ORDER BY a.content_length DESC, a.text_sha256_bytes"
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
    rows = candidate.execute(
        f"SELECT rowid, content_ref FROM chunks WHERE rowid IN ({placeholders})", rowids,
    ).fetchall()
    from daecore.storage.index.payloads import read_texts

    texts = read_texts(candidate, (row[1] for row in rows))
    content_by_rowid = {int(row[0]): text for row, text in zip(rows, texts, strict=True)}
    return [
        (int(row[0]), str(row[1]), content_by_rowid[int(row[0])])
        for row in ordered_rows
    ]


def embed_missing_texts(
    candidate,
    embedder,
    *,
    batch_size: int,
    include_memory: bool = False,
    checkpoint_cadence=None,
    governor=None,
    on_progress=None,
    cancel_requested=None,
) -> VectorStageMetrics:
    """Embed candidate misses in bounded, independently durable windows."""
    if batch_size < 1:
        raise ValueError("embedding batch size must be positive")
    embedded = 0
    pending_count = _prepare_missing_vector_order(candidate, include_memory=include_memory)
    if on_progress is not None:
        on_progress(0, pending_count, ())
    try:
        sequence = 0
        while sequence < pending_count:
            if cancel_requested is not None and cancel_requested():
                raise BuildCancelled("build cancelled; candidate remains resumable")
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
            try:
                packed = [vector_encoding.pack_embedding(output) for output in outputs]
            except ValueError as exc:
                raise BuildStateIntegrityError(f'embedder returned an invalid vector: {exc}') from exc
            candidate.execute("BEGIN")
            try:
                chunk_projection.insert_vector_batch(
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
            if on_progress is not None:
                on_progress(embedded, pending_count, tuple(len(text) for text in texts))
            if cancel_requested is not None and cancel_requested():
                raise BuildCancelled("build cancelled; candidate remains resumable")
    finally:
        _drop_missing_vector_order(candidate)

    return VectorStageMetrics(embedded=embedded)


def embed_missing_vectors(
    candidate,
    embedder,
    *,
    batch_size: int,
    checkpoint_cadence=None,
    governor=None,
    on_progress=None,
    cancel_requested=None,
) -> VectorStageMetrics:
    """Embed candidate misses in bounded, independently durable windows."""
    if batch_size < 1:
        raise ValueError("embedding batch size must be positive")
    if read_stage(candidate, "embed") is not None:
        verify_stage_membership(
            candidate,
            stage="embed",
            actual_item_ids=vector_membership(candidate),
            ordered_unique=True,
        )
        return VectorStageMetrics()

    metrics = embed_missing_texts(
        candidate, embedder, batch_size=batch_size,
        checkpoint_cadence=checkpoint_cadence, governor=governor,
        on_progress=on_progress, cancel_requested=cancel_requested,
    )
    chunk_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
        ).fetchone()[0]
    )
    vector_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks c "
            "JOIN chunk_search_atoms r ON r.chunk_id=c.id "
            "JOIN vec_chunks v ON v.rowid=r.atom_id "
            "WHERE c.memory_id IS NULL"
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
            item_ids=vector_membership(candidate),
            completed_at=_now(),
            ordered_unique=True,
        )
        candidate.commit()
    except BaseException:
        candidate.rollback()
        raise
    return metrics


__all__ = [
    "BuildCancelled",
    "VectorStageMetrics",
    "_hydrate_vector_window",
    "_ordered_missing_vectors",
    "_prepare_missing_vector_order",
    "embed_missing_vectors",
    "embed_missing_texts",
    "reuse_serving_vectors",
]
