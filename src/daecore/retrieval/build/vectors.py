"""Bounded, transactional vector stages for an unserved index candidate."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    WalCheckpointCadence,
    complete_stage,
    read_stage,
    vector_membership,
    verify_stage_membership,
)
from daecore.storage.index import chunk_projection, vector_encoding
from daecore.time_utils import utc_now


@dataclass(frozen=True)
class VectorStageMetrics:
    embedded: int = 0


class BuildCancelled(KeyboardInterrupt):
    """A cooperative build cancellation observed at a durable boundary."""


def _now() -> str:
    return utc_now().isoformat().replace("+00:00", "Z")


_MISSING_VECTOR_ORDER_TABLE = "build_missing_vector_order"


def _prepare_missing_vector_order(candidate) -> int:
    """Materialize a compact, connection-local order for pending vectors, and return how many there are.

    Keeping the original ordered SELECT cursor open across model inference would
    pin a read statement while each batch commits. SQLite then refuses the WAL
    checkpoint used to bound repeated work. A TEMP table preserves longest-first
    ordering without retaining chunk text or publishing build-only state.
    """
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")
    candidate.execute(
        f"CREATE TEMP TABLE {_MISSING_VECTOR_ORDER_TABLE} ("
        "sequence INTEGER PRIMARY KEY, "
        "chunk_rowid INTEGER NOT NULL UNIQUE)"
    )
    candidate.execute(
        f"INSERT INTO {_MISSING_VECTOR_ORDER_TABLE} (chunk_rowid) "
        "SELECT chunks.rowid "
        "FROM search_atoms a LEFT JOIN vec_chunks v ON v.rowid=a.atom_id "
        "JOIN chunks ON chunks.id=(SELECT r.chunk_id FROM chunk_search_atoms r "
        "JOIN chunks c ON c.id=r.chunk_id WHERE r.atom_id=a.atom_id "
        "AND c.memory_id IS NULL ORDER BY r.chunk_id LIMIT 1) "
        "WHERE v.rowid IS NULL ORDER BY a.content_length DESC, a.text_sha256_bytes"
    )
    candidate.commit()
    return int(
        candidate.execute(
            f"SELECT COUNT(*) FROM temp.{_MISSING_VECTOR_ORDER_TABLE}"
        ).fetchone()[0]
    )


def _drop_missing_vector_order(candidate) -> None:
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")


def _next_window(candidate, *, after: int, limit: int) -> tuple[int, list[int], list[str]]:
    """The next pending passages: the last place read, their rowids and their texts. It leaves no cursor open."""
    from daecore.storage.index.payloads import read_texts

    rows = candidate.execute(
        f"SELECT sequence, chunk_rowid FROM temp.{_MISSING_VECTOR_ORDER_TABLE} "
        "WHERE sequence > ? ORDER BY sequence LIMIT ?",
        (after, limit),
    ).fetchall()
    if not rows:
        raise BuildStateIntegrityError("pending-vector order ended before its recorded item count")
    rowids = [int(row[1]) for row in rows]
    placeholders = ",".join("?" for _ in rowids)
    references = {int(rowid): reference for rowid, reference in candidate.execute(
        f"SELECT rowid, content_ref FROM chunks WHERE rowid IN ({placeholders})", rowids)}
    return int(rows[-1][0]), rowids, read_texts(candidate, [references[rowid] for rowid in rowids])


def _packed_vectors(embedder, texts: list[str]) -> list[bytes]:
    outputs = list(embedder.embed(texts, batch_size=len(texts), parallel=None))
    if len(outputs) != len(texts):
        raise BuildStateIntegrityError("embedder returned a different number of vectors than inputs")
    try:
        return [vector_encoding.pack_embedding(output) for output in outputs]
    except ValueError as exc:
        raise BuildStateIntegrityError(f'embedder returned an invalid vector: {exc}') from exc


@contextmanager
def _committed(candidate):
    candidate.execute("BEGIN")
    try:
        yield
        candidate.commit()
    except BaseException:
        candidate.rollback()
        raise


def _embed_missing_texts(candidate, embedder, *, batch_size, checkpoint_cadence, governor, cancel_requested) -> int:
    """Embed candidate misses in bounded, independently durable windows, and return how many."""
    from daecore.testing.crashpoints import crashpoint

    def stop_if_cancelled() -> None:
        if cancel_requested is not None and cancel_requested():
            raise BuildCancelled("build cancelled; candidate remains resumable")

    embedded = place = 0
    pending = _prepare_missing_vector_order(candidate)
    try:
        while place < pending:
            stop_if_cancelled()
            size = batch_size if governor is None else max(1, min(batch_size, int(governor.before_batch())))
            place, rowids, texts = _next_window(candidate, after=place, limit=size)
            packed = _packed_vectors(embedder, texts)
            with _committed(candidate):
                chunk_projection.insert_vector_batch(candidate, zip(rowids, packed, strict=True))
            crashpoint("build-embed-batch-committed")
            checkpoint_cadence.after_batch(candidate)
            embedded += len(rowids)
            stop_if_cancelled()
    finally:
        _drop_missing_vector_order(candidate)
    return embedded


def _require_every_vector(candidate, *, verify_only: bool) -> None:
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
    if vector_count == chunk_count:
        return
    if verify_only:
        raise BuildStateIntegrityError('the copied index has a missing passage vector; run daecore refresh --all to repair it')
    raise BuildStateIntegrityError("embedding stage ended without one vector per candidate chunk")


def embed_missing_vectors(
    candidate,
    embedder,
    *,
    batch_size: int,
    checkpoint_cadence=None,
    governor=None,
    cancel_requested=None,
    verify_only: bool = False,
) -> VectorStageMetrics:
    """Complete the vector stage. A scoped build verifies what it copied without embedding its neighbors."""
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

    embedded = 0 if verify_only else _embed_missing_texts(
        candidate, embedder, batch_size=batch_size, checkpoint_cadence=checkpoint_cadence or WalCheckpointCadence(),
        governor=governor, cancel_requested=cancel_requested,
    )
    _require_every_vector(candidate, verify_only=verify_only)
    with _committed(candidate):
        complete_stage(
            candidate,
            stage="embed",
            item_ids=vector_membership(candidate),
            completed_at=_now(),
            ordered_unique=True,
        )
    return VectorStageMetrics(embedded)


__all__ = [
    "BuildCancelled",
    "VectorStageMetrics",
    "embed_missing_vectors",
]
