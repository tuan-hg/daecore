from __future__ import annotations

import numpy as np
import pytest

from daecore import storage
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.schema import MemoryRecord, TierMode, memory_id
from daecore.retrieval.build import memory as build_memory
from daecore.retrieval.build.memory import project_memory_records

DIM = 8


def _record(content: str) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.AUTO,
        content_types=["observation"],
    )


def _vector(value: float) -> list[float]:
    return [value] * DIM


class _Embedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts, *, batch_size, parallel):
        del batch_size, parallel
        self.calls.append(list(texts))
        return iter(np.asarray(_vector(0.8), dtype=np.float32) for _ in texts)


def test_memory_projection_reuses_packed_serving_vectors_in_bounded_batches(tmp_path):
    serving = storage.open_db(tmp_path / "served.db")
    candidate = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(serving, embed_dim=DIM)
    storage.init_schema(candidate, embed_dim=DIM)
    cached = _record("cached")
    missed = _record("missed")
    storage.upsert_memory_chunk(
        serving,
        chunk=record_to_chunk(cached),
        embedding=_vector(0.2),
        now_epoch=1,
    )
    serving.commit()
    embedder = _Embedder()

    metrics = project_memory_records(
        candidate,
        serving=serving,
        record_batches=iter([[cached], [missed]]),
        embedder=embedder,
        embed_batch_size=4,
        now_epoch=2,
    )

    assert metrics.projected == 2
    assert metrics.reused == 1
    assert metrics.embedded == 1
    assert embedder.calls == [["missed"]]
    rows = candidate.execute(
        "SELECT chunks.memory_id, chunks.id, chunks.parent_id, "
        "chunk_vectors.embedding_ref FROM chunks "
        "JOIN chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
        "WHERE chunks.memory_id IS NOT NULL ORDER BY chunks.memory_id"
    ).fetchall()
    assert all(str(row[1]) == str(row[2]) for row in rows)
    vectors = candidate.payloads.read(row[3] for row in rows)
    values = {str(row[0]): float(storage.unpack_embedding(vector)[0]) for row, vector in zip(rows, vectors, strict=True)}
    assert values[cached.id] == np.float32(0.2)
    assert values[missed.id] == np.float32(0.8)


def test_memory_projection_rolls_back_partial_rows_on_failure(tmp_path):
    candidate = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(candidate, embed_dim=DIM)
    prior = _record("prior")
    storage.upsert_memory_chunk(
        candidate,
        chunk=record_to_chunk(prior),
        embedding=_vector(0.1),
        now_epoch=1,
    )
    candidate.commit()
    first = _record("first")
    second = _record("second")

    class _FailingEmbedder:
        def embed(self, texts, *, batch_size, parallel):
            del batch_size, parallel
            if texts == ["second"]:
                raise RuntimeError("injected")
            return iter([np.asarray(_vector(0.3), dtype=np.float32)])

    try:
        project_memory_records(
            candidate,
            serving=None,
            record_batches=iter([[first], [second]]),
            embedder=_FailingEmbedder(),
            embed_batch_size=1,
            now_epoch=2,
        )
    except RuntimeError as exc:
        assert str(exc) == "injected"
    else:  # pragma: no cover - the injected failure is the assertion
        raise AssertionError("projection unexpectedly succeeded")

    assert candidate.execute(
        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL"
    ).fetchone()[0] == 0


def test_memory_projection_deletes_prior_rows_in_bounded_windows(
    monkeypatch,
    tmp_path,
):
    candidate = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(candidate, embed_dim=DIM)
    for index in range(11):
        record = _record(f"prior-{index}")
        storage.upsert_memory_chunk(
            candidate,
            chunk=record_to_chunk(record),
            embedding=_vector(0.1),
            now_epoch=1,
        )
    candidate.commit()
    observed: list[int] = []
    original = build_memory._next_projected_memory_window

    def recording_window(conn, *, batch_size):
        rows = original(conn, batch_size=batch_size)
        observed.append(len(rows))
        return rows

    monkeypatch.setattr(
        build_memory,
        "_next_projected_memory_window",
        recording_window,
    )

    metrics = project_memory_records(
        candidate,
        serving=None,
        record_batches=iter([[_record("replacement")]]),
        embedder=_Embedder(),
        embed_batch_size=4,
        delete_batch_size=3,
        now_epoch=2,
    )

    assert metrics.projected == 1
    assert observed == [3, 3, 3, 2, 0]


def test_memory_projection_raises_typed_error_when_stale_cleanup_fails(
    monkeypatch,
    tmp_path,
) -> None:
    candidate = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(candidate, embed_dim=DIM)
    prior = _record("prior")
    storage.upsert_memory_chunk(
        candidate,
        chunk=record_to_chunk(prior),
        embedding=_vector(0.1),
        now_epoch=1,
    )
    candidate.commit()
    original = build_memory._delete_projected_memory_rows
    calls = {"n": 0}

    def fail_cleanup(conn, *, batch_size):
        calls["n"] += 1
        if calls["n"] == 1:
            return original(conn, batch_size=batch_size)
        raise OSError("injected cleanup failure")

    def broken_batches():
        raise RuntimeError("injected projection failure")
        yield []

    monkeypatch.setattr(build_memory, "_delete_projected_memory_rows", fail_cleanup)

    with pytest.raises(
        build_memory.MemoryProjectionCleanupError,
        match="could not clear stale candidate rows",
    ):
        project_memory_records(
            candidate,
            serving=None,
            record_batches=broken_batches(),
            embedder=_Embedder(),
            embed_batch_size=4,
            now_epoch=2,
        )
