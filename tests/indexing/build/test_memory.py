from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import timedelta

import numpy as np
import pytest

from daecore.memory.index_projection import record_to_chunk
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.schema import (
    MemoryRecord,
    TierMode,
)
from daecore.retrieval.build import memory as build_memory
from daecore.retrieval.build.memory import project_memory_records
from daecore.storage.index import chunk_projection, connections, vector_encoding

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


@pytest.mark.parametrize('dormant_days', [-1, 30])
def test_fully_cached_memory_projection_keeps_exact_packed_vectors_without_a_model(tmp_path, dormant_days):
    from daecore.retrieval.selection import ChunkSelection
    from daecore.time_utils import utc_now

    with closing(connections.open_db(tmp_path / 'served.db')) as serving, \
            closing(connections.open_db(tmp_path / 'candidate.db')) as candidate:
        chunk_projection.init_schema(serving, embed_dim=DIM)
        chunk_projection.init_schema(candidate, embed_dim=DIM)
        record = _record('a sparse cached vector')
        record.dormant_at = utc_now() + timedelta(days=dormant_days)
        vector = np.zeros(DIM, dtype=np.float32)
        vector[1], vector[7] = 0.1, -0.05
        chunk_projection.upsert_memory_chunk(serving, chunk=record_to_chunk(record), embedding=vector, now_epoch=1)
        serving.commit()
        metrics = project_memory_records(
            candidate, serving=serving, record_batches=[[record]], embedder=None,
            embed_batch_size=4, now_epoch=2,
        )
        assert (metrics.projected, metrics.reused, metrics.embedded) == (1, 1, 0)
        assert ChunkSelection.memory().count(candidate) == 1
        (reference,) = candidate.execute('SELECT embedding_ref FROM vec_chunks').fetchone()
        assert candidate.payloads.read([reference])[0] == vector_encoding.pack_embedding(vector)


def test_memory_projection_packs_misses_without_materializing_python_float_lists(tmp_path):
    class PackedArray(np.ndarray):
        def tolist(self):
            raise AssertionError('embedding must remain packed')

    vector = np.asarray(_vector(0.4), dtype=np.float32).view(PackedArray)

    class Embedder:
        def embed(self, texts, **_options):
            return iter(vector for _ in texts)

    with closing(connections.open_db(tmp_path / 'candidate.db')) as candidate:
        chunk_projection.init_schema(candidate, embed_dim=DIM)
        project_memory_records(
            candidate, serving=None, record_batches=[[_record('packed miss')]], embedder=Embedder(),
            embed_batch_size=4, now_epoch=2,
        )
        (reference,) = candidate.execute('SELECT embedding_ref FROM vec_chunks').fetchone()
        assert candidate.payloads.read([reference])[0] == vector_encoding.pack_embedding(vector)


@pytest.mark.parametrize('separate_windows', [False, True])
@pytest.mark.parametrize('warm', [False, True])
def test_identical_owned_and_imported_text_keeps_both_records_with_one_vector(
    tmp_path, separate_windows, warm,
):
    from daecore.memory import consent, native_import
    from daecore.memory.records.coordinates import Origin
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.records import make_record

    source_root = tmp_path / 'notes'
    source_root.mkdir()
    grant_install_sources([native_import.NativeMemorySource('codex', source_root, (), 'imported:codex')])
    source_id = consent.consent_state()['imported:codex']['source_id']
    owned = _record('Same text from two independent sources.')
    imported = make_record(owned.content, origin=Origin.IMPORTED,
                           metadata={'_daecore_source_id': source_id})
    batches = [[owned], [imported]] if separate_windows else [[owned, imported]]
    embedder = _Embedder()
    with closing(connections.open_db(tmp_path / 'served.db')) as serving, \
            closing(connections.open_db(tmp_path / 'candidate.db')) as candidate:
        chunk_projection.init_schema(serving, embed_dim=DIM)
        chunk_projection.init_schema(candidate, embed_dim=DIM)
        if warm:
            chunk_projection.upsert_memory_chunk(serving, chunk=record_to_chunk(owned),
                                                  embedding=_vector(0.2), now_epoch=1)
            serving.commit()
        metrics = project_memory_records(
            candidate, serving=serving if warm else None, record_batches=batches,
            embedder=embedder, embed_batch_size=4, now_epoch=2,
        )
        assert metrics.projected == 2
        assert metrics.embedded == (0 if warm else 1)
        assert metrics.reused == (2 if warm else 1)
        assert embedder.calls == ([] if warm else [[owned.content]])
        assert {row[0] for row in candidate.execute('SELECT memory_id FROM chunks')} == {owned.id, imported.id}
        assert candidate.execute('SELECT COUNT(*) FROM vec_chunks').fetchone()[0] == 1


def test_memory_projection_reuses_packed_serving_vectors_in_bounded_batches(tmp_path):
    serving = connections.open_db(tmp_path / "served.db")
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(serving, embed_dim=DIM)
    chunk_projection.init_schema(candidate, embed_dim=DIM)
    cached = _record("cached")
    missed = _record("missed")
    chunk_projection.upsert_memory_chunk(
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
    values = {str(row[0]): float(vector_encoding.unpack_embedding(vector)[0]) for row, vector in zip(rows, vectors, strict=True)}
    assert values[cached.id] == np.float32(0.2)
    assert values[missed.id] == np.float32(0.8)


def test_memory_projection_rolls_back_partial_rows_on_failure(tmp_path):
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=DIM)
    prior = _record("prior")
    chunk_projection.upsert_memory_chunk(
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


def test_memory_projection_deletes_prior_rows_in_bounded_windows(tmp_path):
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=DIM)
    for index in range(11):
        record = _record(f"prior-{index}")
        chunk_projection.upsert_memory_chunk(
            candidate,
            chunk=record_to_chunk(record),
            embedding=_vector(0.1),
            now_epoch=1,
        )
    candidate.commit()
    statements: list[str] = []
    candidate.set_trace_callback(statements.append)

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
    reads = [sql for sql in statements if sql.startswith("SELECT rowid FROM chunks WHERE memory_id")]
    assert len(reads) == 5, 'four deletion windows and the final empty window'
    assert all(sql.endswith('LIMIT 3') for sql in reads)
    assert [tuple(row) for row in candidate.execute('SELECT memory_id FROM chunks')] == [
        (_record('replacement').id,),
    ]


def test_memory_projection_raises_typed_error_when_stale_cleanup_fails(tmp_path) -> None:
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=DIM)
    prior = _record("prior")
    chunk_projection.upsert_memory_chunk(
        candidate,
        chunk=record_to_chunk(prior),
        embedding=_vector(0.1),
        now_epoch=1,
    )
    candidate.commit()
    refused = []

    def deny_cleanup(action, table, *_args):
        if action == sqlite3.SQLITE_DELETE and table == 'chunks':
            refused.append(table)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def broken_batches():
        candidate.set_authorizer(deny_cleanup)
        raise RuntimeError("injected projection failure")
        yield []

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
    assert refused, 'the database must reject the cleanup after projection fails'
    assert [tuple(row) for row in candidate.execute('SELECT memory_id FROM chunks')] == [(prior.id,)]
    candidate.close()
