from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.memory import store as memory_store
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.lifecycle import TierMode
from daecore.memory.records.schema import MemoryRecord
from daecore.retrieval.build import memory as build_memory
from daecore.retrieval.build import pipeline
from daecore.storage.index import chunk_projection, connections, errors, metadata


def test_serving_cache_reader_includes_committed_live_wal_rows(tmp_path: Path) -> None:
    path = tmp_path / "serving.db"
    live = connections.open_db(path)
    chunk_projection.init_schema(live, embed_dim=3)
    live.commit()

    observer = connections.open_db(path)
    try:
        metadata.set_meta(live, "wal-visible", "yes")
        live.commit()
        wal = Path(f"{path}-wal")
        assert wal.exists() and wal.stat().st_size > 0

        cache = pipeline._open_serving_cache(path)
        try:
            assert metadata.get_meta(cache, "wal-visible") == "yes"
        finally:
            cache.close()
    finally:
        observer.close()
        live.close()


def test_seed_snapshot_failure_releases_the_serving_root(tmp_path, monkeypatch):
    from daecore.storage.index.payloads import payloads

    path = tmp_path / 'serving.db'
    writer = connections.open_db(path)
    chunk_projection.init_schema(writer, embed_dim=3)
    writer.commit()
    writer.close()
    reader = pipeline._open_serving_cache(path)
    catalog = payloads(reader).catalog
    monkeypatch.setattr(pipeline, '_open_serving_cache', lambda *a, **kw: reader)

    def failed_copy(*args):
        raise OSError('snapshot disk full')

    monkeypatch.setattr(connections, 'snapshot_index_copy', failed_copy)
    with pytest.raises(OSError, match='snapshot disk full'):
        pipeline.run_candidate_pipeline(
            SimpleNamespace(), workspaces=(), candidate_path=tmp_path / 'candidate.db',
            serving_path=path, contract=_contract(), source_revision=None,
            compatibility=None, target_encryption_key=None, geometry=None,
        )
    assert catalog._closed
    assert catalog._leases == 0


def _memory_record(content: str) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.AUTO,
        content_types=["observation"],
    )


def _contract():
    return SimpleNamespace(
        embedder_model="model",
        embedder_dim=3,
        embedder_max_seq=16,
        embedding_sha256="a" * 64,
    )


def test_rebuild_can_read_metadata_from_an_unsupported_vector_store(tmp_path):
    path = tmp_path / 'serving.db'
    writer = connections.open_db(path)
    try:
        writer.execute('CREATE TABLE daecore_meta(key TEXT PRIMARY KEY, value TEXT)')
        # Any virtual-vector layout is unsupported. Use SQLite's built-in
        # module so the regression needs no retired extension or decoder.
        writer.execute('CREATE VIRTUAL TABLE vec_chunks USING fts5(embedding)')
        metadata.set_meta(writer, 'schema_version', '20')
        metadata.set_meta(writer, 'classifier_version', 'stored-classifier')
        writer.commit()
    finally:
        writer.close()

    with pytest.raises(errors.SchemaMismatchError, match='unsupported virtual-vector'):
        connections.open_db(path)
    reader = pipeline._open_serving_cache(path)
    try:
        assert metadata.get_meta(reader, 'classifier_version') == 'stored-classifier'
        assert not pipeline._serving_vectors_compatible(reader, _contract())
        assert reader.execute('PRAGMA query_only').fetchone()[0] == 1
        from daecore_core import sqlcipher

        with pytest.raises(sqlcipher.OperationalError, match='readonly'):
            metadata.set_meta(reader, 'classifier_version', 'changed')
    finally:
        reader.close()


def test_serving_vector_cache_requires_exact_embedding_semantics(tmp_path: Path) -> None:
    serving = connections.open_db(tmp_path / "serving.db")
    chunk_projection.init_schema(serving, embed_dim=3)
    metadata.set_meta(serving, "embedder_model", "model")
    metadata.set_meta(serving, "embedder_dim", "3")
    metadata.set_meta(serving, "embedder_max_seq", "16")
    serving.commit()

    assert pipeline._serving_vectors_compatible(serving, _contract()) is False

    metadata.set_meta(serving, "embedding_semantic_sha256", "a" * 64)
    serving.commit()
    assert pipeline._serving_vectors_compatible(serving, _contract()) is True


@pytest.mark.parametrize('schema', ['19', '20', '25', '99', ''])
def test_incompatible_schema_is_not_admitted_for_vector_reuse(tmp_path, schema):
    serving = connections.open_db(tmp_path / 'serving.db')
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        for key, value in {'embedder_model': 'model', 'embedder_dim': '3',
                           'embedder_max_seq': '16', 'embedding_semantic_sha256': 'a' * 64,
                           'schema_version': schema}.items():
            metadata.set_meta(serving, key, value)
        serving.commit()
        assert pipeline._serving_vectors_compatible(serving, _contract()) is False
    finally:
        serving.close()


@pytest.mark.parametrize('damage', [None, 'chunk-layout', 'search-layout', 'embedding-contract', 'later-schema'])
def test_prior_inference_layout_is_checked_without_admitting_old_serving_state(tmp_path, monkeypatch, damage):
    from daecore import schema_versions
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.search_atoms import chunk_vector_relation

    with closing(connections.open_db(tmp_path / 'prior.db')) as serving:
        chunk_projection.init_schema(serving, embed_dim=3)
        for key, value in {'embedder_model': 'model', 'embedder_dim': '3',
                           'embedder_max_seq': '16', 'embedding_semantic_sha256': 'a' * 64,
                           'schema_version': '26'}.items():
            metadata.set_meta(serving, key, value)
        if damage == 'chunk-layout':
            serving.execute('ALTER TABLE chunks ADD COLUMN unknown_layout TEXT')
        elif damage == 'search-layout':
            serving.execute('DROP TABLE search_atoms')
        elif damage == 'embedding-contract':
            metadata.set_meta(serving, 'embedding_semantic_sha256', 'b' * 64)
        elif damage == 'later-schema':
            monkeypatch.setattr(schema_versions, 'INDEX_SCHEMA_VERSION', 28)
        serving.commit()
        assert pipeline._serving_vectors_compatible(serving, _contract()) is (damage is None)
        with pytest.raises(SchemaMismatchError):
            chunk_vector_relation(serving)


def test_memory_store_open_failure_clears_resumed_candidate_rows(
    monkeypatch,
    tmp_path: Path,
) -> None:
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=3)
    prior = _memory_record("stale prior projection")
    chunk_projection.upsert_memory_chunk(
        candidate,
        chunk=record_to_chunk(prior),
        embedding=np.ones(3, dtype=np.float32),
        now_epoch=1,
    )
    candidate.commit()

    class _UnavailableStore:
        def __init__(self, _config, **_kwargs):
            raise RuntimeError("store unavailable")

    monkeypatch.setattr(memory_store, "MemoryStore", _UnavailableStore)

    result = pipeline._project_memories(
        candidate,
        serving=None,
        root_config=SimpleNamespace(),
        contract=_contract(),
        embedder=None,
        now_epoch=2,
        reuse_inference_artifacts=True,
    )

    assert result.projected == 0
    assert result.degraded is True
    assert result.error_type == "RuntimeError"
    assert candidate.execute(
        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL"
    ).fetchone()[0] == 0


def test_absent_memory_store_is_an_empty_projection_not_a_degradation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=3)
    prior = _memory_record("stale resumed projection")
    chunk_projection.upsert_memory_chunk(
        candidate,
        chunk=record_to_chunk(prior),
        embedding=np.ones(3, dtype=np.float32),
        now_epoch=1,
    )
    candidate.commit()

    class _AbsentStore:
        def __init__(self, _config, *, create=True):
            assert create is False
            raise memory_store.StoreNotProvisionedError("no memory store")

    monkeypatch.setattr(memory_store, "MemoryStore", _AbsentStore)

    result = pipeline._project_memories(
        candidate,
        serving=None,
        root_config=SimpleNamespace(),
        contract=_contract(),
        embedder=None,
        now_epoch=2,
        reuse_inference_artifacts=True,
    )

    assert result == build_memory.MemoryProjectionMetrics(
        projected=0,
        reused=0,
        embedded=0,
    )
    assert candidate.execute(
        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL"
    ).fetchone()[0] == 0


def test_memory_cleanup_failure_aborts_candidate_pipeline(monkeypatch, tmp_path: Path) -> None:
    candidate = connections.open_db(tmp_path / "candidate.db")
    chunk_projection.init_schema(candidate, embed_dim=3)

    class _Store:
        def __init__(self, _config, **_kwargs):
            pass

        def iter_record_batches(self, *, include_inactive=False, batch_size):
            # Mirrors the real signature: the build asks for every record and
            # lets `_projectable` decide membership.
            del include_inactive, batch_size
            return iter(())

        def close(self):
            pass

    monkeypatch.setattr(memory_store, "MemoryStore", _Store)
    monkeypatch.setattr(
        pipeline,
        "project_memory_records",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            build_memory.MemoryProjectionCleanupError("cleanup failed")
        ),
    )

    with pytest.raises(build_memory.MemoryProjectionCleanupError, match="cleanup failed"):
        pipeline._project_memories(
            candidate,
            serving=None,
            root_config=SimpleNamespace(),
            contract=_contract(),
            embedder=None,
            now_epoch=2,
            reuse_inference_artifacts=True,
        )
