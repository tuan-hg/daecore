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
from daecore.workspace.project_links import ProjectView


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


@pytest.fixture
def seed_workspace(tmp_path, model_free_release, index_and_store_write_authority):
    from tests.indexing.test_ledger_candidate import _note, _Workspaces

    return _Workspaces(tmp_path, {'ws-a': {'seed.md': _note('seed')}})


def test_seed_snapshot_failure_releases_the_serving_root(tmp_path, monkeypatch, seed_workspace):
    from daecore.retrieval.build.ledger_candidate import build_ledger_candidate
    from daecore.storage.index.payloads import payloads
    from daecore.storage.index.shared_generations import protect_index_removal
    from tests.indexing.test_ledger_candidate import _NOW, _Embedder

    workspace = seed_workspace
    serving = workspace.served_path()
    candidate = tmp_path / 'candidate.db'
    captures = []
    open_read = connections.open_db_readonly

    def observe(path, **options):
        conn = open_read(path, **options)
        if path == serving and conn.payloads is not None:
            root = conn.execute('SELECT root FROM shared_payloads').fetchone()[0]
            catalog = payloads(conn).catalog
            assert root in catalog.roots_protecting(serving)
            captures.append((catalog, root))
        return conn

    def failed_copy(source, target, **options):
        assert (source, target) == (serving, candidate)
        raise OSError('snapshot disk full')

    monkeypatch.setattr(connections, 'open_db_readonly', observe)
    monkeypatch.setattr(connections, 'snapshot_index_copy', failed_copy)
    with pytest.raises(OSError, match='snapshot disk full'):
        build_ledger_candidate(workspace.config, workspaces=(workspace.workspace('ws-a'),), candidate_path=candidate,
                               serving_path=serving, embed=workspace.embed, embedder=_Embedder(),
                               target_encryption_key=None, now=_NOW)
    (catalog, root), = captures
    with pytest.raises(RuntimeError, match='catalog is closed'), catalog.root(root):
        pytest.fail('the serving catalog remained open')
    with protect_index_removal(workspace.config.index_path, serving):
        pass  # The failed copy also released the predecessor root's lease.


def test_a_serving_index_under_another_key_never_seeds_the_candidate(tmp_path, monkeypatch, seed_workspace):
    from daecore.retrieval.build.ledger_candidate import build_ledger_candidate
    from tests.indexing.test_ledger_candidate import _NOW, _Embedder, _texts

    workspace = seed_workspace
    candidate = tmp_path / 'candidate.db'
    new_key = b'k' * 32
    monkeypatch.setattr(connections, 'snapshot_index_copy', lambda *a, **kw: pytest.fail('copied a different key'))
    result = build_ledger_candidate(workspace.config, workspaces=(workspace.workspace('ws-a'),),
                                    candidate_path=candidate, serving_path=workspace.served_path(),
                                    embed=workspace.embed, embedder=_Embedder(), target_encryption_key=new_key, now=_NOW)
    assert result['start'] == 'fresh' and 'key' in result['start_reason']
    with closing(connections.open_db_readonly(candidate, encryption_key=new_key, allow_wal=True)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE source_path=?', ('docs/seed.md',)).fetchone()[0] == 1
    assert _texts(workspace.served_path(), 'docs/seed.md')


def _memory_record(content: str) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.AUTO,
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
        metadata.set_meta(writer, 'embedder_model', 'stored-embedder')
        writer.commit()
    finally:
        writer.close()

    with pytest.raises(errors.SchemaMismatchError, match='unsupported virtual-vector'):
        connections.open_db(path)
    reader = pipeline._open_serving_cache(path)
    try:
        assert metadata.get_meta(reader, 'embedder_model') == 'stored-embedder'
        assert not pipeline._serving_vectors_compatible(reader, _contract())
        assert reader.execute('PRAGMA query_only').fetchone()[0] == 1
        from daecore_core import sqlcipher

        with pytest.raises(sqlcipher.OperationalError, match='readonly'):
            metadata.set_meta(reader, 'embedder_model', 'changed')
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


def _prior_index(path: Path, schema: str):
    serving = connections.open_db(path)
    chunk_projection.init_schema(serving, embed_dim=3)
    for key, value in {'embedder_model': 'model', 'embedder_dim': '3',
                       'embedder_max_seq': '16', 'embedding_semantic_sha256': 'a' * 64,
                       'schema_version': schema}.items():
        metadata.set_meta(serving, key, value)
    serving.commit()
    return serving


@pytest.mark.parametrize('schema', ['19', '26', '99', ''])
def test_any_schema_number_with_the_verified_layout_lends_its_vectors(tmp_path, schema):
    from daecore.storage.index.search_atoms import chunk_vector_relation

    with closing(_prior_index(tmp_path / 'prior.db', schema)) as serving:
        assert pipeline._serving_vectors_compatible(serving, _contract(), for_reuse=True)
        with pytest.raises(errors.SchemaMismatchError):
            chunk_vector_relation(serving)  # Serving readers still reject it.


def test_search_only_indexes_do_not_prevent_lending_vectors(tmp_path):
    from daecore.storage.index.chunk_projection import vector_schema_matches
    from daecore.storage.index.search_atoms import search_schema_faults

    with closing(_prior_index(tmp_path / 'prior.db', '39')) as serving:
        serving.execute('DROP INDEX lexical_file_completion')
        serving.execute('DROP INDEX search_occurrence_timeline')
        serving.execute('DROP INDEX search_scope_code_atom')
        assert search_schema_faults(serving) == ['lexical_file_completion', 'search_occurrence_timeline']
        assert not vector_schema_matches(serving, 3)
        assert pipeline._serving_vectors_compatible(serving, _contract(), for_reuse=True)


@pytest.mark.parametrize('damage', [
    'chunk-layout', 'search-layout', 'chunk-map', 'vector-view', 'sign-code', 'embedding-contract',
])
def test_a_changed_inference_layout_or_contract_refuses_vector_reuse(tmp_path, damage):
    with closing(_prior_index(tmp_path / 'prior.db', '26')) as serving:
        if damage == 'chunk-layout':
            serving.execute('ALTER TABLE chunks ADD COLUMN unknown_layout TEXT')
        elif damage == 'search-layout':
            serving.execute('DROP TABLE search_atoms')
        elif damage == 'chunk-map':
            serving.execute('DROP TABLE chunk_search_atoms')
        elif damage == 'vector-view':
            serving.execute('DROP VIEW chunk_vectors')
            serving.execute('CREATE VIEW chunk_vectors AS SELECT rowid, embedding_ref FROM vec_chunks')
        elif damage == 'sign-code':
            serving.execute('DROP TABLE vec_codes')
        else:
            metadata.set_meta(serving, 'embedding_semantic_sha256', 'b' * 64)
        serving.commit()
        assert not pipeline._serving_vectors_compatible(serving, _contract(), for_reuse=True)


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
        # Citation roots come from the store's projects; this one has no links.
        database = SimpleNamespace(project_view=ProjectView)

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
