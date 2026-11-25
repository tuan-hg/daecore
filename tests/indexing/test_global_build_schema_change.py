"""Schema changes reuse only verified inference and keep source history."""
from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.inference.roles import classifier as classifier_role
from daecore.retrieval import embedders
from daecore.retrieval.build import global_build
from daecore.storage.index import connections, metadata, schema
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import load_registry, register_workspace
from tests.indexing.test_global_build import (
    _DIM,
    _chunks_by_workspace,
    _entry,
    _FakeEmbedder,
    _make_workspace,
    _sync_stanzas,
)

pytestmark = pytest.mark.usefixtures(
    # Index builds reach guarded writers that refuse without an admitted operation.
    'index_and_store_write_authority',
    'isolated_daecore_home',
    'model_free_release',
)


@pytest.mark.parametrize('case', ['earlier-schema', 'changed-layout', 'retired-row-stamps'])
def test_a_rebuild_reuses_only_verified_inference(tmp_path, case):
    """Reuse verified vectors across a schema number change, retaining source history."""
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="freeform.md",
        body="# Notes\n\n" + ("Free-form notes with enough body for the classifier to stamp. " * 40) + "\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    seen: list[str] = []

    class _RecordingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), \
             mock.patch.object(embedders, "make_embedder", return_value=_RecordingEmbedder()), \
             mock.patch.object(classifier_role, "load_default", side_effect=AssertionError("classifier loaded")):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            return global_build.build_global_index(cfg, load_registry())

    revision_columns = "id, qrel_target_id, source_uid, revision_occurrence_id, passage_content_hash, updated_at"
    _build()
    before = read_pointer(cfg.index_path)
    assert before is not None
    conn = connections.open_db(cfg.index_path)
    try:
        previous = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
        counts = _chunks_by_workspace(cfg.index_path)
        metadata.set_meta(conn, "schema_version", str(schema.SCHEMA_VERSION - 1))
        # The layout before the file ledger has no ledger tables; reuse must not need them.
        conn.execute("DROP TABLE ledger_files")
        conn.execute("DROP TABLE ledger_workspaces")
        if case == "changed-layout":
            conn.execute("ALTER TABLE chunks ADD COLUMN unknown_layout TEXT")
        elif case == 'retired-row-stamps':
            for table in ('chunks', 'chunk_parents'):
                conn.execute(f"ALTER TABLE {table} ADD COLUMN projection_version TEXT NOT NULL DEFAULT 'corpus-projection.v1'")
                conn.execute(f"ALTER TABLE {table} ADD COLUMN geometry_version TEXT NOT NULL DEFAULT 'previous-geometry'")
            metadata.set_meta(conn, 'projection_identity_schema', schema.PROJECTION_IDENTITY_SCHEMA)
        conn.commit()
    finally:
        conn.close()
    assert previous and counts.get("ws-a", 0) >= 1

    seen.clear()
    result = _build()
    if case == "earlier-schema":
        assert not seen, "unchanged verified vectors must be reused"
        metrics = result['metrics']
        assert metrics['vectors_reused_candidate'] + metrics['vectors_reused_serving'] > 0
    else:
        assert any("Free-form notes" in text for text in seen)
    assert result["metrics"]["candidate_adopted"] is False
    after = read_pointer(cfg.index_path)
    assert after is not None and after.generation == before.generation + 1
    conn = connections.open_db(cfg.index_path)
    try:
        assert metadata.get_meta(conn, "schema_version") == str(schema.SCHEMA_VERSION)
        assert metadata.get_meta(conn, "facet_contract_version") is None
        assert metadata.get_meta(conn, "facet_semantic_sha256") is None
        assert metadata.get_meta(conn, 'projection_identity_schema') is None
        assert not {'projection_version', 'geometry_version'} & {
            row[1] for row in conn.execute('PRAGMA table_info(chunks)')}
        current = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
    finally:
        conn.close()
    assert _chunks_by_workspace(cfg.index_path) == counts
    assert current == previous, "an unchanged source keeps its revision and first-observed time"
