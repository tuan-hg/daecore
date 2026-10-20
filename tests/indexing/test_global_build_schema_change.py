"""Schema upgrades retain only explicitly compatible inference and source history."""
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


@pytest.mark.parametrize('previous_schema,older_facets,reuse_facets,reuse_vectors', [
    (26, False, True, True), (25, False, False, False), (schema.SCHEMA_VERSION, True, False, True),
])
def test_a_rebuild_reuses_only_compatible_inference(tmp_path, previous_schema,
                                                 older_facets, reuse_facets, reuse_vectors):
    """Schema 26 has the same inference layout as 27; other old layouts do not
    have an admitted reuse contract. Neither old descriptor is seeded, and
    unchanged sources retain their revision occurrence and first-observed time.

    Only the stored version stamps are rewound; the generation keeps the current
    column layout, so this proves the version gates of facet and vector reuse.
    A previous facet contract requires reclassification but keeps compatible
    vectors. Reading revisions out of the previous layout itself is covered by
    tests/indexing/build/test_previous_revisions.py.
    """
    from daecore.inference.roles.classifier import FacetStamps

    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="freeform.md",
        body="# Notes\n\n" + ("Free-form notes with enough body for the classifier to stamp. " * 40) + "\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    calls = {"n": 0}
    seen: list[str] = []

    class _CountingClassifier:
        version = "stub@1"
        tau_version = "stub-tau"

        def classify_batch(self, texts, *, on_progress=None):
            calls["n"] += len(texts)
            return [
                FacetStamps(content_types=("mechanism",), posteriors={"mechanism": 0.7},
                            classifier_version="stub@1", tau_version="stub-tau")
                for _ in texts
            ]

    class _RecordingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), \
             mock.patch.object(embedders, "make_embedder", return_value=_RecordingEmbedder()), \
             mock.patch.object(classifier_role, "load_default", return_value=_CountingClassifier()):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            return global_build.build_global_index(cfg, load_registry())

    revision_columns = "source_uid, revision_occurrence_id, updated_at"
    _build()
    before = read_pointer(cfg.index_path)
    assert before is not None
    conn = connections.open_db(cfg.index_path)
    try:
        previous = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
        counts = _chunks_by_workspace(cfg.index_path)
        current_facets = metadata.get_meta(conn, "facet_contract_version")
        metadata.set_meta(conn, "schema_version", str(previous_schema))
        if older_facets:
            # An index stamped under the previous grouping rules.
            metadata.set_meta(conn, "facet_contract_version", str(int(current_facets) - 1))
            metadata.set_meta(conn, "facet_semantic_sha256", "0" * 64)
        conn.commit()
    finally:
        conn.close()
    assert previous and counts.get("ws-a", 0) >= 1

    calls["n"] = 0
    seen.clear()
    result = _build()
    if reuse_facets:
        assert calls["n"] == 0, "unchanged compatible facet stamps must be reused"
        assert result['metrics']['facets_reused'] > 0
    else:
        assert calls["n"] > 0
    if reuse_vectors:
        assert not seen, "unchanged compatible vectors must be reused"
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
        assert metadata.get_meta(conn, "facet_contract_version") == current_facets
        current = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
    finally:
        conn.close()
    assert _chunks_by_workspace(cfg.index_path) == counts
    assert current == previous, "an unchanged source keeps its revision and first-observed time"
