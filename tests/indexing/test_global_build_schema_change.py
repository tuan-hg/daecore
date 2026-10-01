"""A served generation stamped with the previous schema version is rebuilt without reuse."""
from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

from daecore import storage
from daecore.config import load_config
from daecore.retrieval import embedders
from daecore.retrieval.build import facets, global_build
from daecore.storage.index_generations import read_pointer
from daecore.workspace.registry import load_registry, register_workspace
from tests._helpers.model_stubs import model_free_release_stack
from tests.indexing.test_global_build import (
    _DIM,
    _chunks_by_workspace,
    _entry,
    _make_workspace,
    _sync_stanzas,
)


@pytest.fixture(autouse=True)
def _model_io(monkeypatch):
    with model_free_release_stack(monkeypatch=monkeypatch):
        yield


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Index builds reach guarded writers that refuse without an admitted operation."""
    yield


def test_a_generation_stamped_with_the_previous_schema_version_is_rebuilt_from_scratch_with_its_revisions_kept(tmp_path):
    """The refresh after a schema change reuses no stamp or vector from the old
    generation, yet every unchanged source keeps its revision occurrence and
    first-observed time: the old generation is read for continuity, never seeded.

    Only the stored version stamp is rewound; the generation keeps the current
    column layout, so this proves the version gates of facet and vector reuse.
    Reading revisions out of the previous layout itself is covered by
    tests/indexing/build/test_previous_revisions.py.
    """
    from daecore.inference.classifier import FacetStamps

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

    class _RecordingEmbedder:
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), \
             mock.patch.object(embedders, "make_embedder", return_value=_RecordingEmbedder()), \
             mock.patch.object(facets, "_load_ingest_classifier", return_value=_CountingClassifier()):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            return global_build.build_global_index(cfg, load_registry())

    revision_columns = "source_uid, revision_occurrence_id, updated_at"
    _build()
    before = read_pointer(cfg.index_path)
    assert before is not None
    conn = storage.open_db(cfg.index_path)
    try:
        previous = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
        counts = _chunks_by_workspace(cfg.index_path)
        storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION - 1))
        conn.commit()
    finally:
        conn.close()
    assert previous and counts.get("ws-a", 0) >= 1

    calls["n"] = 0
    seen.clear()
    result = _build()
    assert calls["n"] > 0, "no facet stamp may be reused across the schema change"
    assert any("Free-form notes" in text for text in seen), "no vector may be reused across the schema change"
    assert result["metrics"]["candidate_adopted"] is False
    after = read_pointer(cfg.index_path)
    assert after is not None and after.generation == before.generation + 1
    conn = storage.open_db(cfg.index_path)
    try:
        assert storage.get_meta(conn, "schema_version") == str(storage.SCHEMA_VERSION)
        current = {tuple(row) for row in conn.execute(
            f"SELECT {revision_columns} FROM chunks WHERE memory_id IS NULL")}
    finally:
        conn.close()
    assert _chunks_by_workspace(cfg.index_path) == counts
    assert current == previous, "an unchanged source keeps its revision and first-observed time"
