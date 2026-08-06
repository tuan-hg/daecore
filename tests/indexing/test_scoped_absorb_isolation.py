"""Scoped rebuild isolation for chunks, vectors, and ingestion evidence."""
from __future__ import annotations

import os
from unittest import mock

import pytest

from daecore import storage
from daecore.retrieval.indexer import build_workspace_index
from daecore.workspace.registry import Registry
from tests._helpers.chunk_geometry import character_geometry
from tests.indexing.test_scoped_absorb import (
    _load_config,
    _make_entry,
    _make_ws_root,
    _patch_classifier,
    _patch_embedder,
    _seed_index,
)


def test_scoped_update_leaves_other_workspace_bytes_and_report_unchanged(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
    root_a = _make_ws_root(
        tmp_path,
        "ws-a",
        "# Alpha\n\nOriginal alpha content that will be replaced.\n",
    )
    root_b = _make_ws_root(
        tmp_path,
        "ws-b",
        "# Beta\n\nBeta workspace content that must survive the scoped update.\n",
    )
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")

    before = storage.open_db(str(index_path))
    try:
        ws_b_ids = {
            row["id"]
            for row in before.execute(
                "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
            )
        }
        ws_b_vectors = {
            row["rowid"]: bytes(row["embedding"])
            for row in before.execute(
                "SELECT vc.rowid, vc.embedding FROM vec_chunks vc "
                "JOIN chunks c ON c.rowid = vc.rowid "
                "WHERE c.workspace_id = 'ws-b'"
            )
        }
        ws_a_report = storage.verify_ingestion_report(
            before,
            "ws-a",
        ).report_sha256
        ws_b_report = storage.verify_ingestion_report(
            before,
            "ws-b",
        ).report_sha256
    finally:
        before.close()
    assert ws_b_ids

    (root_a / "docs" / "main.md").write_text(
        "# Alpha Updated\n\nCompletely new alpha content after the update.\n",
        encoding="utf-8",
    )
    registry = Registry(workspaces=(
        _make_entry("ws-a", root_a),
        _make_entry("ws-b", root_b),
    ))
    config = _load_config(root_a, index_path)
    with _patch_embedder(seed=42), _patch_classifier(), mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        result = build_workspace_index(config, registry, "ws-a")

    assert result.get("scoped") is True
    after = storage.open_db(str(index_path))
    try:
        ws_a_contents = [
            row["content"]
            for row in after.execute(
                "SELECT content FROM chunks WHERE workspace_id = 'ws-a'"
            )
        ]
        assert any("Updated" in content for content in ws_a_contents)
        assert {
            row["id"]
            for row in after.execute(
                "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
            )
        } == ws_b_ids
        assert {
            row["rowid"]: bytes(row["embedding"])
            for row in after.execute(
                "SELECT vc.rowid, vc.embedding FROM vec_chunks vc "
                "JOIN chunks c ON c.rowid = vc.rowid "
                "WHERE c.workspace_id = 'ws-b'"
            )
        } == ws_b_vectors
        assert storage.verify_ingestion_report(
            after,
            "ws-a",
        ).report_sha256 != ws_a_report
        assert storage.verify_ingestion_report(
            after,
            "ws-b",
        ).report_sha256 == ws_b_report
    finally:
        after.close()


def test_scoped_update_projects_oversized_parent_with_bounded_children(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
    root_a = _make_ws_root(tmp_path, "ws-a", "# Alpha\n\nShort alpha content.\n")
    root_b = _make_ws_root(tmp_path, "ws-b", "# Beta\n\nShort beta content.\n")
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    geometry = character_geometry(limit=128)

    with mock.patch(
        "daecore.retrieval.build.identity.passage_geometry_for_config",
        return_value=geometry,
    ):
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")
        (root_a / "docs" / "main.md").write_text(
            "# Alpha\n\n" + ("bounded passage content " * 60) + "\n",
            encoding="utf-8",
        )
        registry = Registry(
            workspaces=(
                _make_entry("ws-a", root_a),
                _make_entry("ws-b", root_b),
            )
        )
        config = _load_config(root_a, index_path)
        with _patch_embedder(seed=42), _patch_classifier(), mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            result = build_workspace_index(config, registry, "ws-a")

    assert result.get("scoped") is True
    conn = storage.open_db(str(index_path))
    try:
        parent = conn.execute(
            "SELECT id, content FROM chunk_parents WHERE workspace_id = 'ws-a'"
        ).fetchone()
        passages = conn.execute(
            "SELECT content, parent_id, passage_ordinal, passage_count "
            "FROM chunks WHERE workspace_id = 'ws-a' ORDER BY passage_ordinal"
        ).fetchall()
        assert conn.execute(
            "SELECT COUNT(*) FROM chunk_parents WHERE workspace_id = 'ws-b'"
        ).fetchone()[0] == 0
    finally:
        conn.close()

    assert parent is not None
    assert len(passages) > 1
    assert all(len(row["content"]) <= geometry.max_total_tokens for row in passages)
    assert {row["parent_id"] for row in passages} == {parent["id"]}
    assert [row["passage_ordinal"] for row in passages] == list(range(len(passages)))
    assert {row["passage_count"] for row in passages} == {len(passages)}
    assert "bounded passage content" in parent["content"]


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    yield
