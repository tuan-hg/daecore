from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import Config
from daecore.retrieval.build import global_build, workspace_build
from daecore.storage.index import chunk_projection, connections, metadata
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
from tests._helpers.chunks import make_chunk, project_chunks


def _config(root: Path, db: Path) -> Config:
    return Config(
        repo_root=root,
        config_path=None,
        index_path=db,
        embedder_model="BAAI/bge-base-en-v1.5",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        sources=(),
    )


def _seed_populated_index(db: Path) -> None:
    conn = connections.open_db(db)
    try:
        chunk_projection.init_schema(conn, embed_dim=768)
        chunk = make_chunk(
            "content",
            source="lessons",
            source_path="lessons/one.md",
            section_path="One",
        )
        project_chunks([chunk], source_name="lessons")
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.0] * 768, now_epoch=0)
        metadata.set_meta(conn, "embedder_model", "BAAI/bge-base-en-v1.5")
        metadata.set_meta(conn, "embedder_dim", "768")
        conn.commit()
    finally:
        conn.close()


def test_scoped_refresh_planner_never_stages_a_missing_bundle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db = tmp_path / "index.db"
    _seed_populated_index(db)
    entries = (
        SimpleNamespace(workspace_id="ws-a", disabled=False),
        SimpleNamespace(workspace_id="ws-b", disabled=False),
    )
    registry = SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )

    def _unexpected_stage(_model: str) -> None:
        raise AssertionError("planner must remain read-only")

    monkeypatch.setattr(
        "daecore.retrieval.build.identity.embedding_semantic_sha256_for_config",
        lambda _config: "e" * 64,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.identity.resolve_staged_embedder_bundle",
        lambda _model: None,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.identity.stage_embedder_bundle",
        _unexpected_stage,
    )

    assert workspace_build.workspace_refresh_requires_global(
        _config(tmp_path, db),
        registry,
        "ws-a",
    )


@pytest.mark.parametrize("old_resolver_contract", [None, "2"])
def test_scoped_refresh_requires_exact_embedding_and_geometry_identity(
    tmp_path: Path,
    monkeypatch,
    old_resolver_contract,
) -> None:
    db = tmp_path / "index.db"
    _seed_populated_index(db)
    geometry = character_geometry()
    conn = connections.open_db(db)
    try:
        stamp_build_contract_meta(conn, geometry)
    finally:
        conn.close()
    entries = (
        SimpleNamespace(workspace_id="ws-a", disabled=False),
        SimpleNamespace(workspace_id="ws-b", disabled=False),
    )
    registry = SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.identity.embedding_semantic_sha256_for_config",
        lambda _config: "e" * 64,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.identity.resolve_staged_embedder_bundle",
        lambda _model: tmp_path,
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.identity.passage_geometry_for_config",
        lambda _config, **_kwargs: geometry,
    )
    monkeypatch.setattr(
        global_build,
        "resolve_rebuild_source",
        lambda _base: (db, False),
    )

    config = _config(tmp_path, db)
    assert workspace_build.workspace_refresh_requires_global(config, registry, "ws-a")
    conn = connections.open_db(db)
    try:
        metadata.set_meta(conn, "embedding_semantic_sha256", "e" * 64)
        conn.commit()
    finally:
        conn.close()
    with monkeypatch.context() as reads_only:
        # The planner runs before operation admission, so it only reads.
        reads_only.setattr(connections, "open_db", lambda *_args, **_kwargs: pytest.fail(
            "the refresh planner opened the index for writing"))
        assert not workspace_build.workspace_refresh_requires_global(config, registry, "ws-a")
    conn = connections.open_db(db)
    try:
        if old_resolver_contract is None:
            metadata.delete_meta(conn, "resolver_contract_version")
        else:
            metadata.set_meta(conn, "resolver_contract_version", old_resolver_contract)
        conn.commit()
    finally:
        conn.close()
    assert workspace_build.workspace_refresh_requires_global(config, registry, "ws-a")
