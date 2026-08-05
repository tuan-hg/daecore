from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

from daecore import storage
from daecore.config import loader
from daecore.config.schema import SourceConfig
from daecore.retrieval import indexer
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests.retrieval._workspace_manifest_support import (
    persist_workspace_manifest,
)


def test_serialize_rebuild_round_trips_every_source_field(tmp_path):
    sources = (
        SourceConfig(name="decisions", path="docs/decisions", glob="*.md", recursive=False),
        SourceConfig(
            name="rules",
            path="docs",
            glob="*.md",
            recursive=False,
            exclude_globs=("docs/decisions/x.md",),
        ),
        SourceConfig(
            name="maximal",
            path="docs/x",
            glob="*.md",
            recursive=True,
            reconstitute=True,
            parser_options={"k": "v", "n": 2},
            exclude_globs=("a/b.md", "c/[x].md"),
            purpose="answers the X intent",
            examples=("how do I X?", "where is Y?"),
            embedding_eligible=False,
        ),
        SourceConfig(name="globonly", path_glob="docs/**/*.md", recursive=False),
    )
    data = indexer._sources_to_manifest_data(sources)

    rebuilt = loader._build_config(
        json.loads(json.dumps(data)),
        None,
        tmp_path,
        trusted_source_provenance=True,
    )

    assert rebuilt.sources == sources


def test_manifest_hash_tamper_falls_back(tmp_path):
    index_path = persist_workspace_manifest(
        tmp_path,
        "ws-tamper",
        (SourceConfig(name="notes", path="docs", glob="*.md"),),
    )
    conn = storage.open_db(str(index_path))
    try:
        raw = json.loads(
            storage.get_meta(conn, indexer._ws_source_manifest_key("ws-tamper"))
        )
        raw["config"]["sources"][0]["path"] = "other"
        storage.set_meta(
            conn,
            indexer._ws_source_manifest_key("ws-tamper"),
            json.dumps(raw),
        )
        conn.commit()
    finally:
        conn.close()

    with mock.patch(
        "daecore.workspace.registry.load_registry",
        return_value=Registry(),
    ):
        assert indexer._workspace_config_from_manifest(
            "ws-tamper",
            tmp_path,
            index_path,
        ) is None


def test_verified_empty_manifest_remains_authoritatively_empty(tmp_path):
    index_path = persist_workspace_manifest(tmp_path, "ws-empty", ())

    config = indexer._workspace_config_from_manifest(
        "ws-empty",
        tmp_path,
        index_path,
    )

    assert config is not None
    assert config.sources == ()
    assert config.admission_report is not None


def test_manifest_reuse_requires_the_current_ignore_policy(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("# Guide\n", encoding="utf-8")
    index_path = persist_workspace_manifest(
        tmp_path,
        "ws-policy",
        (SourceConfig(name="docs", path="docs", glob="*.md"),),
    )
    (tmp_path / ".daecoreignore").write_text("docs/**\n", encoding="utf-8")
    entry = WorkspaceEntry(
        workspace_id="ws-policy",
        display_name="workspace",
        root_path=str(tmp_path),
        sources_origin="autodetect",
    )

    config = indexer._resolve_workspace_config(
        entry,
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        manifest_index_path=index_path,
    )

    assert config is not None
    assert config.sources == ()
    assert config.discovery_inventory is not None
    assert config.discovery_inventory.ignore_sha256 is not None


def test_publication_clears_stale_discovery_metadata_without_a_receipt(tmp_path):
    index_path = tmp_path / "index.db"
    conn = storage.open_db(str(index_path))
    try:
        storage.init_schema(conn)
        manifest_key = indexer._ws_source_manifest_key("ws")
        inventory_key = indexer._ws_discovery_inventory_key("ws")
        storage.set_meta(conn, manifest_key, "stale-manifest")
        storage.set_meta(conn, inventory_key, "stale-inventory")

        indexer._persist_workspace_discovery_metadata(
            conn,
            workspace_id="ws",
            config=SimpleNamespace(
                sources=(),
                admission_report=None,
                discovery=SimpleNamespace(cascade=True),
            ),
            toml_present=True,
        )

        assert storage.get_meta(conn, manifest_key) is None
        assert storage.get_meta(conn, inventory_key) is None
    finally:
        conn.close()
