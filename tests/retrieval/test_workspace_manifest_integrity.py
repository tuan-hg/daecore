from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

from daecore.config import SourceConfig, config_from_source_payload
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery
from daecore.retrieval.workspace_resolution import configured_source_entries
from daecore.storage.index import chunk_projection, connections, metadata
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
            parser_options={"k": "v", "n": 2},
            exclude_globs=("a/b.md", "c/[x].md"),
            sealed=True,
            sealed_globs=("docs/x/old/*.md",),
        ),
        SourceConfig(name="globonly", path_glob="docs/**/*.md", recursive=False),
    )
    data = workspace_resolution.sources_to_manifest_data(sources)

    rebuilt = config_from_source_payload(
        json.loads(json.dumps(data)),
        repo_root=tmp_path,
        trusted_provenance=True,
    )

    assert rebuilt.sources == sources


def test_a_manifest_from_an_earlier_release_still_loads(tmp_path):
    # Published generations keep the source fields their release wrote,
    # including ones a later release dropped; serving must not lose them.
    sources = (SourceConfig(name="notes", path="docs", glob="*.md"),)
    data = workspace_resolution.sources_to_manifest_data(sources)
    for source in data["sources"]:
        source.update(purpose="answers X", examples=["how?"], embedding_eligible=True)

    rebuilt = config_from_source_payload(data, repo_root=tmp_path, trusted_provenance=True)

    assert rebuilt.sources == sources


def test_manifest_hash_tamper_falls_back(tmp_path):
    index_path = persist_workspace_manifest(
        tmp_path,
        "ws-tamper",
        (SourceConfig(name="notes", path="docs", glob="*.md"),),
    )
    conn = connections.open_db(str(index_path))
    try:
        raw = json.loads(
            metadata.get_meta(conn, workspace_resolution.ws_source_manifest_key("ws-tamper"))
        )
        raw["config"]["sources"][0]["path"] = "other"
        metadata.set_meta(
            conn,
            workspace_resolution.ws_source_manifest_key("ws-tamper"),
            json.dumps(raw),
        )
        conn.commit()
    finally:
        conn.close()

    with mock.patch(
        "daecore.workspace.registry.load_registry",
        return_value=Registry(),
    ):
        assert workspace_resolution._workspace_config_from_manifest(
            "ws-tamper",
            tmp_path,
            index_path,
        ) is None


def test_verified_empty_manifest_remains_authoritatively_empty(tmp_path):
    index_path = persist_workspace_manifest(tmp_path, "ws-empty", ())

    config = workspace_resolution._workspace_config_from_manifest(
        "ws-empty",
        tmp_path,
        index_path,
    )

    assert config is not None
    assert config.sources == ()
    assert config.admission_report is not None


def test_manifest_reuse_requires_the_current_policy_hash(tmp_path, monkeypatch):
    # The persisted manifest records the policy identity it was built under
    # (this fixture stores None); the workspace's CURRENT stanza policy hash
    # differs, so the pinned source set must be re-derived under the current
    # composed ignore layers — which exclude everything under docs/.
    from daecore.workspace.registry import register_workspace
    from tests._authority_fixtures import write_authority

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text("# Guide\n", encoding="utf-8")
    index_path = persist_workspace_manifest(
        repo,
        "ws-policy",
        (SourceConfig(name="docs", path="docs", glob="*.md"),),
    )
    entry = WorkspaceEntry(
        workspace_id="ws-policy",
        display_name="workspace",
        root_path=str(repo),
    )
    register_workspace(entry)
    write_authority(
        home,
        workspace_ids=("ws-policy",),
        stanza_bodies={
            "ws-policy": (
                '[workspace."ws-policy".ignore]\npatterns = ["docs/**"]'
            ),
        },
    )

    config = workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        manifest_index_path=index_path,
    )

    assert config is not None
    assert config.sources == ()
    assert config.discovery_inventory is not None
    assert config.discovery_inventory.ignore_sha256 == config.policy_hash


def test_publication_pins_declared_sources_without_a_discovery_receipt(tmp_path):
    index_path = tmp_path / "index.db"
    conn = connections.open_db(str(index_path))
    try:
        chunk_projection.init_schema(conn)
        manifest_key = workspace_resolution.ws_source_manifest_key("ws")
        inventory_key = discovery.ws_discovery_inventory_key("ws")
        metadata.set_meta(conn, manifest_key, "stale-manifest")
        metadata.set_meta(conn, inventory_key, "stale-inventory")

        source = SourceConfig(
            name="declared",
            path="docs",
            glob="*.md",
        )
        workspace_resolution.persist_workspace_source_metadata(
            conn,
            workspace_id="ws",
            config=SimpleNamespace(
                sources=(source,),
                admission_report=None,
                discovery=SimpleNamespace(cascade=False),
            ),
        )

        manifest = json.loads(metadata.get_meta(conn, manifest_key))
        assert manifest["config"]["sources"][0]["name"] == "declared"
        assert manifest["admission_report"] is None
        assert metadata.get_meta(conn, inventory_key) is None
    finally:
        conn.close()


def test_configured_sources_use_the_published_manifest_without_reading_authority(
    tmp_path,
    monkeypatch,
):
    index_path = persist_workspace_manifest(
        tmp_path,
        "ws-applied",
        (
            SourceConfig(
                name="published",
                path="docs",
                glob="*.md",
            ),
        ),
    )
    registry = Registry((WorkspaceEntry(
        workspace_id="ws-applied",
        display_name="Applied workspace",
        root_path=str(tmp_path),
    ),))
    monkeypatch.setattr(
        "daecore.retrieval.workspace_resolution._cached_authority_document",
        lambda: (_ for _ in ()).throw(AssertionError("authority must stay unread")),
    )

    entries = configured_source_entries(
        SimpleNamespace(
            index_path=index_path,
            repo_root=tmp_path,
            sources=(),
            is_global=True,
        ),
        registry=registry,
    )

    assert [(entry.workspace_id, entry.source.name) for entry in entries] == [
        ("ws-applied", "published"),
    ]


def test_existing_generation_never_falls_through_to_live_authority_sources(
    tmp_path,
    monkeypatch,
):
    index_path = tmp_path / 'index.db'
    conn = connections.open_db(str(index_path))
    try:
        chunk_projection.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    registry = Registry((WorkspaceEntry(
        workspace_id='ws-missing-manifest',
        display_name='Pending workspace',
        root_path=str(tmp_path),
    ),))
    monkeypatch.setattr(
        'daecore.retrieval.workspace_resolution._cached_authority_document',
        lambda: (_ for _ in ()).throw(
            AssertionError('live authority must stay unread')
        ),
    )

    entries = configured_source_entries(
        SimpleNamespace(
            index_path=index_path,
            repo_root=tmp_path,
            sources=(),
            is_global=True,
        ),
        registry=registry,
    )

    assert entries == ()


def _pinned_workspace(tmp_path, monkeypatch, *, pinned_under_current_policy):
    """A registered source-less workspace with a persisted manifest."""
    from daecore.config import resolve_workspace_policy
    from daecore.retrieval.workspace_resolution import _cached_authority_document
    from daecore.workspace.registry import register_workspace
    from tests._authority_fixtures import write_authority

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text("# Guide\n", encoding="utf-8")
    entry = WorkspaceEntry(
        workspace_id="ws-pinned", display_name="workspace", root_path=str(repo),
    )
    register_workspace(entry)
    write_authority(home, workspace_ids=("ws-pinned",), stanza_bodies={
        'ws-pinned': '[workspace."ws-pinned".archive]\nlive_globs = ["docs/archived/guide.md"]\n',
    })
    policy_hash = resolve_workspace_policy(
        _cached_authority_document(), "ws-pinned",
    ).policy_hash
    index_path = persist_workspace_manifest(
        repo,
        "ws-pinned",
        (SourceConfig(name="docs", path="docs", glob="*.md"),),
        ignore_sha256=policy_hash if pinned_under_current_policy else "stale",
    )
    return entry, index_path


def test_manifest_only_resolution_returns_the_build_pinned_source_set(
    tmp_path, monkeypatch,
):
    entry, index_path = _pinned_workspace(
        tmp_path, monkeypatch, pinned_under_current_policy=True,
    )

    config = workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        manifest_index_path=index_path,
        manifest_only=True,
    )

    assert config is not None
    assert [source.path for source in config.sources] == ["docs"]
    assert config.archive.live_globs == ('docs/archived/guide.md',)


def test_manifest_only_resolution_refuses_to_walk_on_a_manifest_miss(
    tmp_path, monkeypatch,
):
    """A no-embed discovery walk over-admits relative to the build; a caller
    comparing the tree against the build's rows must get nothing rather
    than a superset."""
    entry, index_path = _pinned_workspace(
        tmp_path, monkeypatch, pinned_under_current_policy=False,
    )
    walked = []
    monkeypatch.setattr(
        workspace_resolution, "autodetect_workspace_config",
        lambda *args, **kwargs: walked.append(args) or None,
    )

    assert workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        manifest_index_path=index_path,
        manifest_only=True,
    ) is None
    assert walked == []
