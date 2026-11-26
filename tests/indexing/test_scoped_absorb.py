"""Integration tests for `build_workspace_index` — scoped per-workspace absorb.

All tests use a mocked embedder (deterministic small numpy vectors) and a
no-op classifier so no real model loads. The real sqlite/storage path runs
so the delete+insert isolation guarantee is actually exercised.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.retrieval.build import discovery
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build.discovery import EmptyRebuildError
from daecore.retrieval.rebuild import build_global_index, build_workspace_index
from daecore.storage.index import chunk_projection, connections, metadata, model_policy

# Builds (global AND scoped — build_workspace_index VACUUM-INTO-copies the
# serving generation and commits via pointer flip) install generationally:
# the bare logical index.db filename is never written, so existence checks
# must go through the pointer. Reads in this module already self-resolve via
# connections.open_db.
from daecore.storage.index.generations import index_exists
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.model_stubs import model_free_release_stack

# Run every test in this module under the registered store+index write capability; index builds and
# store seeding reach guarded writers that refuse without an admitted operation.
pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')

# Default model is daecore/embeddinggemma-300m-memory-ft-v2 → 768d
_MODEL = "daecore/embeddinggemma-300m-memory-ft-v2"
_DIM = model_policy.infer_embed_dim(_MODEL)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeEmbedder:
    """Yields deterministic dim-correct vectors without loading ONNX."""

    def __init__(self, dim: int = _DIM, seed: int = 0):
        self._dim = dim
        self._seed = seed

    def embed(self, texts, batch_size=None, parallel=None):
        rng = np.random.default_rng(self._seed)
        for _ in texts:
            vec = rng.random(self._dim).astype(np.float32)
            # Normalise so cosine sim works
            vec /= np.linalg.norm(vec) + 1e-9
            yield vec

    def close(self):
        """This test embedder owns no native allocation."""


def _make_ws_root(tmp_path: Path, name: str, body: str) -> Path:
    """Create a minimal workspace root with one doc (sources live in stanzas)."""
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "main.md").write_text(body, encoding="utf-8")
    return root


def _make_entry(workspace_id: str, root: Path) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=workspace_id,
        display_name=workspace_id,
        root_path=str(root),
    )


def _persist_registry_and_stanzas(
    registry: Registry, overrides: dict[str, str] | None = None,
) -> None:
    """Mirror the in-memory registry on disk with one stanza per workspace.

    Every workspace gets the declared-docs stanza unless ``overrides``
    supplies its body ('' = a source-less, discovery-only stanza).
    """
    from daecore.workspace.registry import save_registry
    from tests._authority_fixtures import docs_source_stanza, write_stanzas

    save_registry(registry)
    bodies = {
        entry.workspace_id: docs_source_stanza(entry.workspace_id)
        for entry in registry.workspaces
    }
    bodies.update(overrides or {})
    write_stanzas(bodies)


def _load_config(root: Path, index_path: Path) -> object:
    """Load a global Config pointed at our temp index."""
    from daecore.config import load_config
    cfg = load_config(repo_root=root)
    import dataclasses
    return dataclasses.replace(
        cfg,
        index_path=index_path,
        embedder_model=_MODEL,
        is_global=True,
    )


@contextmanager
def _patch_embedder(seed: int = 0, *, geometry=None):
    """Keep valid staged identity and deterministic inference for each build."""
    with model_free_release_stack(geometry=geometry), mock.patch(
        "daecore.retrieval.embedders.make_embedder",
        return_value=_FakeEmbedder(dim=_DIM, seed=seed),
    ):
        yield


def _seed_index(index_path: Path, root_a: Path, ws_a: str,
                root_b: Path, ws_b: str, *, geometry=None) -> None:
    """Build a two-workspace index by calling build_global_index."""
    entry_a = _make_entry(ws_a, root_a)
    entry_b = _make_entry(ws_b, root_b)
    registry = Registry(workspaces=(entry_a, entry_b))
    _persist_registry_and_stanzas(registry)
    cfg = _load_config(root_a, index_path)
    with _patch_embedder(seed=1, geometry=geometry):
        with mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            build_global_index(cfg, registry)


# ---------------------------------------------------------------------------
# Test 1: fallback → full rebuild
# ---------------------------------------------------------------------------

class TestFallbacksToFullRebuild:
    """build_workspace_index falls back to build_global_index when safe
    conditions for a scoped update are not met."""

    def _sentinel_rebuild(self, called_flag):
        """Return a function that sets called_flag[0]=True and returns a stub."""
        def _fn(config, registry, **kwargs):
            called_flag[0] = True
            return {"chunk_count": 0, "workspaces": 0}
        return _fn

    def test_default_full_rebuild_recovers_missing_shared_payloads(self, tmp_path, monkeypatch):
        from contextlib import closing

        from daecore.storage.index.payloads import verify_payloads

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        root_a = _make_ws_root(tmp_path, 'ws-a', '# A\n\nSource alpha remains available.\n')
        root_b = _make_ws_root(tmp_path, 'ws-b', '# B\n\nSource beta remains available.\n')
        index_path = tmp_path / 'home' / 'index.db'
        index_path.parent.mkdir(parents=True, exist_ok=True)
        _seed_index(index_path, root_a, 'ws-a', root_b, 'ws-b')
        with closing(connections.open_db_readonly(index_path, allow_wal=True)) as conn:
            catalog = conn.payloads.catalog.path
            before = {row[0] for row in conn.execute('SELECT id FROM chunks')}
        catalog.unlink()
        registry = Registry(workspaces=(_make_entry('ws-a', root_a), _make_entry('ws-b', root_b)))
        with _patch_embedder(seed=1):
            build_global_index(_load_config(root_a, index_path), registry)
        with closing(connections.open_db_readonly(index_path, allow_wal=True)) as conn:
            assert conn.payloads.catalog.path != catalog
            assert {row[0] for row in conn.execute('SELECT id FROM chunks')} == before
            verify_payloads(conn)

    def test_index_absent_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nContent alpha.\n")
        entry_a = _make_entry("ws-a", root_a)
        root_b = _make_ws_root(tmp_path, "ws-b", "# B\n\nContent beta.\n")
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))

        index_path = tmp_path / "home" / "index.db"
        # index_path does NOT exist yet
        cfg = _load_config(root_a, index_path)

        called = [False]
        with mock.patch("daecore.retrieval.rebuild.build_global_index",
                        side_effect=self._sentinel_rebuild(called)):
            with _patch_embedder():
                build_workspace_index(cfg, registry, "ws-a")

        assert called[0], "should have fallen back to build_global_index"

    def test_unpopulated_index_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nContent alpha.\n")
        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        empty = Registry(workspaces=())
        _persist_registry_and_stanzas(empty)
        with _patch_embedder():
            build_global_index(_load_config(root_a, index_path), empty)
        assert index_exists(index_path)
        registry = Registry(workspaces=(_make_entry("ws-a", root_a),))
        _persist_registry_and_stanzas(registry)

        called = [False]
        with mock.patch("daecore.retrieval.rebuild.build_global_index",
                        side_effect=self._sentinel_rebuild(called)):
            with _patch_embedder():
                build_workspace_index(_load_config(root_a, index_path), registry, "ws-a")

        assert called[0], "an index without rows should fall back to build_global_index"

    def test_embedder_mismatch_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nContent alpha.\n")
        root_b = _make_ws_root(tmp_path, "ws-b", "# B\n\nContent beta.\n")

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed a 2-workspace index with model X
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")
        assert index_exists(index_path)

        # Now build_workspace_index with a DIFFERENT embedder model
        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))

        import dataclasses

        from daecore.config import load_config
        cfg_base = load_config(repo_root=root_a)
        cfg_mismatched = dataclasses.replace(
            cfg_base,
            index_path=index_path,
            embedder_model="BAAI/bge-small-en-v1.5",  # different model
            is_global=True,
        )

        overrides = {"ws-a": cfg_mismatched}
        from daecore.retrieval.rebuild import rebuild_index

        with mock.patch(
            "daecore.retrieval.rebuild.build_global_index",
            return_value={"status": "rebuilt"},
        ) as rebuild:
            with _patch_embedder():
                rebuild_index(
                    cfg_mismatched,
                    registry,
                    workspace_id="ws-a",
                    workspace_config_overrides=overrides,
                )

        rebuild.assert_called_once_with(
            cfg_mismatched,
            registry,
            workspace_config_overrides=overrides,
            # Operator absorb stays non-preemptible through the fallback: a
            # concurrent manual refresh must not silently cancel it.
            yield_to_manual_priority=False,
        )


# ---------------------------------------------------------------------------
# Test 3: manifest written for toml-less targets
# ---------------------------------------------------------------------------

class TestManifestWritten:
    """A toml-less workspace write workspace_source_manifest:<id> meta."""

    def test_toml_less_workspace_writes_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")

        # ws-anchor declares stanza sources; ws-sourceless has none
        # (pure convention discovery).
        root_anchor = _make_ws_root(
            tmp_path, "ws-anchor",
            "# Anchor\n\nAnchor workspace content.\n",
        )
        root_toml_less = tmp_path / "ws-sourceless"
        root_toml_less.mkdir(parents=True, exist_ok=True)
        docs_tl = root_toml_less / "docs"
        docs_tl.mkdir(exist_ok=True)
        (docs_tl / "doc.md").write_text(
            "# Source Less\n\nThis workspace declares no stanza sources.\n",
            encoding="utf-8",
        )

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed: build initial two-workspace index (anchor + source-less)
        entry_anchor = _make_entry("ws-anchor", root_anchor)
        entry_tl = _make_entry("ws-sourceless", root_toml_less)
        registry = Registry(workspaces=(entry_anchor, entry_tl))
        _persist_registry_and_stanzas(registry, {"ws-sourceless": ""})
        cfg_anchor = _load_config(root_anchor, index_path)

        with _patch_embedder(seed=1), mock.patch(
            'daecore.retrieval.build.discovery.validated_discovery_inventory',
            wraps=discovery.validated_discovery_inventory,
        ) as global_validate:
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                build_global_index(cfg_anchor, registry)
        assert global_validate.call_count == 2, (
            'each discovery workspace is revalidated once, immediately before '
            'the generation pointer flip; pure drift publishes with a note '
            'instead of discarding, so the former mid-build re-check is gone'
        )

        assert index_exists(index_path)

        # Now do a scoped re-absorb of ws-sourceless via build_workspace_index
        # We patch resolve_workspace_config to return a minimal autodetect config
        # so we don't need the real admission cascade to run.
        import dataclasses

        from daecore.config import load_config as _lc

        # Build a minimal config for the source-less workspace pointing at its docs
        toml_less_cfg = _lc(repo_root=root_toml_less)
        # Redirect sources path to the toml-less docs
        from daecore.admission.receipt import receipt_for_workspace

        admission_report = receipt_for_workspace(
            root_toml_less,
            capture_content_snapshot=True,
        )
        from daecore.retrieval.workspace_resolution import (
            sources_from_admission_report,
        )

        toml_less_cfg = dataclasses.replace(
            toml_less_cfg,
            workspace_id="ws-sourceless",
            repo_root=root_toml_less,
            embedder_model=_MODEL,
            is_global=False,
            sources=sources_from_admission_report(admission_report),
            discovery_inventory=admission_report.discovery_inventory,
            admission_report=admission_report,
            discovery_content_snapshot_store=admission_report.content_snapshot_store,
        )
        toml_less_cfg = discovery.freeze_build_source_plan(toml_less_cfg)

        def _fake_resolve(entry, *, embedder_model, freeze_inputs=False,
                          manifest_index_path=None):
            if entry.workspace_id == "ws-sourceless":
                return toml_less_cfg
            return None

        with mock.patch("daecore.retrieval.workspace_resolution.resolve_workspace_config",
                        side_effect=_fake_resolve), mock.patch(
            'daecore.retrieval.build.discovery.validated_discovery_inventory',
            wraps=discovery.validated_discovery_inventory,
        ) as scoped_validate:
            with _patch_embedder(seed=2):
                with mock.patch.dict(os.environ):
                    os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                    build_workspace_index(cfg_anchor, registry, "ws-sourceless")
        assert scoped_validate.call_count == 1, (
            'scoped publication revalidates once, immediately before its '
            'pointer flip'
        )

        # The toml-less workspace should have written a manifest meta key
        # (because root_toml_less has no daecore.toml)
        conn_m = connections.open_db(str(index_path))
        manifest_key = "workspace_source_manifest:ws-sourceless"
        manifest_val = metadata.get_meta(conn_m, manifest_key)
        inventory_key = "workspace_discovery_inventory:ws-sourceless"
        inventory_val = metadata.get_meta(conn_m, inventory_key)
        conn_m.close()

        assert manifest_val is not None, (
            f"expected manifest key '{manifest_key}' to be written to daecore_meta"
        )
        import json
        parsed = json.loads(manifest_val)
        assert set(parsed) == {"config", "admission_report", "payload_sha256"}
        assert parsed["config"]["sources"]
        assert parsed["admission_report"]["discovery_inventory"]["complete"] is True
        assert inventory_val is not None, (
            f"expected discovery inventory key '{inventory_key}' to be written"
        )
        inventory = json.loads(inventory_val)
        assert inventory['complete'] is True
        assert any(
            item['path'] == 'docs/doc.md'
            for item in inventory['candidates']
        )


# ---------------------------------------------------------------------------
# Test 4: scoped absorb must NOT delete origin-memory rows
# ---------------------------------------------------------------------------

class TestScopedAbsorbPreservesMemoryRows:
    """build_workspace_index must not delete memory rows whose origin
    workspace_id matches the target workspace.

    Memory records are projected into `chunks` carrying the record's ORIGIN
    workspace_id (memory/index_projection.py:105). The scoped path's surgical
    delete previously used an unscoped `WHERE workspace_id = ?`, which caught
    those memory rows and deleted them — but the scoped path never re-projects
    memory (the full refresh / outbox hook own that path), so the rows were
    silently lost until the next full rebuild. The fix adds `AND memory_id IS
    NULL` to restrict the delete to corpus rows only.
    """

    def test_scoped_absorb_preserves_origin_memory_rows(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")

        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content.\n",
        )
        root_b = _make_ws_root(
            tmp_path, "ws-b",
            "# Beta\n\nBeta workspace content.\n",
        )

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Build a real two-workspace index so the scoped path is eligible
        #    (it falls back to full rebuild when the index is absent or empty).
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")
        assert index_exists(index_path)

        # 2. Seed a MEMORY row tagged with ws-a's workspace_id directly into
        #    the live index, through the same record_to_chunk projection the
        #    outbox uses (the writer accepts only fully projected rows).
        from daecore.memory.index_projection import record_to_chunk
        from tests._helpers.records import make_record

        record = make_record(
            'This is a seeded memory record for ws-a.',
            workspace_id='ws-a',  # origin workspace — the target we will absorb
        )
        memory_id = record.id
        mem_chunk = record_to_chunk(record)
        rng = np.random.default_rng(99)
        mem_embedding = (rng.random(_DIM).astype(np.float32)).tolist()

        conn_seed = connections.open_db(str(index_path))
        chunk_projection.upsert_memory_chunk(
            conn_seed,
            chunk=mem_chunk,
            embedding=mem_embedding,
            now_epoch=int(time.time()),
        )
        conn_seed.commit()
        conn_seed.close()

        # Confirm the row was written before running the scoped absorb.
        conn_pre = connections.open_db(str(index_path))
        pre_count = conn_pre.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id = ?", (memory_id,)
        ).fetchone()[0]
        conn_pre.close()
        assert pre_count == 1, "memory row must exist before scoped absorb"

        # 3. Run build_workspace_index for ws-a (the same workspace the memory
        #    row is tagged to).
        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)

        with _patch_embedder(seed=7):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                result = build_workspace_index(cfg, registry, "ws-a")

        assert result.get("scoped") is True, "expected scoped path to be taken"

        # 4. Assert the memory row STILL EXISTS after the scoped absorb.
        conn_post = connections.open_db(str(index_path))
        post_count = conn_post.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id = ?", (memory_id,)
        ).fetchone()[0]
        conn_post.close()

        assert post_count == 1, (
            "memory row must survive a scoped absorb of its origin workspace — "
            "the scoped delete must exclude memory rows (memory_id IS NULL guard)"
        )


def _memory_rows(index_path: Path) -> list[tuple]:
    conn = connections.open_db(str(index_path))
    try:
        return [tuple(row) for row in conn.execute(
            "SELECT * FROM chunks WHERE memory_id IS NOT NULL ORDER BY id")]
    finally:
        conn.close()


def _citation_statuses(index_path: Path) -> list[str]:
    conn = connections.open_db(str(index_path))
    try:
        return [row[0] for row in conn.execute("SELECT DISTINCT status FROM citation_statuses")]
    finally:
        conn.close()


def test_first_workspace_joins_a_memory_index_without_a_full_rebuild(tmp_path, monkeypatch):
    """Setup leaves an index holding memory. Adding the first workspace writes
    only that workspace: memory keeps its rows, and a citation of the
    workspace's file resolves in the same publication."""
    from contextlib import closing

    from daecore.documents.identity import document_id
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore
    from tests._helpers.document_targets import document_target

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
    text = "# A\n\nContent alpha.\n"
    root = _make_ws_root(tmp_path, "ws-a", text)
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    empty = Registry(workspaces=())
    _persist_registry_and_stanzas(empty)
    config = _load_config(root, index_path)
    with closing(MemoryStore(config)) as store:
        store.remember(
            "Alpha content needs a review.",
            citations=(CitationInput(document_id("ws-a", "docs/main.md")),),
            corpus_resolver=lambda ref: document_target(ref, text, scope="ws-a", path="docs/main.md"),
        )
    with _patch_embedder(seed=1):
        build_global_index(config, empty)
    memory = _memory_rows(index_path)
    assert memory and _citation_statuses(index_path) == ["stale"]

    registry = Registry(workspaces=(_make_entry("ws-a", root),))
    _persist_registry_and_stanzas(registry)
    # Memory has no passages to cut, so this first build sets their geometry.
    with _patch_embedder(seed=2, geometry=character_geometry(2048)), mock.patch(
        "daecore.retrieval.rebuild.build_global_index",
        side_effect=AssertionError("the first workspace must not rebuild memory"),
    ):
        result = build_workspace_index(_load_config(root, index_path), registry, "ws-a")

    assert result.get("scoped") is True
    assert result["workspace_chunks"] == {"ws-a": 1}
    assert _memory_rows(index_path) == memory
    assert _citation_statuses(index_path) == ["current"]
    with closing(connections.open_db(index_path)) as conn:
        assert metadata.get_meta(conn, "passage_total_tokens") == "2048"


def test_a_scoped_build_keeps_each_passage_its_own_vector(tmp_path, monkeypatch):
    """Unchanged passages reuse their stored vectors, and each must stay with its own passage."""
    from contextlib import closing

    from tests.indexing.build.equivalence import _vectors

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
    root = _make_ws_root(tmp_path, "ws-a", "# A\n\nFirst words.\n")
    (root / "docs" / "other.md").write_text("# B\n\nOther words.\n", encoding="utf-8")
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(workspaces=(_make_entry("ws-a", root),))
    _persist_registry_and_stanzas(registry)
    with _patch_embedder(seed=1):
        build_global_index(_load_config(root, index_path), registry)
    with closing(connections.open_db(index_path)) as conn:
        before = _vectors(conn)
    assert len(set(before.values())) == 2

    with _patch_embedder(seed=2):
        result = build_workspace_index(_load_config(root, index_path), registry, "ws-a")

    assert result.get("scoped") is True
    assert result["cached"] == 2
    with closing(connections.open_db(index_path)) as conn:
        assert _vectors(conn) == before


def test_a_scoped_build_reuses_a_text_another_workspace_holds_and_leaves_it_its_vector(tmp_path, monkeypatch):
    from contextlib import closing

    from tests.indexing.build.equivalence import _vectors

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
    shared = "# Shared\n\nWords that both workspaces hold.\n"
    root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nFirst words.\n")
    root_b = _make_ws_root(tmp_path, "ws-b", shared)
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(workspaces=(_make_entry("ws-a", root_a), _make_entry("ws-b", root_b)))
    _persist_registry_and_stanzas(registry)
    with _patch_embedder(seed=1):
        build_global_index(_load_config(root_a, index_path), registry)

    def held(workspace_id: str) -> dict[str, bytes]:
        with closing(connections.open_db(index_path)) as conn:
            ids = {str(row[0]) for row in conn.execute(
                "SELECT id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL", (workspace_id,))}
            return {chunk_id: vector for chunk_id, vector in _vectors(conn).items() if chunk_id in ids}

    before = held("ws-b")
    (root_a / "docs" / "shared.md").write_text(shared, encoding="utf-8")
    with _patch_embedder(seed=2):
        result = build_workspace_index(_load_config(root_a, index_path), registry, "ws-a")

    # The text is embedded nowhere: it takes the vector the other workspace's passage holds.
    assert (result["embedded"], result["cached"]) == (0, 2)
    assert set(held("ws-a").values()) >= set(before.values())

    (root_a / "docs" / "shared.md").unlink()
    with _patch_embedder(seed=3):
        build_workspace_index(_load_config(root_a, index_path), registry, "ws-a")
    assert held("ws-b") == before


def test_a_scoped_build_reuses_no_vector_the_index_stored_under_another_sequence_budget(tmp_path, monkeypatch):
    """The fallback to a full build is decided before the scoped build reads the index. When the index's stored
    vectors stop matching in between, the scoped build embeds every passage again instead of reusing them."""
    from contextlib import closing

    from daecore.retrieval.build import workspace_build

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
    root = _make_ws_root(tmp_path, "ws-a", "# A\n\nFirst words.\n")
    (root / "docs" / "other.md").write_text("# B\n\nOther words.\n", encoding="utf-8")
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(workspaces=(_make_entry("ws-a", root),))
    _persist_registry_and_stanzas(registry)
    with _patch_embedder(seed=1):
        build_global_index(_load_config(root, index_path), registry)
    with closing(connections.open_db(index_path)) as conn:
        metadata.set_meta(conn, "embedder_max_seq", "1")
        conn.commit()
    monkeypatch.setattr(workspace_build, "workspace_refresh_requires_global", lambda *_args, **_kwargs: False)

    with _patch_embedder(seed=2):
        result = build_workspace_index(_load_config(root, index_path), registry, "ws-a")

    assert result.get("scoped") is True
    assert (result["embedded"], result["cached"]) == (2, 0)


def test_stored_vectors_are_reused_only_from_the_same_embedder_dim_and_sequence_budget(tmp_path, monkeypatch):
    from daecore.retrieval import freshness

    conn = connections.open_db(tmp_path / "index.db", encryption_key=b"v" * 32)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        for key, value in (("embedder_model", "model-a"), ("embedder_dim", "3"), ("embedder_max_seq", "512")):
            metadata.set_meta(conn, key, value)
        monkeypatch.setattr("daecore.config.effective_embedder_max_seq", lambda _model: 512)
        assert freshness.stored_vectors_comparable(conn, embedder_model="model-a", embed_dim=3)
        assert not freshness.stored_vectors_comparable(conn, embedder_model="model-b", embed_dim=3)
        assert not freshness.stored_vectors_comparable(conn, embedder_model="model-a", embed_dim=4)
        # A clamp change alters neither the model nor the dim.
        monkeypatch.setattr("daecore.config.effective_embedder_max_seq", lambda _model: 1024)
        assert not freshness.stored_vectors_comparable(conn, embedder_model="model-a", embed_dim=3)
    finally:
        conn.close()


def test_a_discovery_only_workspace_that_empties_is_refused(tmp_path, monkeypatch):
    """No declared source collapsed here, so only the empty-result guard stands before the delete."""
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index.pointer import read_pointer

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
    monkeypatch.delenv("DAECORE_ALLOW_EMPTY_REBUILD", raising=False)
    root = _make_ws_root(tmp_path, "ws-a", "# A\n\nDiscovered words.\n")
    neighbor = _make_ws_root(tmp_path, "ws-b", "# B\n\nThe neighbor keeps its passages.\n")
    index_path = tmp_path / "home" / "index.db"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(workspaces=(_make_entry("ws-a", root), _make_entry("ws-b", neighbor)))
    _persist_registry_and_stanzas(registry, overrides={"ws-a": ""})
    config = _load_config(root, index_path)
    with _patch_embedder():
        rebuild_index(config, registry)
    pointer = read_pointer(index_path)
    before = _corpus_row_ids(index_path, "ws-a")
    other = _corpus_row_ids(index_path, "ws-b")
    assert pointer and before and other
    (root / "docs" / "main.md").unlink()

    with _patch_embedder(), pytest.raises(EmptyRebuildError, match="refusing to wipe"):
        rebuild_index(config, registry, workspace_id="ws-a")

    assert read_pointer(index_path) == pointer
    assert _corpus_row_ids(index_path, "ws-a") == before
    assert _corpus_row_ids(index_path, "ws-b") == other

    monkeypatch.setenv("DAECORE_ALLOW_EMPTY_REBUILD", "1")
    with _patch_embedder():
        result = rebuild_index(config, registry, workspace_id="ws-a")
    assert result["scoped"] and not result.get("publication_incomplete")
    assert read_pointer(index_path).generation == pointer.generation + 1
    assert not _corpus_row_ids(index_path, "ws-a")
    assert _corpus_row_ids(index_path, "ws-b") == other


# ---------------------------------------------------------------------------
# Test 5: empty-result guard before the destructive per-workspace delete
# ---------------------------------------------------------------------------

def _corpus_row_ids(index_path: Path, workspace_id: str) -> set[str]:
    """Corpus (memory_id IS NULL) chunk ids for a workspace."""
    conn = connections.open_db(str(index_path))
    try:
        return {
            r["id"] for r in conn.execute(
                "SELECT id FROM chunks "
                "WHERE workspace_id = ? AND memory_id IS NULL",
                (workspace_id,),
            ).fetchall()
        }
    finally:
        conn.close()


def _repoint_to_zero_match(root: Path) -> None:
    """Rewrite a workspace's stanza so its declared glob matches zero files.

    expand_paths then returns empty WITHOUT raising — the exact reachable path
    the empty-result guard guards (a registered workspace whose source now
    resolves to no files). The workspace id is the root's directory name
    (this module's fixture convention).

    `cascade = false`: under the two-lane hybrid discovery model, a declared
    source matching zero files no longer means the WHOLE workspace yields
    zero chunks by default — the discovery lane would otherwise sweep the
    repo remainder and re-admit the workspace's real doc(s) via convention
    discovery, defeating this fixture's "populated workspace re-scans to
    truly zero" premise. Disabling cascade isolates the scenario the
    empty-result guard is actually about — a declared-source config
    mistake — from "the operator also deleted every real document" (a
    different, rarer scenario the discovery lane is not meant to paper
    over).
    """
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import docs_source_stanza, write_stanzas

    wsid = root.name
    bodies = {
        entry.workspace_id: docs_source_stanza(entry.workspace_id)
        for entry in load_registry().workspaces
    }
    bodies.setdefault(wsid, "")
    bodies[wsid] = (
        f'[workspace."{wsid}".discovery]\ncascade = false\n'
        + docs_source_stanza(wsid, files=("*.no-such-extension",))
    )
    write_stanzas(bodies)


class TestEmptyResultGuard:
    """A populated workspace re-scanning to zero chunks must NOT be wiped
    unless the operator opts in via DAECORE_ALLOW_EMPTY_REBUILD."""

    def _seed_two_ws(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content that backs the corpus rows.\n",
        )
        root_b = _make_ws_root(
            tmp_path, "ws-b",
            "# Beta\n\nBeta workspace content that must survive the scoped update.\n",
        )
        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")
        assert index_exists(index_path)
        return root_a, root_b, index_path

    def test_populated_to_empty_default_refuses_and_preserves(
        self, tmp_path, monkeypatch,
    ):
        root_a, root_b, index_path = self._seed_two_ws(tmp_path, monkeypatch)

        a_before = _corpus_row_ids(index_path, "ws-a")
        b_before = _corpus_row_ids(index_path, "ws-b")
        assert a_before, "ws-a must have corpus rows before the empty re-scan"
        assert b_before, "ws-b must have corpus rows before the empty re-scan"

        # Repoint ws-a at a glob matching nothing → scoped re-scan yields 0 chunks
        _repoint_to_zero_match(root_a)

        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)

        monkeypatch.delenv("DAECORE_ALLOW_EMPTY_REBUILD", raising=False)
        with _patch_embedder(seed=3):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                with pytest.raises(EmptyRebuildError):
                    build_workspace_index(cfg, registry, "ws-a")

        # ws-a's corpus rows are intact (rollback), ws-b untouched.
        assert _corpus_row_ids(index_path, "ws-a") == a_before, (
            "ws-a corpus must be preserved when the re-scan is empty (fail-closed)"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, (
            "ws-b must be untouched by a refused scoped absorb of ws-a"
        )

    def test_populated_to_empty_with_optout_wipes(self, tmp_path, monkeypatch):
        root_a, root_b, index_path = self._seed_two_ws(tmp_path, monkeypatch)
        b_before = _corpus_row_ids(index_path, "ws-b")
        assert _corpus_row_ids(index_path, "ws-a"), "ws-a seeded"

        _repoint_to_zero_match(root_a)

        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)

        with _patch_embedder(seed=3):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
                result = build_workspace_index(cfg, registry, "ws-a")

        assert result.get("scoped") is True
        assert _corpus_row_ids(index_path, "ws-a") == set(), (
            "DAECORE_ALLOW_EMPTY_REBUILD=1 must force ws-a → 0 corpus rows"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, (
            "ws-b must remain untouched by the forced empty wipe of ws-a"
        )

    def test_new_empty_workspace_indexes_to_zero_without_raising(
        self, tmp_path, monkeypatch,
    ):
        """A genuinely-new workspace with no prior rows (old empty) must index
        to 0 without raising — the guard keys off existing rows, not the scan."""
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")

        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content that backs the corpus rows.\n",
        )
        # ws-new is registered but its source matches zero files from the start.
        root_new = tmp_path / "ws-new"
        (root_new / "docs").mkdir(parents=True, exist_ok=True)

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed with ws-a + ws-new; ws-new contributes 0 rows but the build
        # succeeds (global build is non-empty overall thanks to ws-a).
        entry_a = _make_entry("ws-a", root_a)
        entry_new = _make_entry("ws-new", root_new)
        registry = Registry(workspaces=(entry_a, entry_new))
        _persist_registry_and_stanzas(registry)
        _repoint_to_zero_match(root_new)
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                build_global_index(cfg, registry)

        assert _corpus_row_ids(index_path, "ws-new") == set(), (
            "ws-new has no prior corpus rows"
        )

        # Scoped absorb of the never-populated ws-new: old is empty → no raise.
        cfg_new = _load_config(root_a, index_path)
        with _patch_embedder(seed=4):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                result = build_workspace_index(cfg_new, registry, "ws-new")

        assert result.get("scoped") is True, (
            "a new empty workspace still takes the scoped path and indexes to 0"
        )
        assert _corpus_row_ids(index_path, "ws-new") == set()


# ---------------------------------------------------------------------------
# Test 6: a late in-transaction failure rolls the scoped replacement back
# ---------------------------------------------------------------------------

class TestScopedAbsorbLateFailureAtomic:
    """If a step AFTER the delete+insert but still inside the scoped
    replacement unit raises, the corpus replacement must roll back wholesale:
    target chunks unchanged, B untouched."""

    def test_late_failure_rolls_back_corpus(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")

        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content backing the corpus rows.\n",
        )
        root_b = _make_ws_root(
            tmp_path, "ws-b",
            "# Beta\n\nBeta content that must survive untouched.\n",
        )

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed a real two-workspace index.
        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        _persist_registry_and_stanzas(registry)
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                build_global_index(cfg, registry)
        assert index_exists(index_path)

        def _snapshot():
            conn = connections.open_db(str(index_path))
            try:
                a_chunks = {
                    (r["id"], conn.payloads.read([bytes.fromhex(r['content_ref'])])[0].decode('utf-8'))
                    for r in conn.execute(
                        "SELECT id, content_ref FROM chunks "
                        "WHERE workspace_id = 'ws-a' AND memory_id IS NULL"
                    ).fetchall()
                }
                b_chunks = {
                    r["id"] for r in conn.execute(
                        "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
                    ).fetchall()
                }
                return a_chunks, b_chunks
            finally:
                conn.close()

        a_chunks_before, b_chunks_before = _snapshot()
        assert a_chunks_before, "ws-a must have corpus rows before the absorb"

        # Change ws-a so a scoped absorb genuinely replaces its corpus.
        (root_a / "docs" / "main.md").write_text(
            "# Alpha Updated\n\nCompletely new alpha content after the update.\n",
            encoding="utf-8",
        )

        # Force a failure LATE in the scoped replacement unit — after the
        # delete+insert have run, at the ingest-perf recording step inside the
        # same transaction. The exception must roll the whole delete+insert
        # unit back; nothing partial may become servable.
        def _boom(*args, **kwargs):
            raise RuntimeError("injected late in-transaction failure")

        with mock.patch.object(
            build_residency, "record_ingest_perf", side_effect=_boom,
        ):
            with _patch_embedder(seed=9):
                with mock.patch.dict(os.environ):
                    os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                    with pytest.raises(RuntimeError, match="injected late"):
                        build_workspace_index(cfg, registry, "ws-a")

        a_chunks_after, b_chunks_after = _snapshot()
        assert a_chunks_after == a_chunks_before, (
            "ws-a chunks must be UNCHANGED after a rolled-back scoped absorb "
            "(the corpus replacement is one atomic unit)"
        )
        assert b_chunks_after == b_chunks_before, (
            "ws-b must be untouched by a failed scoped absorb of ws-a"
        )


# ---------------------------------------------------------------------------
# Test 7: per-declared-source data-loss guard under cascade discovery
# ---------------------------------------------------------------------------

_RST_BODY = (
    "Declared reStructuredText source\n"
    "================================\n\n"
    "A genuine knowledge document authored as reStructuredText — a NON-walker\n"
    "suffix the discovery lane (admission.discovery sweeps only .md/.txt/.jsonl)\n"
    "can never re-admit once its declared glob stops matching.\n\n"
    "Second paragraph with enough prose that the auto parser emits a chunk so\n"
    "the declared source genuinely contributes an indexed row to compare.\n"
)
_MD_KNOWLEDGE_BODY = (
    "# Guide\n\nA docs/ knowledge-root markdown the DISCOVERY lane admits at\n"
    "Stage-1 (no embedder needed), so after the declared .rst source collapses\n"
    "the workspace stays non-empty and the whole-index empty guard never fires.\n"
)


def _make_collapsing_ws_root(tmp_path: Path, name: str) -> Path:
    """Cascade workspace: a declared NON-markdown source (`notes/**/*.rst`) plus
    a `docs/` knowledge-root markdown the discovery lane admits.

    The .rst source is the per-source-guard failure carrier — a suffix the
    discovery lane cannot re-admit. Cascade defaults ON (no `[discovery]` table). The markdown
    supplies the masking: after the .rst collapses, the workspace is still
    non-empty via discovery, so only the per-source guard can catch the loss.
    """
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    notes = root / "notes"
    notes.mkdir(exist_ok=True)
    (notes / "a.rst").write_text(_RST_BODY, encoding="utf-8")
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "guide.md").write_text(_MD_KNOWLEDGE_BODY, encoding="utf-8")
    return root


def _source_names_in_index(index_path: Path, workspace_id: str) -> dict:
    """`{source_name: corpus_row_count}` for a workspace's indexed corpus rows."""
    conn = connections.open_db(str(index_path))
    try:
        rows = conn.execute(
            "SELECT source, COUNT(*) AS n FROM chunks "
            "WHERE workspace_id = ? AND memory_id IS NULL GROUP BY source",
            (workspace_id,),
        ).fetchall()
        return {r["source"]: r["n"] for r in rows}
    finally:
        conn.close()


class TestPerSourceDataLossGuard:
    """A declared source that collapses to zero files while the discovery
    lane keeps the workspace non-empty must NOT be silently dropped. Fail-closed
    (refuse) unless DAECORE_ALLOW_EMPTY_REBUILD; always warn."""

    def _seed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_CLASSIFIER_DIR", "")
        root_a = _make_collapsing_ws_root(tmp_path, "ws-a")
        root_b = _make_ws_root(tmp_path, "ws-b", "# Beta\n\nBeta workspace content.\n")
        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        from tests._authority_fixtures import docs_source_stanza
        _persist_registry_and_stanzas(registry, {
            # ws-a declares the collapsing non-markdown source; discovery
            # (cascade default on) sweeps its docs/ markdown alongside.
            "ws-a": docs_source_stanza(
                "ws-a", name="notes", path="notes", files=("*.rst",),
            ),
        })
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                build_global_index(cfg, registry)
        # The declared .rst source must genuinely contribute a row, else the
        # scenario is not reproduced (nothing to lose).
        seeded = _source_names_in_index(index_path, "ws-a")
        assert seeded.get("notes", 0) >= 1, (
            f"declared .rst source must index >=1 row to seed the scenario; "
            f"got {seeded!r}"
        )
        assert any(s != "notes" for s in seeded), (
            f"the discovery lane must also contribute a masking source; got {seeded!r}"
        )
        return root_a, root_b, index_path, registry, cfg

    def test_scoped_collapse_refuses_and_preserves(self, tmp_path, monkeypatch, capsys):
        root_a, root_b, index_path, registry, cfg = self._seed(tmp_path, monkeypatch)
        a_before = _corpus_row_ids(index_path, "ws-a")
        b_before = _corpus_row_ids(index_path, "ws-b")

        # Break the declared source: remove its .rst content (dir-rename / move
        # analogue). Its glob now matches zero files; docs/guide.md remains.
        (root_a / "notes" / "a.rst").unlink()

        monkeypatch.delenv("DAECORE_ALLOW_EMPTY_REBUILD", raising=False)
        with _patch_embedder(seed=2):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                with pytest.raises(EmptyRebuildError, match="notes"):
                    build_workspace_index(cfg, registry, "ws-a")

        assert _corpus_row_ids(index_path, "ws-a") == a_before, (
            "ws-a corpus (including the collapsed .rst source's rows) must be "
            "preserved when the guard refuses (rollback)"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, "ws-b untouched"
        err = capsys.readouterr().err
        assert "Declared source matched no files" in err, (
            "the zero-match warning must be emitted"
        )

    def test_scoped_collapse_override_proceeds_with_warning(
        self, tmp_path, monkeypatch, capsys,
    ):
        root_a, root_b, index_path, registry, cfg = self._seed(tmp_path, monkeypatch)
        b_before = _corpus_row_ids(index_path, "ws-b")
        conn = connections.open_db(index_path)
        try:
            withdrawn_id = str(conn.execute(
                "SELECT id FROM chunks WHERE workspace_id = ? AND source = ? LIMIT 1",
                ("ws-a", "notes"),
            ).fetchone()['id'])
        finally:
            conn.close()

        from datetime import UTC, datetime

        from daecore.memory.store import MemoryStore
        from daecore.time_utils import format_time

        at = datetime.now(UTC)
        history = MemoryStore(cfg)
        try:
            history.record_return(
                response_id='receipt-scoped-source-withdrawal',
                occurrence={
                    'schema_version': 1,
                    'occurrence_id': 'occ-scoped-source-withdrawal',
                    'created_at': format_time(at),
                },
                links=[{
                    'memory_id': withdrawn_id,
                    'revision_identity': None,
                    'kind': 'source_projection',
                    'final_rank': 1,
                    'score_kind': 'hybrid_fused',
                }],
                now=at,
            )
        finally:
            history.close()
        (root_a / "notes" / "a.rst").unlink()

        with _patch_embedder(seed=2):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
                result = build_workspace_index(cfg, registry, "ws-a")

        assert result.get("scoped") is True
        after = _source_names_in_index(index_path, "ws-a")
        assert "notes" not in after, (
            "override must drop the collapsed declared source's rows"
        )
        assert any(s != "notes" for s in after), (
            "the discovery-lane markdown must survive the override rebuild"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, "ws-b untouched"
        history = MemoryStore(cfg, create=False)
        try:
            assert history.delivered_query('occ-scoped-source-withdrawal') is not None
        finally:
            history.close()
        from tests._helpers.query_withdrawal import (
            drain_query_withdrawals,
            pending_query_withdrawal_ids,
        )

        assert withdrawn_id in pending_query_withdrawal_ids(cfg)
        assert drain_query_withdrawals(cfg) == 1
        history = MemoryStore(cfg, create=False)
        try:
            assert history.delivered_query('occ-scoped-source-withdrawal') is None
        finally:
            history.close()
        err = capsys.readouterr().err
        assert "DAECORE_ALLOW_EMPTY_REBUILD" in err and "notes" in err, (
            "the override path must still warn which source was dropped"
        )

    def test_global_collapse_refuses_and_preserves_live_index(
        self, tmp_path, monkeypatch,
    ):
        """The full-rebuild path (build_global_index) must guard too: temp+swap
        means the live index is untouched when the guard refuses."""
        root_a, root_b, index_path, registry, cfg = self._seed(tmp_path, monkeypatch)
        a_before = _corpus_row_ids(index_path, "ws-a")
        b_before = _corpus_row_ids(index_path, "ws-b")
        (root_a / "notes" / "a.rst").unlink()

        monkeypatch.delenv("DAECORE_ALLOW_EMPTY_REBUILD", raising=False)
        with _patch_embedder(seed=2):
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                with pytest.raises(EmptyRebuildError, match="notes"):
                    build_global_index(cfg, registry)

        assert _corpus_row_ids(index_path, "ws-a") == a_before, (
            "the live index must be byte-unchanged when the global guard refuses "
            "(temp+swap; the rebuilt temp is discarded)"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, "ws-b untouched"
