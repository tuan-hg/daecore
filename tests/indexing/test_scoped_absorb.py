"""Integration tests for `build_workspace_index` — scoped per-workspace absorb.

All tests use a mocked embedder (deterministic small numpy vectors) and a
no-op classifier so no real model loads. The real sqlite/storage path runs
so the delete+insert isolation guarantee is actually exercised.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# sys.path bootstrap (mirrors conftest.py — safe to repeat, idempotent)
# ---------------------------------------------------------------------------
import sys as _sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)

from daecore import storage  # noqa: E402
from daecore.retrieval import indexer as _indexer  # noqa: E402
from daecore.retrieval.indexer import (  # noqa: E402
    EmptyRebuildError,
    build_global_index,
    build_workspace_index,
)

# Builds (global AND scoped — build_workspace_index VACUUM-INTO-copies the
# serving generation and commits via pointer flip) install generationally:
# the bare logical index.db filename is never written, so existence checks
# must go through the pointer. Reads in this module already self-resolve via
# storage.open_db.
from daecore.storage.index_generations import index_exists  # noqa: E402
from daecore.workspace.registry import Registry, WorkspaceEntry  # noqa: E402

# Default model is Alibaba-NLP/gte-modernbert-base → 768d
_MODEL = "Alibaba-NLP/gte-modernbert-base"
_DIM = storage.infer_embed_dim(_MODEL)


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


def _make_ws_root(tmp_path: Path, name: str, body: str) -> Path:
    """Create a minimal workspace with a daecore.toml + one doc."""
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "main.md").write_text(body, encoding="utf-8")
    return root


def _make_entry(workspace_id: str, root: Path) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=workspace_id,
        display_name=workspace_id,
        root_path=str(root),
        sources_origin="toml",
    )


def _load_config(root: Path, index_path: Path) -> object:
    """Load a global Config pointed at our temp index."""
    from daecore.config import load_config
    cfg = load_config(root / "daecore.toml", repo_root=root)
    import dataclasses
    return dataclasses.replace(
        cfg,
        index_path=index_path,
        embedder_model=_MODEL,
        is_global=True,
    )


def _patch_embedder(seed: int = 0):
    """Context manager: replace make_embedder in indexer with _FakeEmbedder."""
    return mock.patch(
        "daecore.retrieval.indexer.make_embedder",
        return_value=_FakeEmbedder(dim=_DIM, seed=seed),
    )


def _patch_classifier():
    """Context manager: disable comprehension classifier (no real model)."""
    return mock.patch(
        "daecore.retrieval.indexer._load_ingest_classifier",
        return_value=None,
    )


def _seed_index(index_path: Path, root_a: Path, ws_a: str,
                root_b: Path, ws_b: str) -> None:
    """Build a two-workspace index by calling build_global_index."""
    entry_a = _make_entry(ws_a, root_a)
    entry_b = _make_entry(ws_b, root_b)
    registry = Registry(workspaces=(entry_a, entry_b))
    cfg = _load_config(root_a, index_path)
    with _patch_embedder(seed=1), _patch_classifier():
        with mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            build_global_index(cfg, registry)


# ---------------------------------------------------------------------------
# Test 1: fallback → full rebuild
# ---------------------------------------------------------------------------

class TestFallbacksToFullRebuild:
    """build_workspace_index falls back to build_global_index when safe
    conditions for a scoped update are not met."""

    def _sentinel_rebuild(self, called_flag):
        """Return a function that sets called_flag[0]=True and returns a stub."""
        def _fn(config, registry):
            called_flag[0] = True
            return {"chunk_count": 0, "workspaces": 0}
        return _fn

    def test_index_absent_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nContent alpha.\n")
        entry_a = _make_entry("ws-a", root_a)
        root_b = _make_ws_root(tmp_path, "ws-b", "# B\n\nContent beta.\n")
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))

        index_path = tmp_path / "home" / "index.db"
        # index_path does NOT exist yet
        cfg = _load_config(root_a, index_path)

        called = [False]
        with mock.patch("daecore.retrieval.indexer.build_global_index",
                        side_effect=self._sentinel_rebuild(called)):
            with _patch_embedder(), _patch_classifier():
                build_workspace_index(cfg, registry, "ws-a")

        assert called[0], "should have fallen back to build_global_index"

    def test_single_workspace_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
        root_a = _make_ws_root(tmp_path, "ws-a", "# A\n\nContent alpha.\n")
        entry_a = _make_entry("ws-a", root_a)
        # Registry with only ONE workspace
        registry = Registry(workspaces=(entry_a,))

        index_path = tmp_path / "home" / "index.db"
        cfg = _load_config(root_a, index_path)

        called = [False]
        with mock.patch("daecore.retrieval.indexer.build_global_index",
                        side_effect=self._sentinel_rebuild(called)):
            with _patch_embedder(), _patch_classifier():
                build_workspace_index(cfg, registry, "ws-a")

        assert called[0], "single-workspace should fall back to build_global_index"

    def test_embedder_mismatch_triggers_full_rebuild(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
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
        cfg_base = load_config(root_a / "daecore.toml", repo_root=root_a)
        cfg_mismatched = dataclasses.replace(
            cfg_base,
            index_path=index_path,
            embedder_model="BAAI/bge-small-en-v1.5",  # different model
            is_global=True,
        )

        overrides = {"ws-a": cfg_mismatched}
        source_preimages = ((root_a / "README.md", "approved-sha256"),)
        with mock.patch(
            "daecore.retrieval.indexer.build_global_index",
            return_value={"status": "rebuilt"},
        ) as rebuild:
            with _patch_embedder(), _patch_classifier():
                build_workspace_index(
                    cfg_mismatched,
                    registry,
                    "ws-a",
                    workspace_config_overrides=overrides,
                    expected_source_preimages=source_preimages,
                )

        rebuild.assert_called_once_with(
            cfg_mismatched,
            registry,
            workspace_config_overrides=overrides,
            workspace_source_preimages={"ws-a": source_preimages},
        )


# ---------------------------------------------------------------------------
# Test 2: surgical isolation — only target workspace rows change
# ---------------------------------------------------------------------------

class TestSurgicalIsolation:
    """After build_workspace_index(ws-a), ws-b rows are byte-identical."""

    def test_workspace_b_rows_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")

        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content that will be replaced.\n",
        )
        root_b = _make_ws_root(
            tmp_path, "ws-b",
            "# Beta\n\nBeta workspace content that must survive the scoped update.\n",
        )

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed: build a two-workspace index
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")

        # Snapshot ws-b's rows BEFORE the scoped update
        conn_snap = storage.open_db(str(index_path))
        ws_b_ids_before = set(
            r["id"] for r in conn_snap.execute(
                "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
            ).fetchall()
        )
        ws_b_vecs_before = {
            r["rowid"]: bytes(r["embedding"])
            for r in conn_snap.execute(
                "SELECT vc.rowid, vc.embedding FROM vec_chunks vc "
                "JOIN chunks c ON c.rowid = vc.rowid "
                "WHERE c.workspace_id = 'ws-b'"
            ).fetchall()
        }
        conn_snap.close()

        assert ws_b_ids_before, "ws-b must have been indexed before the scoped update"

        # Change ws-a's content so it actually re-indexes
        (root_a / "docs" / "main.md").write_text(
            "# Alpha Updated\n\nCompletely new alpha content after the update.\n",
            encoding="utf-8",
        )

        # Run the scoped absorb for ws-a only
        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)

        with _patch_embedder(seed=42), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                result = build_workspace_index(cfg, registry, "ws-a")

        assert result.get("scoped") is True, "expected scoped=True in result"

        # Verify ws-a was actually re-indexed (new content)
        conn_check = storage.open_db(str(index_path))
        ws_a_contents = [
            r["content"] for r in conn_check.execute(
                "SELECT content FROM chunks WHERE workspace_id = 'ws-a'"
            ).fetchall()
        ]
        assert ws_a_contents, "ws-a must have chunks after scoped update"
        assert any("Updated" in c for c in ws_a_contents), (
            "ws-a content should reflect the updated markdown"
        )

        # Verify ws-b rows are BYTE-IDENTICAL (id set and embedding blobs)
        ws_b_ids_after = set(
            r["id"] for r in conn_check.execute(
                "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
            ).fetchall()
        )
        assert ws_b_ids_after == ws_b_ids_before, (
            "ws-b chunk ids must be unchanged after scoped ws-a update"
        )

        ws_b_vecs_after = {
            r["rowid"]: bytes(r["embedding"])
            for r in conn_check.execute(
                "SELECT vc.rowid, vc.embedding FROM vec_chunks vc "
                "JOIN chunks c ON c.rowid = vc.rowid "
                "WHERE c.workspace_id = 'ws-b'"
            ).fetchall()
        }
        assert ws_b_vecs_after == ws_b_vecs_before, (
            "ws-b embedding blobs must be byte-identical after scoped ws-a update"
        )
        conn_check.close()


# ---------------------------------------------------------------------------
# Test 3: manifest written for toml-less targets
# ---------------------------------------------------------------------------

class TestManifestWritten:
    """A toml-less workspace write workspace_source_manifest:<id> meta."""

    def test_toml_less_workspace_writes_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")

        # ws-anchor is the toml workspace; ws-toml-less has no daecore.toml
        root_anchor = _make_ws_root(
            tmp_path, "ws-anchor",
            "# Anchor\n\nAnchor workspace content.\n",
        )
        root_toml_less = tmp_path / "ws-toml-less"
        root_toml_less.mkdir(parents=True, exist_ok=True)
        docs_tl = root_toml_less / "docs"
        docs_tl.mkdir(exist_ok=True)
        (docs_tl / "doc.md").write_text(
            "# Toml Less\n\nThis workspace has no daecore.toml.\n",
            encoding="utf-8",
        )
        # No daecore.toml for ws-toml-less

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed: build initial two-workspace index (anchor + toml-less)
        entry_anchor = _make_entry("ws-anchor", root_anchor)
        entry_tl = _make_entry("ws-toml-less", root_toml_less)
        registry = Registry(workspaces=(entry_anchor, entry_tl))
        cfg_anchor = _load_config(root_anchor, index_path)

        with _patch_embedder(seed=1), _patch_classifier(), mock.patch(
            'daecore.retrieval.indexer._validated_discovery_inventory',
            wraps=_indexer._validated_discovery_inventory,
        ) as global_validate:
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                build_global_index(cfg_anchor, registry)
        assert global_validate.call_count == 2, (
            'each discovery workspace is revalidated once, immediately before '
            'the generation pointer flip; pure drift publishes with a note '
            'instead of discarding, so the former mid-build re-check is gone'
        )

        assert index_exists(index_path)

        # Now do a scoped re-absorb of ws-toml-less via build_workspace_index
        # We patch _resolve_workspace_config to return a minimal autodetect config
        # so we don't need the real admission cascade to run.
        import dataclasses

        from daecore.config import load_config as _lc

        # Build a minimal config for the toml-less workspace pointing at its docs
        toml_less_cfg = _lc(root_anchor / "daecore.toml", repo_root=root_toml_less)
        # Redirect sources path to the toml-less docs
        from daecore.admission import classify_workspace

        admission_report = classify_workspace(
            root_toml_less,
            embed_fn=None,
            capture_content_snapshot=True,
        )
        toml_less_cfg = dataclasses.replace(
            toml_less_cfg,
            workspace_id="ws-toml-less",
            repo_root=root_toml_less,
            embedder_model=_MODEL,
            is_global=False,
            discovery_inventory=admission_report.discovery_inventory,
            discovery_content_snapshot_store=admission_report.content_snapshot_store,
        )
        toml_less_cfg = _indexer._freeze_build_source_plan(toml_less_cfg)

        def _fake_resolve(entry, *, embedder_model, embed_for_admission=False,
                          manifest_index_path=None):
            if entry.workspace_id == "ws-toml-less":
                return toml_less_cfg
            return None

        with mock.patch("daecore.retrieval.indexer._resolve_workspace_config",
                        side_effect=_fake_resolve), mock.patch(
            'daecore.retrieval.indexer._validated_discovery_inventory',
            wraps=_indexer._validated_discovery_inventory,
        ) as scoped_validate:
            with _patch_embedder(seed=2), _patch_classifier():
                with mock.patch.dict(os.environ):
                    os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                    build_workspace_index(cfg_anchor, registry, "ws-toml-less")
        assert scoped_validate.call_count == 1, (
            'scoped publication revalidates once, immediately before its '
            'pointer flip'
        )

        # The toml-less workspace should have written a manifest meta key
        # (because root_toml_less has no daecore.toml)
        conn_m = storage.open_db(str(index_path))
        manifest_key = "workspace_source_manifest:ws-toml-less"
        manifest_val = storage.get_meta(conn_m, manifest_key)
        inventory_key = "workspace_discovery_inventory:ws-toml-less"
        inventory_val = storage.get_meta(conn_m, inventory_key)
        conn_m.close()

        assert manifest_val is not None, (
            f"expected manifest key '{manifest_key}' to be written to daecore_meta"
        )
        import json
        parsed = json.loads(manifest_val)
        assert "sources" in parsed, "manifest should contain 'sources' key"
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
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")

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
        #    (it falls back to full rebuild when only one workspace exists or
        #    the index is absent).
        _seed_index(index_path, root_a, "ws-a", root_b, "ws-b")
        assert index_exists(index_path)

        # 2. Seed a MEMORY row tagged with ws-a's workspace_id directly into
        #    the live index, mimicking what index_projection.project_record does.
        memory_id = "test-memory-row-abc123"
        mem_chunk = {
            'memory_id': memory_id,
            'content': 'This is a seeded memory record for ws-a.',
            'workspace_id': 'ws-a',          # origin workspace — the target we will absorb
            'memory_class': 'written',
            'source': 'memory',
            'source_path': f'memory://{memory_id}',
        }
        rng = np.random.default_rng(99)
        mem_embedding = (rng.random(_DIM).astype(np.float32)).tolist()

        conn_seed = storage.open_db(str(index_path))
        storage.upsert_memory_chunk(
            conn_seed,
            chunk=mem_chunk,
            embedding=mem_embedding,
            now_epoch=int(time.time()),
        )
        conn_seed.commit()
        conn_seed.close()

        # Confirm the row was written before running the scoped absorb.
        conn_pre = storage.open_db(str(index_path))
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

        with _patch_embedder(seed=7), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                result = build_workspace_index(cfg, registry, "ws-a")

        assert result.get("scoped") is True, "expected scoped path to be taken"

        # 4. Assert the memory row STILL EXISTS after the scoped absorb.
        conn_post = storage.open_db(str(index_path))
        post_count = conn_post.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id = ?", (memory_id,)
        ).fetchone()[0]
        conn_post.close()

        assert post_count == 1, (
            "memory row must survive a scoped absorb of its origin workspace — "
            "the scoped delete must exclude memory rows (memory_id IS NULL guard)"
        )


# ---------------------------------------------------------------------------
# Test 5: empty-result guard before the destructive per-workspace delete
# ---------------------------------------------------------------------------

def _corpus_row_ids(index_path: Path, workspace_id: str) -> set[str]:
    """Corpus (memory_id IS NULL) chunk ids for a workspace."""
    conn = storage.open_db(str(index_path))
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
    """Rewrite a workspace's daecore.toml so its glob matches zero files.

    expand_paths then returns empty WITHOUT raising — the exact reachable path
    the empty-result guard guards (a registered workspace whose source now
    resolves to no files).

    `[discovery] cascade = false`: under the two-lane hybrid discovery model,
    a declared source matching zero files no longer means the WHOLE workspace
    yields zero
    chunks by default — the discovery lane would otherwise sweep the repo
    remainder and re-admit the workspace's real doc(s) via convention
    discovery, defeating this fixture's "populated workspace re-scans to
    truly zero" premise. Disabling cascade here isolates the scenario the
    empty-result guard is
    actually about — a declared-source config mistake — from "the operator
    also deleted every real document in the repo" (a different, and much
    rarer, scenario the discovery lane is not meant to paper over).
    """
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[discovery]\ncascade = false\n\n'
        '[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.no-such-extension"\n',
        encoding="utf-8",
    )


class TestEmptyResultGuard:
    """A populated workspace re-scanning to zero chunks must NOT be wiped
    unless the operator opts in via DAECORE_ALLOW_EMPTY_REBUILD."""

    def _seed_two_ws(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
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
        with _patch_embedder(seed=3), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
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

        with _patch_embedder(seed=3), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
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
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")

        root_a = _make_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nOriginal alpha content that backs the corpus rows.\n",
        )
        # ws-new is registered but its source matches zero files from the start.
        root_new = tmp_path / "ws-new"
        (root_new / "docs").mkdir(parents=True, exist_ok=True)
        _repoint_to_zero_match(root_new)

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed with ws-a + ws-new; ws-new contributes 0 rows but the build
        # succeeds (global build is non-empty overall thanks to ws-a).
        entry_a = _make_entry("ws-a", root_a)
        entry_new = _make_entry("ws-new", root_new)
        registry = Registry(workspaces=(entry_a, entry_new))
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                build_global_index(cfg, registry)

        assert _corpus_row_ids(index_path, "ws-new") == set(), (
            "ws-new has no prior corpus rows"
        )

        # Scoped absorb of the never-populated ws-new: old is empty → no raise.
        cfg_new = _load_config(root_a, index_path)
        with _patch_embedder(seed=4), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                result = build_workspace_index(cfg_new, registry, "ws-new")

        assert result.get("scoped") is True, (
            "a new empty workspace still takes the scoped path and indexes to 0"
        )
        assert _corpus_row_ids(index_path, "ws-new") == set()


# ---------------------------------------------------------------------------
# Test 6: scoped graph refresh atomic with the corpus replacement
# ---------------------------------------------------------------------------

def _make_graph_ws_root(tmp_path: Path, name: str, body: str) -> Path:
    """Workspace with graph.enabled + one ref pattern so the scoped path runs
    reference population."""
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n\n'
        '[graph]\nenabled = true\n\n'
        '[[graph.patterns]]\ntype = "path"\nregex = "docs/[A-Za-z0-9_.-]+\\\\.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "main.md").write_text(body, encoding="utf-8")
    return root


class TestScopedGraphRefreshAtomic:
    """If reference population raises, the corpus replacement must roll
    back wholesale: target chunks AND chunk_references unchanged, B untouched."""

    def test_ref_population_failure_rolls_back_corpus(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")

        root_a = _make_graph_ws_root(
            tmp_path, "ws-a",
            "# Alpha\n\nReferences docs/other.md for the registry.\n",
        )
        root_b = _make_graph_ws_root(
            tmp_path, "ws-b",
            "# Beta\n\nBeta content that must survive untouched.\n",
        )

        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Seed a real two-workspace index (build_global_index populates refs).
        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                build_global_index(cfg, registry)
        assert index_exists(index_path)

        def _snapshot():
            conn = storage.open_db(str(index_path))
            try:
                a_chunks = {
                    (r["id"], r["content"])
                    for r in conn.execute(
                        "SELECT id, content FROM chunks "
                        "WHERE workspace_id = 'ws-a' AND memory_id IS NULL"
                    ).fetchall()
                }
                a_refs = {
                    (r["src_chunk_id"], r["dst_source_path"], r["ref_type"])
                    for r in conn.execute(
                        "SELECT cr.src_chunk_id, cr.dst_source_path, cr.ref_type "
                        "FROM chunk_references cr "
                        "JOIN chunks c ON c.id = cr.src_chunk_id "
                        "WHERE c.workspace_id = 'ws-a'"
                    ).fetchall()
                }
                b_chunks = {
                    r["id"] for r in conn.execute(
                        "SELECT id FROM chunks WHERE workspace_id = 'ws-b'"
                    ).fetchall()
                }
                return a_chunks, a_refs, b_chunks
            finally:
                conn.close()

        a_chunks_before, a_refs_before, b_chunks_before = _snapshot()
        assert a_chunks_before, "ws-a must have corpus rows before the absorb"

        # Change ws-a so a scoped absorb would replace its corpus + refs.
        (root_a / "docs" / "main.md").write_text(
            "# Alpha Updated\n\nNew alpha content referencing docs/other.md.\n",
            encoding="utf-8",
        )

        # Force reference population to raise INSIDE the corpus tx. The scoped
        # path calls `_populate_references_locked` directly (no own-tx), so this
        # exception must roll the whole delete+insert+refs unit back.
        def _boom(*args, **kwargs):
            raise RuntimeError("injected reference-population failure")

        with mock.patch.object(
            _indexer, "_populate_references_locked", side_effect=_boom,
        ):
            with _patch_embedder(seed=9), _patch_classifier():
                with mock.patch.dict(os.environ):
                    os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                    with pytest.raises(RuntimeError, match="injected reference"):
                        build_workspace_index(cfg, registry, "ws-a")

        a_chunks_after, a_refs_after, b_chunks_after = _snapshot()
        assert a_chunks_after == a_chunks_before, (
            "ws-a chunks must be UNCHANGED after a rolled-back scoped absorb "
            "(corpus replacement + ref population are one atomic tx)"
        )
        assert a_refs_after == a_refs_before, (
            "ws-a chunk_references must be UNCHANGED — old refs must not be left "
            "deleted with the new corpus committed"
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
    "suffix the discovery lane (auto_init.walker sweeps only .md/.txt/.jsonl)\n"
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
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n'
        '[[sources]]\nname = "notes"\npath = "notes"\n'
        'recursive = true\nglob = "**/*.rst"\n',
        encoding="utf-8",
    )
    notes = root / "notes"
    notes.mkdir(exist_ok=True)
    (notes / "a.rst").write_text(_RST_BODY, encoding="utf-8")
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "guide.md").write_text(_MD_KNOWLEDGE_BODY, encoding="utf-8")
    return root


def _source_names_in_index(index_path: Path, workspace_id: str) -> dict:
    """`{source_name: corpus_row_count}` for a workspace's indexed corpus rows."""
    conn = storage.open_db(str(index_path))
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
        monkeypatch.setenv("DAECORE_COMPREHENSION_CLASSIFIER_DIR", "")
        root_a = _make_collapsing_ws_root(tmp_path, "ws-a")
        root_b = _make_ws_root(tmp_path, "ws-b", "# Beta\n\nBeta workspace content.\n")
        index_path = tmp_path / "home" / "index.db"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        entry_a = _make_entry("ws-a", root_a)
        entry_b = _make_entry("ws-b", root_b)
        registry = Registry(workspaces=(entry_a, entry_b))
        cfg = _load_config(root_a, index_path)
        with _patch_embedder(seed=1), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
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
        with _patch_embedder(seed=2), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                with pytest.raises(EmptyRebuildError, match="notes"):
                    build_workspace_index(cfg, registry, "ws-a")

        assert _corpus_row_ids(index_path, "ws-a") == a_before, (
            "ws-a corpus (including the collapsed .rst source's rows) must be "
            "preserved when the guard refuses (rollback)"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, "ws-b untouched"
        err = capsys.readouterr().err
        assert "matched 0 files" in err, "the zero-match warning must be emitted"

    def test_scoped_collapse_override_proceeds_with_warning(
        self, tmp_path, monkeypatch, capsys,
    ):
        root_a, root_b, index_path, registry, cfg = self._seed(tmp_path, monkeypatch)
        b_before = _corpus_row_ids(index_path, "ws-b")
        (root_a / "notes" / "a.rst").unlink()

        with _patch_embedder(seed=2), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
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
        with _patch_embedder(seed=2), _patch_classifier():
            with mock.patch.dict(os.environ):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
                with pytest.raises(EmptyRebuildError, match="notes"):
                    build_global_index(cfg, registry)

        assert _corpus_row_ids(index_path, "ws-a") == a_before, (
            "the live index must be byte-unchanged when the global guard refuses "
            "(temp+swap; the rebuilt temp is discarded)"
        )
        assert _corpus_row_ids(index_path, "ws-b") == b_before, "ws-b untouched"


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
