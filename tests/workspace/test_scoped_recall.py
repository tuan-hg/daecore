"""Phase C — scoped recall across absorbed workspaces.

Covers the workspace-scoping surface added on top of the multi-workspace
`absorb` foundation: the active-workspace pointer, the `[recall.cross_workspace]`
posture gate, the `workspaces=` -> workspace_ids resolver, the corpus
`_rowids_for_workspace` filter (including the NULL-exemption that keeps memory /
legacy rows visible), the C7a memory-span-all coherence fix, the
`set_active_workspace` MCP tool, and the `daecore use` CLI.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import daecore.server as server
from daecore.cli import cmd_use
from daecore.config import ConfigError, CrossWorkspaceConfig, load_config
from daecore.config.loader import _parse_cross_workspace
from daecore.config.scope import auto_detect_scope_mode
from daecore.retrieval import indexer
from daecore.retrieval.searcher import SemanticSearcher
from daecore.workspace.registry import (
    WorkspaceEntry,
    active_workspace_path,
    clear_active_workspace,
    load_registry,
    read_active_workspace,
    register_workspace,
    write_active_workspace,
)

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        sources_origin="toml",
        added_at="2026-06-14T00:00:00Z",
    )


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


# ---------------------------------------------------------------------------
# Active-workspace pointer helpers (last_active.json)
# ---------------------------------------------------------------------------

class TestActiveWorkspaceHelpers:
    def test_write_read_round_trip(self):
        write_active_workspace("ws-aaa")
        assert read_active_workspace() == "ws-aaa"

    def test_unset_reads_none(self):
        assert read_active_workspace() is None

    def test_malformed_pointer_reads_none(self):
        # A corrupt pointer means "no active workspace", never an exception.
        path = active_workspace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json", encoding="utf-8")
        assert read_active_workspace() is None

    def test_clear_removes_pointer(self):
        write_active_workspace("ws-aaa")
        clear_active_workspace()
        assert read_active_workspace() is None
        # Idempotent: clearing an absent pointer is a no-op, not an error.
        clear_active_workspace()


# ---------------------------------------------------------------------------
# _resolve_active_workspace — validates the pointer against the live registry
# ---------------------------------------------------------------------------

class TestResolveActiveWorkspace:
    def test_set_and_registered(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        assert server._resolve_active_workspace() == "ws-a"

    def test_stale_pointer_resolves_none(self, tmp_path):
        # Pointer names a workspace no longer in the registry -> None (merged).
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-gone")
        assert server._resolve_active_workspace() is None

    def test_unset_resolves_none(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server._resolve_active_workspace() is None


# ---------------------------------------------------------------------------
# [recall.cross_workspace] posture gate
# ---------------------------------------------------------------------------

class TestCrossWorkspaceConfig:
    def test_default_is_active(self):
        # Shipped default: a bare recall narrows the corpus to the active
        # workspace (set via `daecore use`), falling back to all-merged when
        # no active workspace is set.
        assert CrossWorkspaceConfig().default == "active"

    def test_parse_all(self):
        assert _parse_cross_workspace({"default": "all"}).default == "all"

    def test_parse_active(self):
        assert _parse_cross_workspace({"default": "active"}).default == "active"

    def test_parse_empty_uses_default(self):
        assert _parse_cross_workspace({}).default == "active"

    def test_parse_rejects_bogus(self):
        with pytest.raises(ConfigError):
            _parse_cross_workspace({"default": "everything"})


# ---------------------------------------------------------------------------
# workspaces= -> workspace_ids resolver
# ---------------------------------------------------------------------------

def _fake_global_config(default="active"):
    return SimpleNamespace(
        is_global=True,
        cross_workspace=SimpleNamespace(default=default),
        embedder_model="m",
    )


class TestResolveWorkspaceIds:
    def test_single_repo_returns_none(self):
        cfg = SimpleNamespace(is_global=False)
        assert server._resolve_workspace_ids(cfg, "ws-a") is None

    def test_posture_all_unspecified_returns_none(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server._resolve_workspace_ids(_fake_global_config("all"), None) is None

    def test_posture_active_unspecified_returns_active(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        out = server._resolve_workspace_ids(_fake_global_config("active"), None)
        assert out == ("ws-a",)

    def test_posture_active_but_unset_returns_none(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server._resolve_workspace_ids(_fake_global_config("active"), None) is None

    def test_shipped_default_posture_omitted_scopes_to_active(self, tmp_path):
        # The shipped default posture (CrossWorkspaceConfig().default == "active"):
        # a bare recall with an active workspace set narrows to it.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        assert server._resolve_workspace_ids(_fake_global_config(), None) == ("ws-a",)

    def test_omitted_posture_defaults_active_when_cross_workspace_attr_missing(self, tmp_path):
        # Defensive fallback: a Config without a cross_workspace attr (hand-built
        # mock) must default to the shipped 'active' posture, not the old 'all'.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        cfg = SimpleNamespace(is_global=True, embedder_model="m")  # no cross_workspace
        assert server._resolve_workspace_ids(cfg, None) == ("ws-a",)

    def test_explicit_all_returns_none(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server._resolve_workspace_ids(_fake_global_config("active"), "all") is None

    def test_explicit_active_returns_active(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        assert server._resolve_workspace_ids(_fake_global_config(), "active") == ("ws-a",)

    def test_explicit_id_list(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        out = server._resolve_workspace_ids(_fake_global_config(), "ws-a,ws-b")
        assert set(out) == {"ws-a", "ws-b"}

    def test_display_name_resolves_to_id(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server._resolve_workspace_ids(_fake_global_config(), "repo-a") == ("ws-a",)

    def test_unknown_token_fails_loud(self, tmp_path):
        # An EXPLICIT selector that does not resolve must FAIL LOUD, never
        # silently widen to the merged corpus (the cross-workspace-disclosure
        # trap a typo/case-mismatch would otherwise spring).
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        with pytest.raises(ValueError, match="unknown workspace"):
            server._resolve_workspace_ids(_fake_global_config(), "bogus")

    def test_partial_unknown_fails_loud(self, tmp_path):
        # If ANY token in an explicit list is unknown, the bad token must surface
        # rather than the recall silently scoping to only the valid subset.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        with pytest.raises(ValueError, match="unknown workspace"):
            server._resolve_workspace_ids(_fake_global_config(), "ws-a,typo")

    def test_explicit_active_unset_fails_loud(self, tmp_path):
        # Explicit workspaces='active' with no active set must fail loud — it must
        # NOT fall back to the merged corpus (distinct from the OMITTED posture
        # path, which merge-falls-back so a bare recall never errors).
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        with pytest.raises(ValueError, match="no active workspace"):
            server._resolve_workspace_ids(_fake_global_config(), "active")

    def test_explicit_without_registry_fails_loud(self, tmp_path):
        # Explicit selector in global mode but an empty/absent registry -> loud.
        with pytest.raises(ValueError, match="no workspaces are registered"):
            server._resolve_workspace_ids(_fake_global_config(), "ws-a")


# ---------------------------------------------------------------------------
# Corpus _rowids_for_workspace filter + NULL exemption (composition)
# ---------------------------------------------------------------------------

def _build_two_workspace_index(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        b, doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        indexer.build_global_index(cfg, load_registry())
    return cfg


def _rowids_for(index_path, wsid):
    conn = sqlite3.connect(str(index_path))
    try:
        return {
            int(r[0])
            for r in conn.execute(
                "SELECT rowid FROM chunks WHERE workspace_id = ?", (wsid,)
            )
        }
    finally:
        conn.close()


class TestRowidsForWorkspace:
    def test_in_filter_excludes_other_workspace(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        rows_a = _rowids_for(cfg.index_path, "ws-a")
        rows_b = _rowids_for(cfg.index_path, "ws-b")
        assert rows_a and rows_b  # both workspaces produced corpus rows

        searcher = SemanticSearcher(
            str(cfg.index_path),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )
        try:
            scoped = searcher._rowids_for_workspace(("ws-a",))
            assert rows_a <= scoped, "ws-a corpus rows must be in scope"
            assert not (rows_b & scoped), "ws-b corpus rows must be excluded"
        finally:
            searcher.close()

    def test_null_workspace_rows_are_exempt(self, tmp_path):
        # Memory rows + legacy/single-repo corpus carry NULL workspace_id and must
        # survive a scoped corpus filter. Null out ws-b's rows to stand in for
        # such rows and assert they re-enter an ws-a-scoped result.
        cfg = _build_two_workspace_index(tmp_path)
        rows_b = _rowids_for(cfg.index_path, "ws-b")

        conn = sqlite3.connect(str(cfg.index_path))
        try:
            conn.execute("UPDATE chunks SET workspace_id = NULL WHERE workspace_id = 'ws-b'")
            conn.commit()
        finally:
            conn.close()

        searcher = SemanticSearcher(
            str(cfg.index_path),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )
        try:
            scoped = searcher._rowids_for_workspace(("ws-a",))
            assert rows_b <= scoped, "NULL-workspace rows must be exempt (always visible)"
        finally:
            searcher.close()

    def test_stamped_memory_rows_stay_exempt(self, tmp_path):
        # A memory row stamped with its origin workspace_id (non-NULL) must STILL
        # survive a scoped corpus filter: memory is governed by its own scope
        # axis, not the corpus workspace filter. Exemption is by memory_class,
        # not by NULL workspace_id — which stamped memory rows no longer carry.
        cfg = _build_two_workspace_index(tmp_path)
        conn = sqlite3.connect(str(cfg.index_path))
        try:
            conn.execute(
                "UPDATE chunks SET memory_class = 'written' WHERE workspace_id = 'ws-b'"
            )
            conn.commit()
            stamped = {
                int(r[0])
                for r in conn.execute(
                    "SELECT rowid FROM chunks WHERE workspace_id = 'ws-b'"
                )
            }
        finally:
            conn.close()
        assert stamped  # the re-tagged rows exist

        searcher = SemanticSearcher(
            str(cfg.index_path),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )
        try:
            scoped = searcher._rowids_for_workspace(("ws-a",))
            assert stamped <= scoped, (
                "stamped memory rows must be exempt via memory_class, not NULL"
            )
        finally:
            searcher.close()

    def test_cache_keyed_by_workspace_set(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        searcher = SemanticSearcher(
            str(cfg.index_path),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )
        try:
            a_only = searcher._rowids_for_workspace(("ws-a",))
            both = searcher._rowids_for_workspace(("ws-a", "ws-b"))
            # Distinct selections must not alias in the cache.
            assert both >= a_only
            assert len(both) > len(a_only)
        finally:
            searcher.close()


class TestExpansionScoping:
    def test_workspace_rowids_threaded_through_adaptive_expand(self, tmp_path, monkeypatch):
        # Regression: the corpus workspace filter must survive adaptive-topk
        # expansion. ALL five hybrid_search return paths must thread
        # workspace_rowids into _maybe_adaptive_expand — the main fall-through
        # path dropped it (the replace_all missed its 12-space indent), so an
        # expanded scoped recall re-ran unfiltered and leaked other workspaces.
        # Disable the paraphrase router (rerank is already off by default) so the
        # query lands on the MAIN _build_results fall-through return — the exact
        # path that dropped the filter — instead of an early router path. Capture
        # EVERY _maybe_adaptive_expand call (not just the last) and assert each
        # threaded workspace_rowids, so a re-drop on ANY return path is caught.
        monkeypatch.setenv("DAECORE_PARAPHRASE_ROUTE", "0")
        cfg = _build_two_workspace_index(tmp_path)
        searcher = SemanticSearcher(
            str(cfg.index_path),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )
        captured: list = []
        orig = searcher._maybe_adaptive_expand

        def _spy(results, **kw):
            captured.append(kw.get("workspace_rowids"))
            return orig(results, **kw)

        monkeypatch.setattr(searcher, "_maybe_adaptive_expand", _spy)
        try:
            ws_rowids = searcher._rowids_for_workspace(("ws-a",))
            q = np.ones(_DIM, dtype=np.float32)
            searcher.hybrid_search(
                "alpha workspace documentation", q, workspace_rowids=ws_rowids,
            )
            assert captured, "hybrid_search must reach _maybe_adaptive_expand"
            assert all(c == ws_rowids for c in captured), (
                "every hybrid_search return path must thread workspace_rowids into "
                "adaptive expansion, or a scoped recall leaks other workspaces on expand"
            )
        finally:
            searcher.close()


# ---------------------------------------------------------------------------
# C7a — memory span-all coherence in global mode
# ---------------------------------------------------------------------------

class TestMemoryScopeCoherence:
    def _seed_two_scopes(self, tmp_path):
        # Auto-detect counts distinct 'scope' values in records.jsonl (NOT the
        # registry), so seed two to make auto-detect genuinely return 'strict'.
        records = tmp_path / "home" / "memory" / "records.jsonl"
        records.parent.mkdir(parents=True, exist_ok=True)
        records.write_text(
            '{"scope": "scope-a"}\n{"scope": "scope-b"}\n', encoding="utf-8"
        )
        return records

    def test_global_forces_all_over_auto_detected_strict(self, tmp_path):
        # Genuine strict: two distinct scopes -> auto-detect 'strict'. In global
        # mode the loader must override it to 'all' so memory recall matches the
        # all-merged corpus default. A regression narrowing the guard to only
        # 'relaxed' would break exactly this path.
        records = self._seed_two_scopes(tmp_path)
        assert auto_detect_scope_mode(records) == "strict"  # premise is real
        a = tmp_path / "a"
        _make_workspace(a, doc_name="a.md", body="# A\n\nAlpha body content here for indexing.\n")
        register_workspace(_entry("ws-a", a, "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        cfg = load_config(a / "daecore.toml", repo_root=a)
        assert cfg.is_global is True
        assert cfg.scope.mode == "all"

    def test_global_respects_operator_strict_override(self, tmp_path):
        # An explicit [scope] mode = "strict" is a deliberate operator choice
        # (the deferred multi-client isolation posture) and must NOT be clobbered
        # to 'all'. This is the branch most likely to regress silently.
        self._seed_two_scopes(tmp_path)
        a = tmp_path / "a"
        a.mkdir(parents=True, exist_ok=True)
        (a / "daecore.toml").write_text(
            'schema_version = 1\n\n[scope]\nmode = "strict"\n\n'
            '[[sources]]\nname = "docs"\npath = "docs"\nrecursive = true\n'
            'glob = "*.md"\n',
            encoding="utf-8",
        )
        (a / "docs").mkdir(exist_ok=True)
        (a / "docs" / "a.md").write_text("# A\n\nAlpha body content.\n", encoding="utf-8")
        register_workspace(_entry("ws-a", a, "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        cfg = load_config(a / "daecore.toml", repo_root=a)
        assert cfg.is_global is True
        assert cfg.scope.mode == "strict"
        assert cfg.scope._auto_detected is False

    def test_single_repo_scope_unchanged(self, tmp_path):
        # No registry -> single-repo; the loader must NOT force 'all'.
        a = tmp_path / "solo"
        _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content body here.\n")
        cfg = load_config(a / "daecore.toml", repo_root=a)
        assert cfg.is_global is False
        assert cfg.scope.mode in ("relaxed", "strict")


class TestLegacyRegistryGuard:
    def test_legacy_projects_schema_fails_loud(self, tmp_path):
        # A pre-rename [[projects]] registry must raise (visible clean break),
        # never silently degrade to an empty registry ("workspaces vanished").
        cfg_path = tmp_path / "home" / "config.toml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            "registry_version = 1\n\n[[projects]]\n"
            'project_id = "proj-old"\nroot_path = "C:/x"\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="legacy"):
            load_registry()


# ---------------------------------------------------------------------------
# set_active_workspace MCP tool
# ---------------------------------------------------------------------------

class TestSetActiveWorkspaceTool:
    def test_sets_registered_workspace(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        out = server.set_active_workspace("ws-a")
        assert "ws-a" in out
        assert read_active_workspace() == "ws-a"

    def test_resolves_display_name(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        server.set_active_workspace("repo-a")
        assert read_active_workspace() == "ws-a"

    def test_rejects_unknown(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        out = server.set_active_workspace("ws-z")
        assert out.startswith("ERROR")
        assert "ws-a" in out  # lists the available set
        assert read_active_workspace() is None

    def test_no_registry_errors(self):
        out = server.set_active_workspace("ws-a")
        assert out.startswith("ERROR")
        assert read_active_workspace() is None

    def test_rejects_empty(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        assert server.set_active_workspace("  ").startswith("ERROR")


# ---------------------------------------------------------------------------
# `daecore use` CLI
# ---------------------------------------------------------------------------

class TestUseCli:
    def test_set_active(self, tmp_path, capsys):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        rc = cmd_use(SimpleNamespace(workspace="ws-a"))
        assert rc == 0
        assert read_active_workspace() == "ws-a"

    def test_no_arg_shows_registry(self, tmp_path, capsys):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        rc = cmd_use(SimpleNamespace(workspace=None))
        assert rc == 0
        err = capsys.readouterr().err
        assert "ws-a" in err or "repo-a" in err

    def test_unknown_errors(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        rc = cmd_use(SimpleNamespace(workspace="ws-z"))
        assert rc == 1
        assert read_active_workspace() is None

    def test_no_registry_errors(self):
        rc = cmd_use(SimpleNamespace(workspace="ws-a"))
        assert rc == 1
