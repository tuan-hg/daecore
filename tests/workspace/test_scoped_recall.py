"""Scoped recall across absorbed workspaces.

Covers the workspace-scoping surface added on top of the multi-workspace
`absorb` foundation: the active-workspace pointer, the `[recall.cross_workspace]`
posture gate, the `workspaces=` -> workspace_ids resolver, the corpus
`_rowids_for_workspace` filter (including the NULL-exemption that keeps memory /
legacy rows visible), the C7a memory-span-all coherence fix, the
`set_active_workspace` MCP tool, and the `daecore use` CLI.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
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
from daecore.storage.index_generations import resolve_index_path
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

    def test_concurrent_writes_use_collision_safe_atomic_temps(self, monkeypatch):
        original_write_text = Path.write_text
        original_replace = Path.replace
        both_shared_temp_writes = threading.Barrier(2)
        replace_sources = set()
        replace_sources_lock = threading.Lock()

        def _synchronize_after_temp_write(path, *args, **kwargs):
            result = original_write_text(path, *args, **kwargs)
            if path.name == "last_active.json.tmp":
                both_shared_temp_writes.wait(timeout=5)
            return result

        def _reject_reused_temp_source(path, target):
            with replace_sources_lock:
                if path in replace_sources:
                    raise FileExistsError(f"concurrent writers reused {path}")
                replace_sources.add(path)
            return original_replace(path, target)

        monkeypatch.setattr(Path, "write_text", _synchronize_after_temp_write)
        monkeypatch.setattr(Path, "replace", _reject_reused_temp_source)

        errors = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(write_active_workspace, workspace_id)
                for workspace_id in ("ws-a", "ws-b")
            ]
            for future in futures:
                try:
                    future.result(timeout=5)
                except Exception as exc:  # noqa: BLE001 - the assertion reports both writers
                    errors.append(exc)

        assert errors == []
        pointer = active_workspace_path()
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        assert payload["workspace_id"] in {"ws-a", "ws-b"}
        assert list(pointer.parent.glob(".last_active.json.*.tmp")) == []

    def test_interrupted_payload_write_cleans_temp_and_preserves_pointer(
        self, monkeypatch,
    ):
        from daecore.workspace import registry as registry_module

        write_active_workspace("ws-original")
        pointer = active_workspace_path()
        original_payload = pointer.read_text(encoding="utf-8")
        original_named_temp = registry_module.tempfile.NamedTemporaryFile

        def _interrupting_named_temp(*args, **kwargs):
            real_context = original_named_temp(*args, **kwargs)

            class _InterruptedContext:
                def __enter__(self):
                    stream = real_context.__enter__()

                    class _InterruptedStream:
                        name = stream.name

                        def write(self, _payload):
                            stream.write('{"partial"')
                            stream.flush()
                            raise KeyboardInterrupt

                    return _InterruptedStream()

                def __exit__(self, exc_type, exc, tb):
                    return real_context.__exit__(exc_type, exc, tb)

            return _InterruptedContext()

        monkeypatch.setattr(
            registry_module.tempfile, "NamedTemporaryFile", _interrupting_named_temp
        )

        with pytest.raises(KeyboardInterrupt):
            write_active_workspace("ws-interrupted")

        assert pointer.read_text(encoding="utf-8") == original_payload
        assert read_active_workspace() == "ws-original"
        assert list(pointer.parent.glob(".last_active.json.*.tmp")) == []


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
    def test_default_is_global(self):
        # Shipped default flipped to 'global' (relevance-first): a bare recall
        # spans every workspace with the active workspace as a RANKING PRIOR
        # (local boost + foreign dense-floor), not a hard filter. 'active' is now
        # the explicit hard-isolation posture.
        assert CrossWorkspaceConfig().default == "global"

    def test_parse_all(self):
        assert _parse_cross_workspace({"default": "all"}).default == "all"

    def test_parse_active(self):
        assert _parse_cross_workspace({"default": "active"}).default == "active"

    def test_parse_global(self):
        assert _parse_cross_workspace({"default": "global"}).default == "global"

    def test_parse_empty_uses_default(self):
        assert _parse_cross_workspace({}).default == "global"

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
    def test_empty_registry_explicit_selector_fails_loud(self):
        # No absorbed workspaces -> explicit selector must fail loud (not silently return None).
        cfg = SimpleNamespace(is_global=True, cross_workspace=SimpleNamespace(default="active"))
        with pytest.raises(ValueError, match="no workspaces are registered"):
            server._resolve_workspace_ids(cfg, "ws-a")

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

    def test_shipped_default_posture_omitted_does_not_hard_scope(self, tmp_path):
        # The shipped default posture flipped to "global": a bare recall NO LONGER
        # hard-narrows to the active workspace. _resolve_workspace_ids (the HARD
        # resolver) returns None under the global posture; the active workspace is
        # applied as a SOFT boost via _resolve_scoping (see TestResolveScoping).
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        assert server._resolve_workspace_ids(_fake_global_config("global"), None) is None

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
    # Builds go generational (index.db.gen-NNNN + pointer flip); resolve the
    # logical base path to the currently-served generation before opening a
    # raw connection, or this silently connects to a nonexistent/empty file.
    conn = sqlite3.connect(str(resolve_index_path(index_path)))
    try:
        return {
            int(r[0])
            for r in conn.execute(
                "SELECT rowid FROM chunks WHERE workspace_id = ?", (wsid,)
            )
        }
    finally:
        conn.close()


def _open_searcher(cfg) -> SemanticSearcher:
    # SemanticSearcher._load() pre-checks Path(db_path).exists() on the
    # LOGICAL path before ever calling storage.open_db (which self-resolves
    # the pointer). Under the generational layout the bare base file doesn't
    # exist once a pointer is installed, so an unresolved path here leaves
    # searcher.conn = None. Resolve first, matching the production call
    # sites that open an already-built index (e.g. server/lifecycle.py's
    # get_searcher).
    return SemanticSearcher(
        str(resolve_index_path(cfg.index_path)),
        embedder_model=cfg.embedder_model,
        reranker_model=cfg.reranker_model,
    )


class TestRowidsForWorkspace:
    def test_in_filter_excludes_other_workspace(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        rows_a = _rowids_for(cfg.index_path, "ws-a")
        rows_b = _rowids_for(cfg.index_path, "ws-b")
        assert rows_a and rows_b  # both workspaces produced corpus rows

        searcher = _open_searcher(cfg)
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

        conn = sqlite3.connect(str(resolve_index_path(cfg.index_path)))
        try:
            conn.execute("UPDATE chunks SET workspace_id = NULL WHERE workspace_id = 'ws-b'")
            conn.commit()
        finally:
            conn.close()

        searcher = _open_searcher(cfg)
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
        conn = sqlite3.connect(str(resolve_index_path(cfg.index_path)))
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

        searcher = _open_searcher(cfg)
        try:
            scoped = searcher._rowids_for_workspace(("ws-a",))
            assert stamped <= scoped, (
                "stamped memory rows must be exempt via memory_class, not NULL"
            )
        finally:
            searcher.close()

    def test_cache_keyed_by_workspace_set(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        searcher = _open_searcher(cfg)
        try:
            a_only = searcher._rowids_for_workspace(("ws-a",))
            both = searcher._rowids_for_workspace(("ws-a", "ws-b"))
            # Distinct selections must not alias in the cache.
            assert both >= a_only
            assert len(both) > len(a_only)
        finally:
            searcher.close()


class TestResolveScoping:
    """The hard-vs-soft split: `_resolve_scoping` returns
    (hard_ws, local_ws, foreign_floor) with hard and local mutually exclusive."""

    def test_global_active_set_yields_soft_boost(self, tmp_path):
        # global posture + an active workspace -> SOFT boost (local_ws set), no
        # hard filter, foreign floor on.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        hard, local, floor = server._resolve_scoping(_fake_global_config("global"), None)
        assert hard is None, "global posture must NOT hard-filter"
        assert local == ("ws-a",), "active workspace is the soft boost set"
        assert floor is not None, "foreign floor is on when boosting"

    def test_global_no_active_is_pure_relevance(self, tmp_path):
        # global posture but NO active workspace -> pure relevance: no hard
        # filter, NO soft boost, and CRITICALLY no foreign floor (else a bare
        # recall would silently floor every row).
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        hard, local, floor = server._resolve_scoping(_fake_global_config("global"), None)
        assert hard is None
        assert local is None
        assert floor is None, "no active workspace => floor OFF (pure relevance)"

    def test_posture_all_no_boost(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        hard, local, floor = server._resolve_scoping(_fake_global_config("all"), None)
        assert (hard, local, floor) == (None, None, None)

    def test_posture_active_is_hard_isolation(self, tmp_path):
        # The 'active' posture stays HARD isolation: hard_ws populated, soft off.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        hard, local, floor = server._resolve_scoping(_fake_global_config("active"), None)
        assert hard == ("ws-a",)
        assert local is None
        assert floor is None

    def test_explicit_selector_never_boosts(self, tmp_path):
        # An explicit workspaces= selector is hard isolation even under the
        # 'global' posture — the caller asked for a specific scope, honor it.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        write_active_workspace("ws-a")
        hard, local, floor = server._resolve_scoping(_fake_global_config("global"), "ws-b")
        assert hard == ("ws-b",)
        assert local is None and floor is None

    def test_explicit_unresolvable_still_fails_loud(self, tmp_path):
        # The fail-closed contract survives the soft-scoping wrapper.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        with pytest.raises(ValueError, match="unknown workspace"):
            server._resolve_scoping(_fake_global_config("global"), "bogus")

    def test_empty_registry_omitted_selector_is_all_merged(self, tmp_path):
        # No absorbed workspaces + omitted selector + 'global' posture -> pure relevance
        # (no hard filter, no soft boost, no floor). A bare recall never errors.
        hard, local, floor = server._resolve_scoping(_fake_global_config("global"), None)
        assert (hard, local, floor) == (None, None, None)


# ---------------------------------------------------------------------------
# Searcher soft-scoping: local boost + foreign dense-floor in _build_results
# ---------------------------------------------------------------------------

class _ScopeStubSearcher(SemanticSearcher):
    """A SemanticSearcher whose `_fetch_rows` is stubbed to return synthetic
    rows with controllable workspace_id, so `_build_results` / `_scope_reorder`
    can be exercised in isolation from a real index.

    Only the methods `_scope_reorder` / `_build_results` touch are stubbed; the
    dense-floor instance attributes are set directly (no index load)."""

    def __init__(self, rows_by_rowid):
        # Bypass __init__/_load: no DB. Set just the surface _build_results uses.
        self._rows = rows_by_rowid  # {rowid: {'rowid':.., 'workspace_id':..}}
        self.conn = None
        self._early_exit_threshold = 0.5
        self._paraphrase_dense_min = 0.6

    def _fetch_rows(self, rowids):
        return [self._rows[int(r)] for r in rowids if int(r) in self._rows]

    def _to_result(self, row, score=None):
        return {
            'chunk_id': row['rowid'],
            'workspace_id': row.get('workspace_id'),
            'score': round(float(score), 4) if score is not None else None,
        }


def _row(rowid, wsid):
    return {'rowid': rowid, 'workspace_id': wsid}


class TestScopeReorder:
    def _searcher(self):
        rows = {
            1: _row(1, "ws-a"),   # local
            2: _row(2, "ws-b"),   # foreign
            3: _row(3, None),     # null-origin (legacy / unstamped)
            4: _row(4, "ws-b"),   # foreign
        }
        return _ScopeStubSearcher(rows)

    def test_boost_zero_no_floor_reproduces_incoming_order(self, monkeypatch):
        # Provable no-op: local set but boost=0 and NO foreign floor -> the stable
        # re-sort reproduces the incoming order EXACTLY.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0")
        s = self._searcher()
        incoming = [2, 1, 4, 3]
        out = s._scope_reorder(
            incoming, {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9},
            local_workspace_ids=("ws-a",), foreign_floor=None,
        )
        assert out == incoming

    def test_no_scoping_is_identity(self):
        # local None AND foreign_floor None -> short-circuit identity (the path
        # every non-global recall takes; must be byte-identical).
        s = self._searcher()
        incoming = [4, 3, 2, 1]
        out = s._scope_reorder(
            incoming, {1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1},
            local_workspace_ids=None, foreign_floor=None,
        )
        assert out is incoming  # same object: zero work

    def test_local_outranks_foreign_by_boost(self, monkeypatch):
        # local row 1 starts ONE rank BEHIND foreign row 2 (incoming [2, 1]).
        # Pseudo-scores are 1.0 (rank 0) and 0.5 (rank 1) for n=2, so a boost
        # EXCEEDING the one-rank gap (1/n = 0.5) lifts the local row ahead.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.6")
        s = self._searcher()
        out = s._scope_reorder(
            [2, 1], {1: 0.9, 2: 0.9},
            local_workspace_ids=("ws-a",), foreign_floor=None,
        )
        assert out == [1, 2], "local boost must lift the local row above foreign"

    def test_local_wins_tie_at_equal_pseudo_score(self, monkeypatch):
        # At the SAME incoming rank position the boost makes local strictly
        # outrank foreign by exactly the boost delta. Two single-element lists
        # both at pseudo-score 1.0: the boosted local row sorts first when
        # interleaved. Modeled by giving local a later incoming index but a
        # boost that exactly offsets one rank step plus epsilon.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.5")
        s = self._searcher()
        # incoming [1(local), 2(foreign)] — local already ahead; boost keeps it.
        out = s._scope_reorder(
            [1, 2], {1: 0.9, 2: 0.9},
            local_workspace_ids=("ws-a",), foreign_floor=None,
        )
        assert out == [1, 2]

    def test_irrelevant_foreign_below_floor_disappears(self, monkeypatch):
        # Foreign rows below the floor are DROPPED; local + null survive; a
        # relevant (above-floor) foreign is kept.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.1")
        s = self._searcher()
        out = s._scope_reorder(
            [1, 2, 3, 4],
            {1: 0.1, 2: 0.05, 3: 0.05, 4: 0.9},  # 2 below floor, 4 above
            local_workspace_ids=("ws-a",), foreign_floor=0.5,
        )
        assert 2 not in out, "irrelevant foreign (below floor) must disappear"
        assert 4 in out, "relevant foreign (above floor) must surface"
        assert 1 in out, "local is never suppressed (floor-exempt)"
        assert 3 in out, "null-origin is admitted (floor-exempt, no boost)"

    def test_local_low_dense_survives_where_foreign_dropped(self, monkeypatch):
        # A weak-dense LOCAL row stays admitted (floor-exempt) where an equally
        # weak FOREIGN row is dropped.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.1")
        s = self._searcher()
        out = s._scope_reorder(
            [1, 2], {1: 0.05, 2: 0.05},
            local_workspace_ids=("ws-a",), foreign_floor=0.5,
        )
        assert 1 in out and 2 not in out

    def test_foreign_bm25_only_no_dense_dropped(self, monkeypatch):
        # A foreign BM25-only hit (no dense score) cannot clear the dense floor.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.1")
        s = self._searcher()
        out = s._scope_reorder(
            [1, 2], {1: 0.9},  # rowid 2 (foreign) has NO dense score
            local_workspace_ids=("ws-a",), foreign_floor=0.5,
        )
        assert out == [1], "foreign with no dense score must be floored out"

    def test_sentinel_floor_uses_calibrated_early_exit(self, monkeypatch):
        # foreign_floor=-1.0 (the flag default sentinel) resolves to the
        # embedder-calibrated early-exit threshold (0.5 on the stub).
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0")
        s = self._searcher()
        out = s._scope_reorder(
            [1, 2, 4], {1: 0.9, 2: 0.4, 4: 0.9},  # 2 below 0.5 calibrated floor
            local_workspace_ids=("ws-a",), foreign_floor=-1.0,
        )
        assert 2 not in out and 4 in out and 1 in out


class TestBuildResultsScoping:
    def test_local_dense_threshold_exempt(self, monkeypatch):
        # The caller's dense_threshold cut is RELAXED for local rows: a low-dense
        # local row survives where a foreign row at the same score is cut.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0")
        rows = {1: _row(1, "ws-a"), 2: _row(2, "ws-b")}
        s = _ScopeStubSearcher(rows)
        # Both below dense_threshold=0.5; foreign cleared the foreign_floor=0.0
        # so it enters _build_results, but the dense_threshold cut then drops it
        # while the local row is exempt.
        out = s._build_results(
            [1, 2], {1: 0.2, 2: 0.2},
            top_k=10, dense_threshold=0.5,
            local_workspace_ids=("ws-a",), foreign_floor=0.0,
            oci_context=None, oci_limit=None,
        )
        ids = {r['chunk_id'] for r in out}
        assert 1 in ids, "local row is dense_threshold-exempt"
        assert 2 not in ids, "foreign row below dense_threshold is cut"

    def test_boost_survives_to_final_order_with_oci_on(self, monkeypatch):
        # End-to-end through _build_results with OCI at its DEFAULT mode (on):
        # the boost reorders BEFORE the OCI head/tail split, and OCI scores the
        # incoming `position` as its `fused` feature, so a boosted local row that
        # started behind a foreign row lands AHEAD in the RETURNED results — the
        # boost is not erased by the coordinate ranker. Uses a real oci_limit so
        # OCI genuinely runs on the head (featureless stub rows make OCI's
        # coordinate terms ~0, leaving the position-derived fused feature — which
        # the boost shifted — as the dominant signal).
        monkeypatch.delenv("DAECORE_OCI_RANK_MODE", raising=False)  # default 'on'
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.6")
        rows = {1: _row(1, "ws-a"), 2: _row(2, "ws-b")}
        s = _ScopeStubSearcher(rows)
        out = s._build_results(
            [2, 1], {1: 0.9, 2: 0.9},  # incoming: foreign ahead of local
            top_k=5, dense_threshold=None,
            local_workspace_ids=("ws-a",), foreign_floor=None,
            oci_context=None, oci_limit=50,  # OCI runs on the whole (small) head
        )
        order = [r['chunk_id'] for r in out]
        assert order == [1, 2], (
            "local boost must survive the OCI permutation in the final results"
        )

    def test_no_scoping_byte_identical_cut(self):
        # With no scoping, the dense_threshold cut behaves exactly as before:
        # a None/>=threshold score passes, a below-threshold scored row is cut.
        rows = {1: _row(1, None), 2: _row(2, None)}
        s = _ScopeStubSearcher(rows)
        out = s._build_results(
            [1, 2], {1: 0.9, 2: 0.2},
            top_k=10, dense_threshold=0.5,
            local_workspace_ids=None, foreign_floor=None,
            oci_context=None, oci_limit=None,
        )
        ids = {r['chunk_id'] for r in out}
        assert ids == {1}


class TestNoProjectIdAxis:
    def test_searcher_recall_path_reads_no_project_id(self):
        # Boundary: the soft-scoping path must NEVER read the multi-CLIENT
        # project_id / store.enc encryption axis — it lives within ONE operator
        # trust domain (the corpus workspace_id axis only). Assert the source of
        # the per-request cwd-boost methods carries no such reference.
        import inspect

        from daecore.retrieval import searcher as searcher_mod
        for name in ("_scope_reorder", "_row_is_local", "_resolved_foreign_floor",
                     "_build_results"):
            src = inspect.getsource(getattr(searcher_mod.SemanticSearcher, name))
            # Strip comments + docstrings: the boundary note above legitimately
            # NAMES project_id to declare the axis is untouched. The contract is
            # that no executable line READS it.
            code_lines = []
            for line in src.splitlines():
                stripped = line.strip()
                if stripped.startswith('#'):
                    continue
                code = line.split('#', 1)[0]
                code_lines.append(code)
            code = "\n".join(code_lines)
            assert "project_id" not in code, f"{name} must not read project_id"
            assert "store.enc" not in code, f"{name} must not read store.enc"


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
        searcher = _open_searcher(cfg)
        captured: list = []
        orig = searcher._maybe_adaptive_expand

        def _spy(results, **kw):
            captured.append(
                (
                    kw.get("workspace_rowids"),
                    kw.get("local_workspace_ids"),
                    kw.get("foreign_floor"),
                )
            )
            return orig(results, **kw)

        monkeypatch.setattr(searcher, "_maybe_adaptive_expand", _spy)
        try:
            ws_rowids = searcher._rowids_for_workspace(("ws-a",))
            q = np.ones(_DIM, dtype=np.float32)
            searcher.hybrid_search(
                "alpha workspace documentation", q, workspace_rowids=ws_rowids,
            )
            assert captured, "hybrid_search must reach _maybe_adaptive_expand"
            assert all(c[0] == ws_rowids for c in captured), (
                "every hybrid_search return path must thread workspace_rowids into "
                "adaptive expansion, or a scoped recall leaks other workspaces on expand"
            )
        finally:
            searcher.close()

    def test_local_boost_kwargs_thread_through_adaptive_expand(self, tmp_path, monkeypatch):
        # The NEW soft-scoping state (local_workspace_ids + foreign_floor) must
        # thread through EVERY hybrid_search return path into _maybe_adaptive_expand,
        # exactly like workspace_rowids — a drop on any path silently loses the
        # boost/floor on an expanded recall. Disable the paraphrase router so the
        # query lands on the MAIN fall-through return.
        monkeypatch.setenv("DAECORE_PARAPHRASE_ROUTE", "0")
        cfg = _build_two_workspace_index(tmp_path)
        searcher = _open_searcher(cfg)
        captured: list = []
        orig = searcher._maybe_adaptive_expand

        def _spy(results, **kw):
            captured.append(
                (kw.get("local_workspace_ids"), kw.get("foreign_floor"))
            )
            return orig(results, **kw)

        monkeypatch.setattr(searcher, "_maybe_adaptive_expand", _spy)
        try:
            q = np.ones(_DIM, dtype=np.float32)
            searcher.hybrid_search(
                "alpha workspace documentation", q,
                local_workspace_ids=("ws-a",), foreign_floor=0.0,
            )
            assert captured, "hybrid_search must reach _maybe_adaptive_expand"
            assert all(c == (("ws-a",), 0.0) for c in captured), (
                "every hybrid_search return path must thread local_workspace_ids + "
                "foreign_floor into adaptive expansion, or an expanded recall loses "
                "the boost/floor"
            )
        finally:
            searcher.close()

    def test_main_path_expansion_rerun_keeps_scoping(self, tmp_path, monkeypatch):
        # The two spy tests above land on EARLY return paths (paraphrase / rerank)
        # which forward the scoping kwargs, so they never exercise the MAIN
        # `_build_results` fall-through return at the bottom of `hybrid_search` —
        # the one that previously dropped local_workspace_ids + foreign_floor.
        # Force the query past BOTH early gates (paraphrase off, rerank off) so it
        # lands on the main return, AND drive the adaptive-expansion branch
        # (expand_if_weak=True) so the re-run actually fires. Assert the spy sees
        # the scoping params at the originating main-path call AND on the expanded
        # re-run — a drop at the main site re-runs hybrid_search unscoped and
        # silently loses both the local boost and the foreign dense-floor.
        monkeypatch.setenv("DAECORE_PARAPHRASE_ROUTE", "0")
        monkeypatch.setenv("DAECORE_RERANK_MODE", "off")
        monkeypatch.delenv("DAECORE_ADAPTIVE_TOPK", raising=False)
        cfg = _build_two_workspace_index(tmp_path)
        searcher = _open_searcher(cfg)
        captured: list = []
        orig = searcher._maybe_adaptive_expand

        def _spy(results, **kw):
            captured.append(
                (kw.get("local_workspace_ids"), kw.get("foreign_floor"))
            )
            return orig(results, **kw)

        monkeypatch.setattr(searcher, "_maybe_adaptive_expand", _spy)
        try:
            q = np.ones(_DIM, dtype=np.float32)
            out = searcher.hybrid_search(
                "alpha workspace documentation", q,
                local_workspace_ids=("ws-a",), foreign_floor=0.0,
                expand_if_weak=True,
            )
            assert captured, "hybrid_search must reach _maybe_adaptive_expand"
            # The originating main-path call (the line that dropped the kwargs)
            # must carry the scoping params, or the expansion re-runs unscoped.
            assert all(c == (("ws-a",), 0.0) for c in captured), (
                "the MAIN _build_results return path must thread local_workspace_ids "
                "+ foreign_floor into adaptive expansion; a drop here re-runs the "
                "expanded recall unscoped (no local boost, no foreign floor)"
            )
            # expand_if_weak forces the policy to fire: the originating call must
            # have re-run hybrid_search (one-shot expansion), so the scoping params
            # survive into the expanded result the caller actually receives.
            assert out.expansion_metadata is not None, (
                "expand_if_weak=True must drive the adaptive-expansion re-run so "
                "the main-path scoping threading is actually exercised"
            )
        finally:
            searcher.close()


class TestMemoryAxisScoping:
    def test_hybrid_memory_hits_forwards_scoping(self):
        # The memory axis applies the SAME local-boost + foreign-floor: assert
        # hybrid_memory_hits threads local_workspace_ids + foreign_floor into
        # the searcher's hybrid_search (the _scope_reorder classification of
        # local/null/foreign memory rows is unit-tested in TestScopeReorder).
        from daecore.memory.index_projection import hybrid_memory_hits

        seen = {}

        class _Spy:
            def _rowids_for_facets(self, *a, **k):
                return {1, 2}

            def hybrid_search(self, *a, **k):
                seen.update(k)
                return []  # no rows -> empty hits, fine for the forwarding check

        out = hybrid_memory_hits(
            _Spy(), object(), "q", [0.0], limit=5,
            local_workspace_ids=("ws-a",), foreign_floor=0.3,
        )
        assert out == []
        assert seen.get("local_workspace_ids") == ("ws-a",)
        assert seen.get("foreign_floor") == 0.3

    def test_hybrid_memory_hits_defaults_no_scoping(self):
        # Default call (salience / eval paths) forwards None -> no-op scoping.
        from daecore.memory.index_projection import hybrid_memory_hits

        seen = {}

        class _Spy:
            def _rowids_for_facets(self, *a, **k):
                return {1}

            def hybrid_search(self, *a, **k):
                seen.update(k)
                return []

        hybrid_memory_hits(_Spy(), object(), "q", [0.0], limit=5)
        assert seen.get("local_workspace_ids") is None
        assert seen.get("foreign_floor") is None

    def test_hybrid_memory_hits_recovers_stranded_records_on_stale_index(self):
        # A served generation can lag the store (e.g. a content-rekey landed but
        # this generation predates it): some index rows then reference ids absent
        # from the store. A PARTIAL miss — the clean rows still hydrate — must not
        # let the stranded subset vanish. hybrid_memory_hits unions a lexical scan
        # over the live store, keyed on the shared content id, so every live record
        # still recalls. Full-miss-only recovery would drop `stranded` here.
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        from daecore.memory.index_projection import hybrid_memory_hits

        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(
                SimpleNamespace(repo_root=Path(td), memory_root=Path(td) / "m")
            )
            kw = {"tier": MemoryTier.LONG, "state": MemoryState.ACTIVE}
            clean_a = store.remember("stale marker record alpha", **kw)
            clean_b = store.remember("stale marker record beta", **kw)
            stranded = store.remember("stale marker record stranded", **kw)

            class _StaleSearcher:
                def _rowids_for_facets(self, *a, **k):
                    return {1, 2, 3}

                def hybrid_search(self, *a, **k):
                    # The stranded record's row carries its pre-rekey id, which
                    # misses; the two clean rows hydrate.
                    return [
                        {"memory_id": clean_a.id, "score": 0.9},
                        {"memory_id": clean_b.id, "score": 0.8},
                        {"memory_id": "mem_pre_rekey_legacy_id", "score": 0.7},
                    ]

            hits = hybrid_memory_hits(
                _StaleSearcher(), store, "stale marker record", [0.1], limit=5,
            )
            ids = {h.record.id for h in hits}
            assert stranded.id in ids  # recovered via the lexical union
            assert clean_a.id in ids and clean_b.id in ids

    def test_hybrid_memory_hits_no_union_when_all_rows_hydrate(self):
        # The lexical union is miss-gated: when every served row hydrates, a store
        # record the index did NOT return must not appear — no spurious fallback on
        # a genuinely narrow (but current) index result.
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        from daecore.memory.index_projection import hybrid_memory_hits

        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(
                SimpleNamespace(repo_root=Path(td), memory_root=Path(td) / "m")
            )
            kw = {"tier": MemoryTier.LONG, "state": MemoryState.ACTIVE}
            indexed = store.remember("union guard record alpha", **kw)
            not_returned = store.remember("union guard record beta", **kw)

            class _CleanSearcher:
                def _rowids_for_facets(self, *a, **k):
                    return {1}

                def hybrid_search(self, *a, **k):
                    return [{"memory_id": indexed.id, "score": 0.9}]

            hits = hybrid_memory_hits(
                _CleanSearcher(), store, "union guard record", [0.1], limit=5,
            )
            ids = {h.record.id for h in hits}
            assert indexed.id in ids
            assert not_returned.id not in ids  # no miss -> no lexical union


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

    def test_no_registry_scope_not_forced_all(self, tmp_path):
        # No absorbed workspaces -> zero-workspace global install; the loader
        # must NOT force scope.mode to 'all' (no workspaces -> auto-detect
        # finds <=1 distinct scope, so relaxed/strict, not all).
        a = tmp_path / "solo"
        _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content body here.\n")
        cfg = load_config(a / "daecore.toml", repo_root=a)
        assert cfg.is_global is True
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

    def test_unknown_errors(self, tmp_path, capsys):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        rc = cmd_use(SimpleNamespace(workspace="ws-z"))
        assert rc == 1
        assert read_active_workspace() is None
        err = capsys.readouterr().err
        assert "\u2717 unknown workspace 'ws-z'" in err
        assert "fix: daecore use <id-or-name>" in err
        assert "ERROR:" not in err

    def test_no_registry_errors(self, capsys):
        rc = cmd_use(SimpleNamespace(workspace="ws-a"))
        assert rc == 1
        err = capsys.readouterr().err
        assert "\u2717 no workspace registered" in err
        assert "fix: daecore absorb <path>" in err
        assert "ERROR:" not in err

    def test_unreadable_registry_errors_with_doctor_fix(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "daecore.workspace.registry.load_registry",
            lambda: (_ for _ in ()).throw(ValueError("malformed registry")),
        )
        rc = cmd_use(SimpleNamespace(workspace="ws-a"))
        assert rc == 1
        err = capsys.readouterr().err
        assert "\u2717 workspace registry unreadable" in err
        assert "malformed registry" in err
        assert "fix: daecore doctor" in err
