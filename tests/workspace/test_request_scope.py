"""Request-local workspace scope, from the transport stamp to the row order.

One daemon serves every host on the machine. What scopes a read is the working
directory the request carried and nothing else — no installation-wide pointer,
no daemon directory, no memory of the previous caller. These tests follow that
evidence the whole way: the relay stamps it, the tool boundary reads it, the
resolver turns it into a typed outcome, and the searcher orders rows by it.

A request with no usable evidence is unresolved *with a reason*, never widened
to every workspace.
"""
from __future__ import annotations

import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.retrieval.searcher import SemanticSearcher
from daecore.salience.situation import build_situation
from daecore.workspace.registry import (
    WorkspaceEntry,
    register_workspace,
    set_workspace_disabled,
)
from daecore.workspace.scope import (
    WorkspaceScope,
    current_process_scope,
    resolve_request_scope,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    root.mkdir(parents=True, exist_ok=True)
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root.resolve()),
        added_at="2026-06-20T00:00:00Z",
    )


def _fake_global_config(default="active"):
    return SimpleNamespace(
        is_global=True,
        cross_workspace=SimpleNamespace(default=default),
        embedder_model="m",
    )


# ---------------------------------------------------------------------------
# The typed outcome
# ---------------------------------------------------------------------------

class TestWorkspaceScopeValue:
    def test_a_resolved_scope_carries_no_reason(self):
        with pytest.raises(ValueError, match="carries no reason"):
            WorkspaceScope(state="resolved", workspace_id="ws-a", reason="no_request_root")

    def test_a_resolved_scope_requires_an_id(self):
        with pytest.raises(ValueError, match="requires an id"):
            WorkspaceScope(state="resolved")

    def test_an_unresolved_scope_requires_a_reason(self):
        with pytest.raises(ValueError, match="requires a reason"):
            WorkspaceScope(state="unresolved")

    def test_an_unresolved_scope_carries_no_id(self):
        with pytest.raises(ValueError, match="carries no id"):
            WorkspaceScope(state="unresolved", workspace_id="ws-a", reason="no_request_root")

    def test_every_reason_explains_itself_with_a_remedy(self):
        from daecore.workspace.scope import _REASON_PROSE, _REASON_REMEDY

        for reason in _REASON_PROSE:
            text = WorkspaceScope.unresolved(reason).explain()
            assert _REASON_PROSE[reason] in text
            assert _REASON_REMEDY[reason] in text

    def test_a_named_disabled_refusal_says_which_workspace(self):
        scope = WorkspaceScope.unresolved(
            "workspace_disabled", display_name="alpha", root_path="/srv/alpha",
        )
        assert "'alpha'" in scope.explain()
        assert "`daecore enable alpha`" in scope.explain()

    def test_the_notice_names_the_disabled_workspace(self):
        from daecore.workspace.scope import unresolved_notice

        text = unresolved_notice("workspace_disabled", "alpha")
        assert text.startswith("corpus_workspace_unresolved: ")
        assert "'alpha'" in text
        assert "`daecore enable alpha`" in text


# ---------------------------------------------------------------------------
# Resolution from request evidence
# ---------------------------------------------------------------------------

class TestResolveRequestScope:
    def _registry(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        from daecore.workspace.registry import load_registry

        return load_registry()

    def test_a_root_resolves_to_its_workspace(self, tmp_path):
        reg = self._registry(tmp_path)
        scope = resolve_request_scope(reg, tmp_path / "a")
        assert (scope.state, scope.workspace_id) == ("resolved", "ws-a")

    def test_a_subdirectory_resolves_to_the_containing_workspace(self, tmp_path):
        reg = self._registry(tmp_path)
        deep = tmp_path / "a" / "src" / "pkg"
        deep.mkdir(parents=True)
        assert resolve_request_scope(reg, deep).workspace_id == "ws-a"

    def test_refresh_uses_the_same_containing_workspace_rule(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.retrieval_commands.refresh import (
            _require_registered_workspace,
        )

        reg = self._registry(tmp_path)
        deep = tmp_path / "a" / "src" / "pkg"
        deep.mkdir(parents=True)
        monkeypatch.chdir(deep)
        assert _require_registered_workspace(SimpleNamespace()) == reg.get("ws-a")

    def test_a_neutral_directory_is_unresolved_not_widened(self, tmp_path):
        reg = self._registry(tmp_path)
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        scope = resolve_request_scope(reg, outside)
        assert scope.state == "unresolved"
        assert scope.reason == "outside_registered_roots"

    def test_absent_evidence_is_unresolved(self, tmp_path):
        reg = self._registry(tmp_path)
        assert resolve_request_scope(reg, None).reason == "no_request_root"
        assert resolve_request_scope(reg, "   ").reason == "no_request_root"

    def test_relative_transport_evidence_is_unusable_not_daemon_relative(
        self, tmp_path, monkeypatch,
    ):
        reg = self._registry(tmp_path)
        monkeypatch.chdir(tmp_path / "a")
        scope = resolve_request_scope(reg, ".")
        assert scope.state == "unresolved"
        assert scope.reason == "unusable_request_root"

    def test_an_empty_registry_says_so(self, tmp_path):
        from daecore.workspace.registry import Registry

        scope = resolve_request_scope(Registry(), tmp_path)
        assert scope.reason == "no_workspaces_registered"

    def test_an_unreadable_registry_says_so(self, tmp_path):
        assert resolve_request_scope(None, tmp_path).reason == "registry_unreadable"

    def test_a_disabled_workspace_resolves_to_unresolved(self, tmp_path):
        self._registry(tmp_path)
        set_workspace_disabled("ws-a", True)
        from daecore.workspace.registry import load_registry

        scope = resolve_request_scope(load_registry(), tmp_path / "a")
        assert scope.reason == "workspace_disabled"
        # The refusal knows which workspace it is about — the remedy names it —
        # while the identity stays absent so the scope cannot act resolved.
        assert scope.display_name == "repo-a"
        assert scope.workspace_id is None

    def test_the_deepest_root_owns_a_nested_path(self, tmp_path):
        outer = tmp_path / "outer"
        inner = outer / "inner"
        register_workspace(_entry("ws-outer", outer, "outer"))
        register_workspace(_entry("ws-inner", inner, "inner"))
        from daecore.workspace.registry import load_registry

        reg = load_registry()
        assert resolve_request_scope(reg, inner / "x").workspace_id == "ws-inner"
        assert resolve_request_scope(reg, outer / "x").workspace_id == "ws-outer"

    def test_a_sibling_root_prefix_does_not_match(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "repo", "repo"))
        from daecore.workspace.registry import load_registry

        sibling = tmp_path / "repo-two"
        sibling.mkdir()
        scope = resolve_request_scope(load_registry(), sibling)
        assert scope.reason == "outside_registered_roots"

    def test_the_process_directory_is_ordinary_evidence(self, tmp_path, monkeypatch):
        self._registry(tmp_path)
        monkeypatch.chdir(tmp_path / "b")
        assert current_process_scope().workspace_id == "ws-b"

    def test_the_process_directory_outside_a_root_is_unresolved(
        self, tmp_path, monkeypatch,
    ):
        self._registry(tmp_path)
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        monkeypatch.chdir(outside)
        assert current_process_scope().state == "unresolved"


# ---------------------------------------------------------------------------
# Corpus selection from request evidence
# ---------------------------------------------------------------------------

class TestCorpusSelectionFromRequest:
    def test_concurrent_requests_from_different_roots_stay_separate(self, tmp_path):
        # The core concurrency proof. Three workspaces, one daemon: each
        # request's own directory decides its scope, in any interleaving.
        for name in ("a", "b", "c"):
            register_workspace(_entry(f"ws-{name}", tmp_path / name, f"repo-{name}"))
        cfg = _fake_global_config("active")

        def resolve(name):
            return server._resolve_workspace_ids(
                cfg, None, cwd=str(tmp_path / name),
            ).workspace_ids

        with ThreadPoolExecutor(max_workers=8) as pool:
            names = ["a", "b", "c"] * 12
            results = list(pool.map(resolve, names))
        assert results == [(f"ws-{n}",) for n in names]

    def test_a_request_with_no_evidence_is_unresolved_with_a_reason(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        out = server._resolve_workspace_ids(_fake_global_config(), None, cwd=None)
        assert (out.state, out.reason) == ("unresolved", "no_request_root")

    def test_an_arbitrary_unmatched_directory_stays_unresolved(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        spoofed = tmp_path / "not-a-workspace"
        spoofed.mkdir()
        out = server._resolve_workspace_ids(
            _fake_global_config(), None, cwd=str(spoofed),
        )
        assert (out.state, out.reason) == ("unresolved", "outside_registered_roots")

    def test_a_disabled_request_workspace_is_unresolved(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        set_workspace_disabled("ws-a", True)
        out = server._resolve_workspace_ids(
            _fake_global_config(), None, cwd=str(tmp_path / "a"),
        )
        assert (out.state, out.reason) == ("unresolved", "workspace_disabled")
        assert out.display_name == "repo-a"

    def test_explicit_all_fails_closed_when_the_registry_is_unreadable(
        self, monkeypatch,
    ):
        from daecore.server import scoping

        monkeypatch.setattr(scoping, "_load_registry_or_none", lambda: None)
        out = server._resolve_workspace_ids(_fake_global_config(), "all")
        assert (out.state, out.reason) == ("unresolved", "registry_unreadable")

    def test_named_selector_reports_an_unreadable_registry(self, monkeypatch):
        from daecore.server import scoping

        monkeypatch.setattr(scoping, "_load_registry_or_none", lambda: None)
        with pytest.raises(ValueError, match="registry could not be read"):
            server._resolve_workspace_ids(_fake_global_config(), "alpha")

    def test_active_names_this_requests_own_workspace(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        out = server._resolve_workspace_ids(
            _fake_global_config(), "active", cwd=str(tmp_path / "b"),
        )
        assert out.workspace_ids == ("ws-b",)

    def test_current_is_the_same_word(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        out = server._resolve_workspace_ids(
            _fake_global_config(), "current", cwd=str(tmp_path / "a"),
        )
        assert out.workspace_ids == ("ws-a",)

    def test_active_fails_loud_when_the_request_resolves_to_nothing(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        with pytest.raises(ValueError, match="own workspace"):
            server._resolve_workspace_ids(
                _fake_global_config(), "active", cwd=str(outside),
            )

    def test_the_global_posture_boosts_the_requests_workspace(self, tmp_path):
        for name in ("a", "b"):
            register_workspace(_entry(f"ws-{name}", tmp_path / name, f"repo-{name}"))
        cfg = _fake_global_config("global")
        sel_a, local_a, floor_a = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "a"),
        )
        sel_b, local_b, _ = server._resolve_scoping(cfg, None, cwd=str(tmp_path / "b"))
        assert (local_a, local_b) == (("ws-a",), ("ws-b",))
        assert sel_a.state == sel_b.state == "merged"
        assert floor_a is not None

    def test_the_global_posture_without_evidence_is_pure_relevance(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        selection, local, floor = server._resolve_scoping(
            _fake_global_config("global"), None, cwd=None,
        )
        assert (selection.state, local, floor) == ("merged", None, None)


# ---------------------------------------------------------------------------
# End to end: request directory -> selection -> row ordering
# ---------------------------------------------------------------------------

class _ScopeStubSearcher(SemanticSearcher):
    """A searcher whose row fetch is stubbed to synthetic workspace-tagged rows,
    so `_scope_reorder` runs without a real index."""

    def __init__(self, rows_by_rowid):
        self._rows = rows_by_rowid
        self.conn = None
        self._early_exit_threshold = 0.5
        self._paraphrase_dense_min = 0.6

    def _fetch_rows(self, rowids):
        return [self._rows[int(r)] for r in rowids if int(r) in self._rows]

    def _fetch_scope_rows(self, rowids):
        return {int(r): self._rows[int(r)] for r in rowids if int(r) in self._rows}

    def _to_result(self, row, score=None):
        return {
            'chunk_id': row['rowid'],
            'workspace_id': row.get('workspace_id'),
            'score': round(float(score), 4) if score is not None else None,
        }


class TestRequestDirectoryReachesRowOrder:
    def _searcher(self):
        rows = {1: {'rowid': 1, 'workspace_id': 'ws-a'},
                2: {'rowid': 2, 'workspace_id': 'ws-b'}}
        return _ScopeStubSearcher(rows)

    def test_each_request_lifts_its_own_workspaces_row(self, tmp_path, monkeypatch):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        # A boost exceeding the one-rank gap (1/n = 0.5 for n=2) lifts the local
        # row from behind to ahead; floor=0 admits the foreign row so only the
        # boost decides the order.
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.6")
        monkeypatch.setenv("DAECORE_RECALL_FOREIGN_FLOOR", "0")
        cfg = _fake_global_config("global")

        _, local_a, floor_a = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "a"),
        )
        assert local_a == ("ws-a",)
        out_a = self._searcher()._scope_reorder(
            [2, 1], {1: 0.9, 2: 0.9},
            local_workspace_ids=local_a, foreign_floor=floor_a,
        )
        assert out_a == [1, 2]

        _, local_b, floor_b = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "b"),
        )
        assert local_b == ("ws-b",)
        out_b = self._searcher()._scope_reorder(
            [1, 2], {1: 0.9, 2: 0.9},
            local_workspace_ids=local_b, foreign_floor=floor_b,
        )
        assert out_b == [2, 1]


# ---------------------------------------------------------------------------
# Tool-boundary extraction of the stamped directory
# ---------------------------------------------------------------------------

class TestExtractRequestCwd:
    def test_none_ctx(self):
        assert server._extract_request_cwd(None) is None

    def test_request_context_none(self):
        ctx = SimpleNamespace(request_context=None)
        assert server._extract_request_cwd(ctx) is None

    def test_meta_model_extra_cwd(self):
        meta = SimpleNamespace(model_extra={"cwd": "C:/projects/wsA"})
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta=meta))
        assert server._extract_request_cwd(ctx) == "C:/projects/wsA"

    def test_meta_attr_cwd(self):
        meta = SimpleNamespace(model_extra=None, cwd="C:/projects/wsB")
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta=meta))
        assert server._extract_request_cwd(ctx) == "C:/projects/wsB"

    def test_meta_dict_cwd(self):
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta={"cwd": "C:/x"}))
        assert server._extract_request_cwd(ctx) == "C:/x"

    def test_meta_none(self):
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta=None))
        assert server._extract_request_cwd(ctx) is None

    def test_blank_cwd_is_none(self):
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta={"cwd": "   "}))
        assert server._extract_request_cwd(ctx) is None

    def test_request_context_raises_value_error(self):
        class _Ctx:
            @property
            def request_context(self):
                raise ValueError("Context is not available outside of a request")

        assert server._extract_request_cwd(_Ctx()) is None

    def test_real_request_params_meta_roundtrip(self):
        # The daemon reads the relay's `_meta.cwd` off the real MCP request
        # model. The SDK normalizes the open `_meta` object to a dict before
        # exposing it as `ctx.request_context.meta`.
        mcp_types = pytest.importorskip("mcp.types")
        params = mcp_types.RequestParams.model_validate(
            {"_meta": {"progressToken": 7, "cwd": "C:/projects/wsReal"}}
        )
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta=params.meta))
        assert server._extract_request_cwd(ctx) == "C:/projects/wsReal"


class TestSituationCwd:
    def test_cwd_populated_from_payload(self):
        sit = build_situation({"file": "src/x.py", "cwd": "C:/projects/wsA"})
        assert sit.cwd == "C:/projects/wsA"

    def test_cwd_absent_defaults_none(self):
        assert build_situation({"file": "src/x.py"}).cwd is None

    def test_cwd_blank_is_none(self):
        assert build_situation({"cwd": ""}).cwd is None


# ---------------------------------------------------------------------------
# Relay-side stamp (file-path import keeps the relay native-free invariant)
# ---------------------------------------------------------------------------

def _load_relay():
    relay_file = (
        Path(__file__).resolve().parents[2]
        / "src" / "daecore" / "scripts" / "mcp_relay.py"
    )
    spec = importlib.util.spec_from_file_location(
        "daecore_mcp_relay_scope_under_test", relay_file
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRelayStampTransportMeta:
    def test_request_meta_merged_not_replaced(self):
        relay = _load_relay()
        frame = {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "recall_x", "arguments": {},
                       "_meta": {"progressToken": 9}},
        }
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsA", episode=None)
        assert frame["params"]["_meta"] == {
            "progressToken": 9, "cwd": "C:/projects/wsA",
        }

    def test_request_without_params_gets_meta(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 2, "method": "tools/call"}
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsB", episode=None)
        assert frame["params"] == {"_meta": {"cwd": "C:/projects/wsB"}}

    def test_notification_not_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        relay._stamp_transport_meta(frame)
        assert "params" not in frame

    def test_response_not_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 3, "result": {}}
        relay._stamp_transport_meta(frame)
        assert "params" not in frame

    def test_no_cwd_no_episode_is_noop(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                 "params": {"name": "x"}}
        relay._stamp_transport_meta(frame, cwd=None, episode=None)
        assert "_meta" not in frame["params"]

    def test_initialize_request_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
                 "params": {"protocolVersion": "x"}}
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsC", episode=None)
        assert frame["params"]["_meta"]["cwd"] == "C:/projects/wsC"

    def test_launch_cwd_captured_at_import(self):
        relay = _load_relay()
        assert relay._LAUNCH_CWD is None or isinstance(relay._LAUNCH_CWD, str)

    def test_episode_stamped_alongside_cwd(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}
        relay._stamp_transport_meta(frame, cwd="C:\\ws", episode="ep-test")
        meta = frame["params"]["_meta"]
        assert meta["cwd"] == "C:\\ws"
        assert meta["daecore/episode"] == "ep-test"

    def test_module_episode_is_stable_uuid(self):
        relay = _load_relay()
        assert isinstance(relay._EPISODE, str) and len(relay._EPISODE) == 36
        frame_a = {"jsonrpc": "2.0", "id": 1, "method": "x", "params": {}}
        frame_b = {"jsonrpc": "2.0", "id": 2, "method": "x", "params": {}}
        relay._stamp_transport_meta(frame_a)
        relay._stamp_transport_meta(frame_b)
        assert (frame_a["params"]["_meta"]["daecore/episode"]
                == frame_b["params"]["_meta"]["daecore/episode"])

    def test_episode_only_still_stamps(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
        relay._stamp_transport_meta(frame, cwd=None, episode="ep-solo")
        assert frame["params"]["_meta"] == {"daecore/episode": "ep-solo"}
