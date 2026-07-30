"""Per-request cwd propagation for request-scoped active workspace.

The daemon is a shared singleton serving concurrent sessions from different
repos. Before this fix the active workspace (for the recall local-boost and the
``scope=active`` hard isolation) was resolved from ONE global pointer file
(``~/.daecore/last_active.json``), which two concurrent two-repo sessions
clobber. The native-free relay (``scripts/mcp_relay``) now stamps its launch cwd
onto every forwarded request as ``params._meta.cwd``; the daemon resolves the
active workspace REQUEST-SCOPED from that cwd.

Precedence (the crux of the fix): cwd is PRIMARY, the pointer is the FALLBACK.
A request whose cwd matches a registered workspace boosts THAT workspace
regardless of the pointer; a request with no cwd falls back to the pointer; a
cwd that matches no registered workspace resolves to None (NOT the pointer —
falling back would reintroduce the clobber).

These tests are pure (registry + resolver functions + a stub ctx); no ONNX /
FakeEmbedder index build is needed because the cwd seam lives entirely in the
active-workspace resolution, above the searcher.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.retrieval.searcher import SemanticSearcher
from daecore.salience.situation import build_situation
from daecore.workspace.registry import (
    WorkspaceEntry,
    register_workspace,
    write_active_workspace,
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
        sources_origin="toml",
        added_at="2026-06-20T00:00:00Z",
    )


def _fake_global_config(default="global"):
    return SimpleNamespace(
        is_global=True,
        cross_workspace=SimpleNamespace(default=default),
        embedder_model="m",
    )


# ---------------------------------------------------------------------------
# _resolve_active_workspace(cwd=...) — cwd precedence over the pointer
# ---------------------------------------------------------------------------

class TestResolveActiveWorkspaceCwd:
    def test_cwd_match_wins_over_pointer(self, tmp_path):
        # Pointer says ws-a, but the request's cwd is in ws-b's tree -> ws-b.
        # This is the whole fix: cwd is authoritative per request.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        write_active_workspace("ws-a")
        out = server._resolve_active_workspace(cwd=str(tmp_path / "b"))
        assert out == "ws-b"

    def test_cwd_in_subdirectory_resolves_to_workspace(self, tmp_path):
        # A recall is rarely issued AT the repo root; a cwd inside the tree must
        # still resolve via longest-root-wins containment.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        sub = tmp_path / "a" / "src" / "deep"
        sub.mkdir(parents=True, exist_ok=True)
        assert server._resolve_active_workspace(cwd=str(sub)) == "ws-a"

    def test_unregistered_cwd_falls_back_to_valid_pointer(self, tmp_path):
        # Hosts may launch from a neutral directory. Cwd is preferred, while
        # the validated active pointer is the strict secondary source.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        assert server._resolve_active_workspace(cwd=str(outside)) == "ws-a"

    def test_no_cwd_falls_back_to_pointer(self, tmp_path):
        # cwd absent (cold CLI / old relay / direct call) -> persisted pointer.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        assert server._resolve_active_workspace(cwd=None) == "ws-a"
        # Default arg (no cwd) is the same path.
        assert server._resolve_active_workspace() == "ws-a"

    def test_cwd_with_no_registry_resolves_none(self, tmp_path):
        # Single-repo (no registry file) + a cwd -> None, never an error.
        assert server._resolve_active_workspace(cwd=str(tmp_path)) is None


# ---------------------------------------------------------------------------
# _resolve_scoping(cwd=...) — request-scoped boost; concurrency non-interference
# ---------------------------------------------------------------------------

class TestResolveScopingCwd:
    def test_concurrent_requests_no_clobber(self, tmp_path):
        # The core concurrency proof. Pointer = ws-c (a THIRD workspace neither
        # request is in). A request stamped cwd=A boosts A; a request stamped
        # cwd=B boosts B; a request with NO cwd boosts the pointer (C). One
        # construction demonstrates cwd>pointer, request-scoping, and fallback.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        register_workspace(_entry("ws-c", tmp_path / "c", "repo-c"))
        write_active_workspace("ws-c")

        cfg = _fake_global_config("global")
        hard_a, local_a, floor_a = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "a")
        )
        hard_b, local_b, floor_b = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "b")
        )
        hard_n, local_n, floor_n = server._resolve_scoping(cfg, None, cwd=None)

        assert local_a == ("ws-a",), "cwd=A boosts A, not the pointer C"
        assert local_b == ("ws-b",), "cwd=B boosts B (no clobber from A)"
        assert local_n == ("ws-c",), "no cwd falls back to the pointer C"
        # All three are soft boosts (global posture): no hard filter, floor on.
        assert hard_a.state == hard_b.state == hard_n.state == "merged"
        assert floor_a is not None and floor_b is not None and floor_n is not None

    def test_cwd_boost_overrides_pointer_under_global(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        write_active_workspace("ws-a")
        _, local, _ = server._resolve_scoping(
            _fake_global_config("global"), None, cwd=str(tmp_path / "b")
        )
        assert local == ("ws-b",)

    def test_unregistered_cwd_uses_pointer_for_global_prior(self, tmp_path):
        # A neutral launch directory falls back to the validated pointer.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-a")
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        hard, local, floor = server._resolve_scoping(
            _fake_global_config("global"), None, cwd=str(outside)
        )
        assert hard.state == "merged"
        assert local == ("ws-a",)
        assert floor is not None


# ---------------------------------------------------------------------------
# End-to-end: cwd -> _resolve_scoping -> _scope_reorder row ordering
# ---------------------------------------------------------------------------

class _ScopeStubSearcher(SemanticSearcher):
    """A SemanticSearcher with `_fetch_rows` stubbed to synthetic workspace-
    tagged rows, so `_scope_reorder` runs without a real index (mirrors the
    stub in test_scoped_recall.py)."""

    def __init__(self, rows_by_rowid):
        self._rows = rows_by_rowid
        self.conn = None
        self._early_exit_threshold = 0.5
        self._paraphrase_dense_min = 0.6

    def _fetch_rows(self, rowids):
        return [self._rows[int(r)] for r in rowids if int(r) in self._rows]

    def _fetch_scope_rows(self, rowids):
        # `_scope_reorder` classifies over the two-column projection, whose
        # real implementation returns {} on conn=None — which would classify
        # every synthetic row 'null' and silently no-op the boost this test
        # exists to prove. Serve the projection from the same rows.
        return {
            int(r): self._rows[int(r)] for r in rowids if int(r) in self._rows
        }

    def _to_result(self, row, score=None):
        return {
            'chunk_id': row['rowid'],
            'workspace_id': row.get('workspace_id'),
            'score': round(float(score), 4) if score is not None else None,
        }


class TestCwdEndToEndOrdering:
    """Tie the per-request cwd ALL THE WAY THROUGH to row ordering: cwd resolves
    the active workspace -> _resolve_scoping yields its local-boost set ->
    _scope_reorder lifts that workspace's row. This is the literal task spec
    (cwd=A boosts A's rows; cwd=B boosts B's rows) proven in one chain rather
    than decomposed across the already-landed cwd-recall boost tests."""

    def _searcher(self):
        # Row 1 belongs to ws-a, row 2 to ws-b. Equal incoming pseudo-scores;
        # the boost is what breaks the tie toward the request's workspace.
        rows = {1: {'rowid': 1, 'workspace_id': 'ws-a'},
                2: {'rowid': 2, 'workspace_id': 'ws-b'}}
        return _ScopeStubSearcher(rows)

    def test_cwd_a_boosts_a_row_cwd_b_boosts_b_row(self, tmp_path, monkeypatch):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        # Pointer is a THIRD nonexistent target so only cwd decides the boost.
        write_active_workspace("ws-c")
        # A boost exceeding the one-rank gap (1/n = 0.5 for n=2) lifts the local
        # row from behind to ahead. Floor=0 so the foreign row is always admitted
        # and only the boost decides the order (isolate the property under test).
        monkeypatch.setenv("DAECORE_RECALL_LOCAL_BOOST", "0.6")
        monkeypatch.setenv("DAECORE_RECALL_FOREIGN_FLOOR", "0")
        cfg = _fake_global_config("global")

        # Request from ws-A's tree: _resolve_scoping must yield local=(ws-a,).
        _, local_a, floor_a = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "a")
        )
        assert local_a == ("ws-a",)
        s = self._searcher()
        # Incoming order puts the local row (1=ws-a) BEHIND the foreign (2=ws-b).
        out_a = s._scope_reorder(
            [2, 1], {1: 0.9, 2: 0.9},
            local_workspace_ids=local_a, foreign_floor=floor_a,
        )
        assert out_a == [1, 2], "cwd=A must boost ws-a's row to the front"

        # Same construction, request from ws-B's tree -> ws-b's row wins.
        _, local_b, floor_b = server._resolve_scoping(
            cfg, None, cwd=str(tmp_path / "b")
        )
        assert local_b == ("ws-b",)
        s2 = self._searcher()
        out_b = s2._scope_reorder(
            [1, 2], {1: 0.9, 2: 0.9},
            local_workspace_ids=local_b, foreign_floor=floor_b,
        )
        assert out_b == [2, 1], "cwd=B must boost ws-b's row to the front"


# ---------------------------------------------------------------------------
# Fail-closed: explicit active still raises when neither source resolves
# ---------------------------------------------------------------------------

class TestExplicitIsolationFailsClosedWithCwd:
    def test_explicit_active_with_cwd_match(self, tmp_path):
        # Explicit active resolved from cwd (no pointer needed) -> hard isolation.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        out = server._resolve_workspace_ids(
            _fake_global_config("global"), "active", cwd=str(tmp_path / "b")
        )
        assert out.state == "pinned"
        assert out.workspace_ids == ("ws-b",)

    def test_explicit_active_unresolvable_cwd_fails_loud(self, tmp_path):
        # Explicit active with an unregistered cwd AND no pointer still raises.
        # The fail-closed isolation contract must survive the cwd path.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        with pytest.raises(ValueError, match="no active workspace"):
            server._resolve_workspace_ids(
                _fake_global_config("global"), "active", cwd=str(outside)
            )

    def test_explicit_active_cwd_match_overrides_stale_pointer(self, tmp_path):
        # Pointer is stale (names a forgotten ws); cwd resolves it -> hard set.
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        write_active_workspace("ws-gone")
        out = server._resolve_workspace_ids(
            _fake_global_config("global"), "active", cwd=str(tmp_path / "a")
        )
        assert out.state == "pinned"
        assert out.workspace_ids == ("ws-a",)


# ---------------------------------------------------------------------------
# Tool-boundary cwd extraction from ctx.request_context.meta
# ---------------------------------------------------------------------------

class TestExtractRequestCwd:
    def test_none_ctx(self):
        assert server._extract_request_cwd(None) is None

    def test_request_context_none(self):
        # The test/CLI stub ctx exposes request_context=None.
        ctx = SimpleNamespace(request_context=None)
        assert server._extract_request_cwd(ctx) is None

    def test_meta_model_extra_cwd(self):
        # Real MCP shape: meta is a RequestParams.Meta with cwd in model_extra.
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
        # MCPServer raises ValueError outside a request; treated as no-cwd.
        class _Ctx:
            @property
            def request_context(self):
                raise ValueError("Context is not available outside of a request")

        assert server._extract_request_cwd(_Ctx()) is None

    def test_real_request_params_meta_roundtrip(self):
        # End-to-end seam: the daemon reads the relay's _meta.cwd off the real
        # MCP 2 RequestParams model. The SDK normalizes the open _meta object
        # to a dict before MCPServer exposes it as ctx.request_context.meta.
        mcp_types = pytest.importorskip("mcp.types")
        params = mcp_types.RequestParams.model_validate(
            {"_meta": {"progressToken": 7, "cwd": "C:/projects/wsReal"}}
        )
        ctx = SimpleNamespace(request_context=SimpleNamespace(meta=params.meta))
        assert server._extract_request_cwd(ctx) == "C:/projects/wsReal"


# ---------------------------------------------------------------------------
# build_situation consumes the stamped cwd
# ---------------------------------------------------------------------------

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
    """Import the relay by file path (it is launched as a script, never as a
    package — the same shape the native-free test exercises)."""
    relay_file = (
        Path(__file__).resolve().parents[2]
        / "src" / "daecore" / "scripts" / "mcp_relay.py"
    )
    spec = importlib.util.spec_from_file_location(
        "daecore_mcp_relay_cwd_under_test", relay_file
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
        # The host's existing _meta key is preserved; cwd is added.
        assert frame["params"]["_meta"] == {"progressToken": 9, "cwd": "C:/projects/wsA"}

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
        # The handshake replay carries cwd too (stamped before observe_downstream
        # stores the frame reference into initialize_request).
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
                 "params": {"protocolVersion": "x"}}
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsC", episode=None)
        assert frame["params"]["_meta"]["cwd"] == "C:/projects/wsC"

    def test_launch_cwd_captured_at_import(self):
        relay = _load_relay()
        # Captured once at module import as a resolved absolute string.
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
