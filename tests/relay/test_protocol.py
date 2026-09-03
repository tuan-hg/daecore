"""Modern relay envelope, negotiation, pipe, and delivery-credit behavior."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.relay._support import RELAY_FILE, SRC
from tests.relay._support import FakeTransport as _FakeTransport
from tests.relay._support import load_relay as _load_relay
from tests.relay._support import run_pump as _run_pump

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _pin_legacy_era(monkeypatch):
    """Era-neutral default for this module: forced-legacy never probes, so
    pre-era tests exercise the handshake path with byte-identical upstream
    traffic. Era-specific tests override via ``_run_pump(era=...)`` or their
    own env manipulation."""
    monkeypatch.setenv("DAECORE_RELAY_ERA", "legacy")


# --------------------------------------------------------------------------- #
# Modern era: envelope + probe units
# --------------------------------------------------------------------------- #


def test_modern_era_headers_and_no_session():
    relay = _load_relay()
    headers = relay._era_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "recall_decisions"}},
        session_id="stale-session",
        era=relay._ERA_MODERN,
    )
    assert headers["MCP-Protocol-Version"] == "2026-07-28"
    assert headers["Mcp-Method"] == "tools/call"
    assert headers["Mcp-Name"] == "recall_decisions"
    assert "Mcp-Session-Id" not in headers

    legacy = relay._era_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        session_id="s1",
        era=relay._ERA_LEGACY,
    )
    assert legacy["Mcp-Session-Id"] == "s1"
    assert "MCP-Protocol-Version" not in legacy
    assert "Mcp-Method" not in legacy


def test_era_headers_resources_read_names_by_uri():
    """resources/read is name-bearing by its ``uri`` param (the SDK's shared
    emit/validate table); omitting or misreading it fails every resource read
    with HEADER_MISMATCH daemon-side."""
    relay = _load_relay()
    headers = relay._era_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": "daecore://sources"},
        },
        session_id=None,
        era=relay._ERA_MODERN,
    )
    assert headers["Mcp-Name"] == "daecore://sources"
    # prompts/get still names by ``name``.
    prompts = relay._era_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": "daecore-brief"}},
        session_id=None,
        era=relay._ERA_MODERN,
    )
    assert prompts["Mcp-Name"] == "daecore-brief"
    # Non-name-bearing methods never get the header, even with a name param.
    listing = relay._era_headers(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {"name": "stray"}},
        session_id=None,
        era=relay._ERA_MODERN,
    )
    assert "Mcp-Name" not in listing


def test_era_headers_skip_values_that_cannot_ride_a_header():
    """CR/LF or non-latin-1 in a host-controlled value must never reach
    http.client (ValueError/UnicodeEncodeError are outside the transport's
    except-contract); the header is skipped so the daemon answers with a
    structured rejection instead of the relay crashing."""
    relay = _load_relay()
    headers = relay._era_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad\r\nX-Injected: 1"},
        },
        session_id=None,
        era=relay._ERA_MODERN,
    )
    assert "Mcp-Name" not in headers
    unicode_headers = relay._era_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nhớ_lại"}},
        session_id=None,
        era=relay._ERA_MODERN,
    )
    assert "Mcp-Name" not in unicode_headers


def test_stamp_modern_meta_uses_captured_initialize():
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "clientInfo": {"name": "claude-code", "version": "9"},
                "capabilities": {"roots": {}},
            },
        }
    )
    frame = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
    relay._stamp_modern_meta(frame, state)
    meta = frame["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {"roots": {}}


def test_stamp_modern_meta_synthesizes_identity_without_initialize():
    relay = _load_relay()
    frame = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
    relay._stamp_modern_meta(frame, relay._RelayState())
    meta = frame["params"]["_meta"]
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "daecore-relay"


def test_probe_era_modern_daemon(monkeypatch):
    monkeypatch.delenv("DAECORE_RELAY_ERA", raising=False)
    relay = _load_relay()
    state = relay._RelayState()
    session = {"id": None, "timeout": 5.0, "era": None, "discover": None}
    seen = []

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        seen.append((payload, session_id, era))
        assert era == relay._ERA_MODERN
        assert payload["method"] == "server/discover"
        return (
            [
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"serverInfo": {"name": "daecore"}, "capabilities": {"tools": {}}},
                }
            ],
            None,
        )

    relay._post_jsonrpc = _fake_post
    relay._probe_era("http://x/mcp", state, session)
    assert session["era"] == relay._ERA_MODERN
    assert session["discover"]["serverInfo"]["name"] == "daecore"
    assert seen and seen[0][1] is None


def test_probe_era_legacy_daemon_on_error_frame(monkeypatch):
    monkeypatch.delenv("DAECORE_RELAY_ERA", raising=False)
    relay = _load_relay()
    session = {"id": None, "timeout": 5.0, "era": None, "discover": None}

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        return (
            [
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Bad Request: Missing session ID"},
                }
            ],
            "sess-x",
        )

    relay._post_jsonrpc = _fake_post
    relay._probe_era("http://x/mcp", relay._RelayState(), session)
    assert session["era"] == relay._ERA_LEGACY
    assert session["discover"] is None


def test_probe_era_legacy_daemon_on_terminated(monkeypatch):
    monkeypatch.delenv("DAECORE_RELAY_ERA", raising=False)
    relay = _load_relay()
    session = {"id": None, "timeout": 5.0, "era": None, "discover": None}

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        raise relay._SessionTerminated()

    relay._post_jsonrpc = _fake_post
    relay._probe_era("http://x/mcp", relay._RelayState(), session)
    assert session["era"] == relay._ERA_LEGACY


def test_probe_era_env_override_legacy(monkeypatch):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_RELAY_ERA", "legacy")
    session = {"id": None, "timeout": 5.0, "era": None, "discover": None}

    def _fail(*a, **k):
        raise AssertionError("must not probe when forced legacy")

    relay._post_jsonrpc = _fail
    relay._probe_era("http://x/mcp", relay._RelayState(), session)
    assert session["era"] == relay._ERA_LEGACY


def test_probe_era_env_override_modern_sticks_on_failure(monkeypatch):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_RELAY_ERA", "modern")
    session = {"id": None, "timeout": 5.0, "era": None, "discover": None}

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        raise relay._DaemonUnreachable("down")

    relay._post_jsonrpc = _fake_post
    relay._probe_era("http://x/mcp", relay._RelayState(), session)
    assert session["era"] == relay._ERA_MODERN
    assert session["discover"] is None


# --------------------------------------------------------------------------- #
# Modern era: end-to-end pump (auto-negotiation)
# --------------------------------------------------------------------------- #


class _ModernFakeTransport(_FakeTransport):
    """Daemon that answers server/discover (modern era) and echoes calls.

    The discover result carries the server identity in the spec location --
    the ``_meta`` serverInfo stamp -- because the 2026 DiscoverResult has no
    top-level serverInfo field.
    """

    def __call__(self, url, payload, *, session_id, timeout, era="legacy"):
        self.calls.append((payload, session_id))
        self.eras.append(era)
        method = payload.get("method")
        if method == self.fail_next_404_for_method:
            self.fail_next_404_for_method = None
            raise self._terminated()
        if method == "server/discover":
            return (
                [
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {
                            "_meta": {
                                "io.modelcontextprotocol/serverInfo": {
                                    "name": "daecore",
                                    "version": "0.2.0",
                                }
                            },
                            "instructions": "policy-text",
                            "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                        },
                    }
                ],
                None,
            )
        if payload.get("id") is None:
            return ([], None)
        return ([{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}], None)


def test_modern_auto_initialize_answered_locally_and_calls_sessionless():
    relay = _load_relay()
    transport = _ModernFakeTransport()
    out = _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "claude-code", "version": "9"},
                    "capabilities": {},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            },
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    init = by_id[0]["result"]
    assert init["protocolVersion"] == "2025-06-18"
    # Sourced from the discover result's _meta serverInfo stamp -- the real
    # daemon identity, not the hardcoded fallback.
    assert init["serverInfo"] == {"name": "daecore", "version": "0.2.0"}
    assert init["instructions"] == "policy-text"
    assert init["capabilities"]["tools"] == {"listChanged": True}
    assert init["capabilities"]["resources"] == {"subscribe": False, "listChanged": False}
    # Upstream traffic: discover probe + the tools/call; NO initialize, NO
    # notifications/initialized, and no session ids anywhere.
    methods = [c[0]["method"] for c in transport.calls]
    assert methods == ["server/discover", "tools/call"]
    assert all(sid is None for _, sid in transport.calls)
    assert transport.eras == ["modern", "modern"]
    assert by_id[1]["result"] == {"echo": "tools/call"}
    # The tools/call carried the modern _meta envelope with the HOST identity
    # plus the relay transport stamps.
    call_meta = transport.calls[1][0]["params"]["_meta"]
    assert call_meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert call_meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert isinstance(call_meta["daecore/episode"], str)


def test_auto_negotiation_falls_back_to_legacy_daemon():
    relay = _load_relay()
    transport = _FakeTransport()  # rejects server/discover like a legacy daemon
    out = _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "codex", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    # Probe first, then the forwarded legacy handshake with session affinity.
    methods = [c[0]["method"] for c in transport.calls]
    assert methods[0] == "server/discover"
    assert "initialize" in methods
    assert by_id[0]["result"]["protocolVersion"] == "2025-06-18"
    assert by_id[1]["result"]["echo"] == "tools/list"
    # The tools/list rode the established legacy session.
    list_call = next(c for c in transport.calls if c[0]["method"] == "tools/list")
    assert list_call[1] == "sess-1"


def test_modern_404_resets_era_and_fails_back():
    relay = _load_relay()
    transport = _ModernFakeTransport()
    transport.fail_next_404_for_method = "tools/call"
    out = _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "codex", "version": "1"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            },
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert "error" in by_id[1]
    assert "retry" in by_id[1]["error"]["message"]


def test_forced_legacy_env_never_probes():
    relay = _load_relay()
    transport = _FakeTransport()
    _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "codex", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        ],
        transport,
        era="legacy",
    )
    methods = [c[0]["method"] for c in transport.calls]
    assert "server/discover" not in methods


_MODERN_INIT_FRAME = {
    "jsonrpc": "2.0",
    "id": 0,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "claude-code", "version": "9"},
    },
}


def test_modern_notifications_never_posted():
    """The 2026 protocol defines no client->server notifications over HTTP;
    POSTing one draws an unsolicited id:null error frame. ALL notifications
    are dropped, not only notifications/initialized."""
    relay = _load_relay()
    transport = _ModernFakeTransport()
    out = _run_pump(
        relay,
        [
            dict(_MODERN_INIT_FRAME),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}},
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            },
        ],
        transport,
        era=None,
    )
    methods = [c[0]["method"] for c in transport.calls]
    assert methods == ["server/discover", "tools/call"]
    # No unsolicited id:null error frame reached the host.
    assert not any(f.get("id") is None and "error" in f for f in out)


def test_modern_ping_answered_locally():
    """The 2026 surface does not define ping (the daemon answers
    METHOD_NOT_FOUND / HTTP 404); the relay owns the keepalive in the
    translated session."""
    relay = _load_relay()
    transport = _ModernFakeTransport()
    out = _run_pump(
        relay,
        [
            dict(_MODERN_INIT_FRAME),
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["result"] == {}
    methods = [c[0]["method"] for c in transport.calls]
    assert methods == ["server/discover"]


def test_modern_unsendable_tool_name_answers_invalid_params():
    """A tools/call name that cannot ride the Mcp-Name header can never
    succeed; the relay answers invalid-params instead of crashing in
    http.client and looping the host on retry-me."""
    relay = _load_relay()
    transport = _ModernFakeTransport()
    out = _run_pump(
        relay,
        [
            dict(_MODERN_INIT_FRAME),
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "bad\r\nname", "arguments": {}},
            },
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32602
    assert "Mcp-Name" in by_id[1]["error"]["message"]
    methods = [c[0]["method"] for c in transport.calls]
    assert methods == ["server/discover"]  # the call never left the relay


def test_forced_modern_unreachable_initialize_fails_back_honestly():
    """Forced-modern with no reachable daemon must NOT fabricate a handshake
    (which would strip instructions + capabilities for the whole session);
    the initialize fails back with retry-me so the operator surfaces it."""
    relay = _load_relay()
    calls = []

    def _transport(url, payload, *, session_id, timeout, era="legacy"):
        calls.append(payload.get("method"))
        raise relay._DaemonUnreachable("down", never_sent=True)

    out = _run_pump(relay, [dict(_MODERN_INIT_FRAME)], _transport, era="modern")
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[0]["error"]["code"] == -32000
    assert "result" not in by_id[0]
    assert calls == ["server/discover"]


def test_modern_reattach_preserves_daemon_generation(monkeypatch):
    """A modern re-attach returns session_id=None; _set_session_id must not
    treat that as detachment and wipe the generation _reattach just recorded
    (that would blind swap detection for the next frame)."""
    monkeypatch.delenv("DAECORE_RELAY_ERA", raising=False)
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    session = {
        "id": None,
        "timeout": 5.0,
        "era": "modern",
        "discover": None,
        "daemon_generation": "G1",
        "discover_seq": 0,
    }

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        return (
            [
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "capabilities": {"tools": {}},
                    },
                }
            ],
            None,
        )

    relay._post_jsonrpc = _fake_post
    relay._daemon_generation_from_pidfile = lambda url: "G2"
    session_id, init_response = relay._reattach("http://x/mcp", state, session)
    assert session_id is None
    assert session["daemon_generation"] == "G2"
    relay._set_session_id(session, "http://x/mcp", session_id)
    assert session["daemon_generation"] == "G2"
    assert init_response is not None  # discover cached -> synthesized answer


def test_reattach_synthesizes_nothing_without_discover(monkeypatch):
    """Forced-modern re-attach against an unreachable daemon: no discover
    cache means no synthesized handshake (a fabricated one would hide the
    failure from a died-mid-handshake host)."""
    monkeypatch.setenv("DAECORE_RELAY_ERA", "modern")
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    session = {"id": None, "timeout": 5.0, "era": "modern", "discover": None, "discover_seq": 0}

    def _fake_post(url, payload, *, session_id, timeout, era=relay._ERA_LEGACY):
        raise relay._DaemonUnreachable("down", never_sent=True)

    relay._post_jsonrpc = _fake_post
    relay._daemon_generation_from_pidfile = lambda url: "G1"
    session_id, init_response = relay._reattach("http://x/mcp", state, session)
    assert session_id is None
    assert init_response is None


class _EmptyListModernTransport(_ModernFakeTransport):
    """Returns zero frames for tools/list — the shape _post_jsonrpc produces
    for a bodyless HTTP error or malformed 2xx body."""

    def __call__(self, url, payload, *, session_id, timeout, era="legacy"):
        if payload.get("method") == "tools/list":
            self.calls.append((payload, session_id))
            self.eras.append(era)
            return ([], None)
        return super().__call__(url, payload, session_id=session_id, timeout=timeout, era=era)


class _EmptyListLegacyTransport(_FakeTransport):
    def __call__(self, url, payload, *, session_id, timeout, era="legacy"):
        if payload.get("method") == "tools/list":
            self.calls.append((payload, session_id))
            self.eras.append(era)
            return ([], session_id)
        return super().__call__(url, payload, session_id=session_id, timeout=timeout, era=era)


def test_modern_request_with_no_correlated_frames_gets_retry_me():
    """A bodyless HTTP error or malformed 2xx yields zero frames from the
    transport; the host's pending request must get retry-me, never silence."""
    relay = _load_relay()
    out = _run_pump(
        relay,
        [
            dict(_MODERN_INIT_FRAME),
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        ],
        _EmptyListModernTransport(),
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32000
    assert "retry" in by_id[1]["error"]["message"].lower()


def test_legacy_request_with_no_correlated_frames_gets_retry_me():
    relay = _load_relay()
    out = _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "codex", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        ],
        _EmptyListLegacyTransport(),
        era="legacy",
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32000


def _http_error(code: int, body: bytes, content_type: str = "application/json"):
    import email.message
    from urllib.error import HTTPError as _HTTPError

    headers = email.message.Message()
    headers["Content-Type"] = content_type
    return _HTTPError("http://x/mcp", code, "err", headers, io.BytesIO(body))


def test_post_jsonrpc_modern_404_with_body_delivers_error_frames():
    """Modern 404 = the SDK's METHOD_NOT_FOUND status; the JSON-RPC error body
    is the daemon's real answer and must reach the host -- NOT be misread as a
    dead session (which would churn a discover probe per keepalive ping)."""
    relay = _load_relay()
    error_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "error": {"code": -32601, "message": "Method not found"},
        }
    ).encode("utf-8")
    saved = relay.urlopen
    relay.urlopen = lambda request, timeout=None: (_ for _ in ()).throw(
        _http_error(404, error_body)
    )
    try:
        frames, _sid = relay._post_jsonrpc(
            "http://x/mcp",
            {"jsonrpc": "2.0", "id": 7, "method": "logging/setLevel", "params": {"level": "info"}},
            session_id=None,
            timeout=5.0,
            era=relay._ERA_MODERN,
            explicit=True,
        )
    finally:
        relay.urlopen = saved
    assert frames[0]["error"]["code"] == -32601


def test_post_jsonrpc_modern_404_without_body_raises_terminated():
    """A BODYLESS modern 404 is the endpoint-changed-shape signal (e.g. a swap
    to a legacy daemon) and still raises _SessionTerminated for the era reset."""
    relay = _load_relay()
    saved = relay.urlopen
    relay.urlopen = lambda request, timeout=None: (_ for _ in ()).throw(
        _http_error(404, b"", content_type="text/plain")
    )
    try:
        try:
            relay._post_jsonrpc(
                "http://x/mcp",
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                session_id=None,
                timeout=5.0,
                era=relay._ERA_MODERN,
                explicit=True,
            )
            raise AssertionError("expected _SessionTerminated")
        except relay._SessionTerminated:
            pass
    finally:
        relay.urlopen = saved


def test_post_jsonrpc_legacy_404_raises_terminated_even_with_body():
    """Legacy 404 remains the terminated-session signal regardless of body."""
    relay = _load_relay()
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32001, "message": "Session terminated"}}
    ).encode("utf-8")
    saved = relay.urlopen
    relay.urlopen = lambda request, timeout=None: (_ for _ in ()).throw(_http_error(404, body))
    try:
        try:
            relay._post_jsonrpc(
                "http://x/mcp",
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                session_id="sess-1",
                timeout=5.0,
                era=relay._ERA_LEGACY,
                explicit=True,
            )
            raise AssertionError("expected _SessionTerminated")
        except relay._SessionTerminated:
            pass
    finally:
        relay.urlopen = saved


# --------------------------------------------------------------------------- #
# Modern era: real-socket byte-level proof (headers asserted daemon-side)
# --------------------------------------------------------------------------- #

_MODERN_REALPIPE_DRIVER = r"""
import importlib.util, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

spec = importlib.util.spec_from_file_location("relay_rp_modern", r"%s")
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

failures = []

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        method = req.get("method")
        if req.get("id") is None:
            # The 2026 protocol defines no client->server notifications over
            # HTTP; the relay must drop them, never POST them.
            failures.append("notification reached the daemon: " + str(method))
        if self.headers.get("MCP-Protocol-Version") != "2026-07-28":
            failures.append("missing modern version header on " + str(method))
        if self.headers.get("Mcp-Method") != method:
            failures.append("Mcp-Method mismatch on " + str(method))
        if self.headers.get("Mcp-Session-Id"):
            failures.append("session header present on " + str(method))
        params = req.get("params") or {}
        if method == "tools/call" and self.headers.get("Mcp-Name") != params.get("name"):
            failures.append("Mcp-Name mismatch")
        if method == "resources/read" and self.headers.get("Mcp-Name") != params.get("uri"):
            failures.append("Mcp-Name/uri mismatch on resources/read")
        meta = params.get("_meta") or {}
        if meta.get("io.modelcontextprotocol/protocolVersion") != "2026-07-28":
            failures.append("missing _meta protocolVersion on " + str(method))
        if "daecore/episode" not in meta:
            failures.append("missing episode on " + str(method))
        if method == "server/discover":
            # Spec shape: identity rides the _meta serverInfo stamp; the 2026
            # DiscoverResult has no top-level serverInfo field.
            result = {"_meta": {"io.modelcontextprotocol/serverInfo":
                                {"name": "daecore-mock", "version": "9"}},
                      "instructions": "mock-instructions",
                      "capabilities": {"tools": {}, "resources": {}}}
        else:
            result = {"echo": method, "name": params.get("name"),
                      "uri": params.get("uri")}
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": result}
        body = ("event: message\ndata: " + json.dumps(resp) + "\n\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(body)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
relay.run_relay(url="http://127.0.0.1:%%d/mcp" %% port, host="127.0.0.1", port=port, timeout=5.0)
if failures:
    sys.stderr.write("MODERN-ASSERT-FAIL: " + "; ".join(failures) + "\n")
    sys.exit(3)
"""


def test_relay_modern_era_over_real_pipes():
    """Auto-negotiation against a modern daemon over real sockets: the child
    daemon asserts the 2026 envelope (version header, Mcp-Method/Mcp-Name, no
    session header, _meta identity + episode) and exits non-zero on any
    violation; the parent asserts the host-visible synthesized initialize."""
    driver = _MODERN_REALPIPE_DRIVER % str(RELAY_FILE)
    env = dict(os.environ)
    env.pop("DAECORE_RELAY_ERA", None)  # auto-negotiate
    frames = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "claude-code", "version": "9"},
                    "capabilities": {},
                },
            }
        )
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            }
        )
        + "\n"
        + json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}
        )
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {"uri": "daecore://sources"},
            }
        )
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        input=frames.encode("utf-8"),
        capture_output=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, (
        f"relay/daemon assertions failed: {proc.stderr.decode('utf-8', 'replace')}"
    )
    lines = [json.loads(line) for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    init = next(f for f in lines if f.get("id") == 0)
    assert init["result"]["protocolVersion"] == "2025-06-18"
    # Identity sourced from the discover result's _meta serverInfo stamp.
    assert init["result"]["serverInfo"] == {"name": "daecore-mock", "version": "9"}
    assert init["result"]["instructions"] == "mock-instructions"
    assert init["result"]["capabilities"]["resources"] == {"subscribe": False, "listChanged": False}
    echo = next(f for f in lines if f.get("id") == 1)
    assert echo["result"] == {"echo": "tools/call", "name": "health", "uri": None}
    read = next(f for f in lines if f.get("id") == 2)
    assert read["result"]["echo"] == "resources/read"
    assert read["result"]["uri"] == "daecore://sources"


# --------------------------------------------------------------------------- #
# Daemon boot log: relay-spawned daemons must leave the same post-mortem
# artifact as launcher-spawned ones.
# --------------------------------------------------------------------------- #


def test_relay_boot_log_writes_header_and_rotates(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()

    handle = relay._open_daemon_boot_log(["py", "-m", "daecore.cli", "serve"])
    assert handle is not None
    handle.close()
    log = tmp_path / "daemon-boot.log"
    text = log.read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
    assert "daecore.cli" in text

    log.write_bytes(b"x" * (relay._BOOT_LOG_ROTATE_BYTES + 1))
    handle = relay._open_daemon_boot_log(["cmd"])
    assert handle is not None
    handle.close()
    assert (tmp_path / "daemon-boot.log.1").stat().st_size == (relay._BOOT_LOG_ROTATE_BYTES + 1)
    assert log.stat().st_size < 1024


def test_relay_boot_log_unopenable_falls_back_to_none(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()
    (tmp_path / "daemon-boot.log").mkdir()

    assert relay._open_daemon_boot_log(["cmd"]) is None


def test_maybe_spawn_daemon_sends_stderr_to_boot_log(monkeypatch, tmp_path):
    import subprocess as subprocess_mod

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()
    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: False)
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_maintenance_artifact_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_daecore_serve_commands", lambda: [[sys.executable]])
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_wait_local_daemon_identity", lambda *_a, **_k: True)

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["stderr"] = kwargs["stderr"]
        captured["creationflags"] = kwargs.get("creationflags")
        assert not kwargs["stderr"].closed
        return None

    monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
    assert relay._maybe_spawn_daemon("127.0.0.1", 7424, timeout=1.0) is True

    stderr = captured["stderr"]
    assert stderr is not subprocess_mod.DEVNULL
    assert Path(stderr.name) == tmp_path / "daemon-boot.log"
    assert stderr.closed, "relay must release its boot-log handle after spawn"
    assert captured["cmd"][-4:] == ["--host", "127.0.0.1", "--port", "7424"]
    if os.name == "nt":
        assert captured["creationflags"] & subprocess_mod.CREATE_BREAKAWAY_FROM_JOB
    text = (tmp_path / "daemon-boot.log").read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")


def _receipt_response(relay, *, request_id=7):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "content": [{"type": "text", "text": "delivered body"}],
            "_meta": {relay.RECEIPT_META_KEY: "sealed-token"},
        },
    }


def _ack_answer(frame, outcome="committed"):
    """The daemon's correlated settlement result for one ack frame."""
    return [{
        "jsonrpc": "2.0",
        "id": frame["id"],
        "result": {"outcome": outcome, "receipt_id": "rcpt_1", "credited": []},
    }]


def _observer(sink):
    def observe(event, **fields):
        sink.append((event, fields))

    return observe


def test_delivery_receipt_is_acknowledged_after_the_same_turn_reaches_the_host(
    monkeypatch,
):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    state = relay._RelayState()
    request = {"jsonrpc": "2.0", "id": 7, "method": "tools/call"}
    state.observe_downstream(request)
    order = []
    written = []
    posted = []

    def write(_out, frame):
        order.append("host-write")
        written.append(frame)

    def post(_url, frame, **_kwargs):
        order.append("ack-post")
        posted.append(frame)
        assert frame["method"] == relay.RECEIPT_ACK_METHOD
        return _ack_answer(frame), None

    monkeypatch.setattr(relay, "_write_frame", write)
    monkeypatch.setattr(relay, "_post_jsonrpc", post)

    relay._deliver_responses(
        object(),
        state,
        request,
        [_receipt_response(relay)],
        url="http://127.0.0.1:7424/mcp",
        session={"id": "session-1"},
        era=relay._ERA_LEGACY,
    )

    assert order == ["host-write", "ack-post"]
    assert relay.RECEIPT_META_KEY not in written[0]["result"].get("_meta", {})
    assert not relay._RECEIPT_QUEUE
    # A legacy-session acknowledgement carries the transport stamps but no
    # modern envelope: the version key alone would route it onto the
    # sessionless path and break the session it rides.
    meta = posted[0]["params"]["_meta"]
    assert isinstance(meta[relay.EPISODE_META_KEY], str)
    assert "io.modelcontextprotocol/protocolVersion" not in meta


def test_a_modern_acknowledgement_carries_the_envelope_the_daemon_requires(
    monkeypatch,
):
    """The regression: a bare ack was refused INVALID_PARAMS before dispatch
    by the sessionless daemon, so no receipt ever settled."""
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    state = relay._RelayState()
    state.observe_downstream({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "clientInfo": {"name": "codex", "version": "1"},
            "capabilities": {"roots": {}},
        },
    })
    posted = []

    def post(_url, frame, *, session_id, era, **_kwargs):
        posted.append((frame, session_id, era))
        return _ack_answer(frame), None

    monkeypatch.setattr(relay, "_write_frame", lambda _out, _frame: None)
    monkeypatch.setattr(relay, "_post_jsonrpc", post)

    relay._deliver_responses(
        object(), state, {"jsonrpc": "2.0", "id": 7, "method": "tools/call"},
        [_receipt_response(relay)],
        url="http://127.0.0.1:7424/mcp", session={"id": None},
        era=relay._ERA_MODERN,
    )

    frame, session_id, era = posted[0]
    assert (session_id, era) == (None, relay._ERA_MODERN)
    meta = frame["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {"roots": {}}
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "codex"
    assert isinstance(meta[relay.EPISODE_META_KEY], str)
    assert frame["params"]["token"] == "sealed-token"
    assert not relay._RECEIPT_QUEUE


@pytest.mark.parametrize(
    ("answer", "expected", "retained"),
    [
        (lambda f: _ack_answer(f, "committed"), "committed", False),
        (lambda f: _ack_answer(f, "duplicate"), "duplicate", False),
        (lambda f: _ack_answer(f, "expired"), "expired", False),
        (lambda f: _ack_answer(f, "invalid"), "invalid", False),
        (lambda f: _ack_answer(f, "retryable_unavailable"), "retryable", True),
        (lambda f: _ack_answer(f, "something-new"), "protocol_failure", False),
        (
            lambda f: [{
                "jsonrpc": "2.0", "id": f["id"],
                "error": {"code": -32602, "message": "params._meta is missing"},
            }],
            "protocol_failure",
            False,
        ),
        (lambda f: [], "transport_failure", True),
        (lambda f: [{"jsonrpc": "2.0", "id": "other", "result": {"outcome": "committed"}}],
         "transport_failure", True),
        # The gate's typed credential refusal is returned, not raised, once a
        # fresh ticket could not be minted; the daemon still holds the receipt.
        (
            lambda f: [_load_relay().unauthenticated_jsonrpc_error(f["id"])],
            "transport_failure",
            True,
        ),
    ],
)
def test_the_daemon_answer_decides_whether_an_ack_is_terminal(
    monkeypatch, answer, expected, retained,
):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    seen = []
    relay._RECEIPT_OBSERVER = _observer(seen)
    monkeypatch.setattr(relay, "_post_jsonrpc", lambda _u, f, **_k: (answer(f), None))
    relay._queue_receipt("tok", "dig")

    relay._flush_receipts("http://x/mcp", {"id": None}, relay._RelayState(), era=relay._ERA_MODERN)

    assert seen == [("receipt_ack", {"outcome": expected, "attempt": 1})]
    assert bool(relay._RECEIPT_QUEUE) is retained
    if retained:
        entry = relay._RECEIPT_QUEUE[0]
        assert entry["attempts"] == 1
        assert entry["not_before"] > entry["queued_at"]
    relay._RECEIPT_OBSERVER = None


def test_a_transport_exception_retains_the_token_for_a_later_flush(monkeypatch):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    seen = []
    relay._RECEIPT_OBSERVER = _observer(seen)

    def unreachable(*_a, **_k):
        raise relay._DaemonUnreachable("refused", never_sent=True)

    monkeypatch.setattr(relay, "_post_jsonrpc", unreachable)
    relay._queue_receipt("tok", "dig")

    relay._flush_receipts(
        "http://x/mcp", {"id": "s"}, relay._RelayState(), era=relay._ERA_LEGACY,
    )

    assert seen == [("receipt_ack", {"outcome": "transport_failure", "attempt": 1})]
    assert len(relay._RECEIPT_QUEUE) == 1
    relay._RECEIPT_OBSERVER = None


def test_a_retryable_token_is_retried_across_flushes_within_a_bounded_budget(
    monkeypatch,
):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    seen = []
    relay._RECEIPT_OBSERVER = _observer(seen)
    posts = []

    def post(_u, frame, **_k):
        posts.append(frame)
        return _ack_answer(frame, "retryable_unavailable"), None

    monkeypatch.setattr(relay, "_post_jsonrpc", post)
    relay._queue_receipt("tok", "dig")
    state = relay._RelayState()

    # A flush that arrives before the back-off elapses does not re-post.
    relay._flush_receipts("http://x/mcp", {"id": None}, state, era=relay._ERA_MODERN)
    relay._flush_receipts("http://x/mcp", {"id": None}, state, era=relay._ERA_MODERN)
    assert len(posts) == 1
    # Later flushes, each after the back-off elapsed, until the budget ends.
    while relay._RECEIPT_QUEUE:
        relay._RECEIPT_QUEUE[0]["not_before"] = 0.0
        relay._flush_receipts("http://x/mcp", {"id": None}, state, era=relay._ERA_MODERN)

    assert len(posts) == relay._RECEIPT_MAX_ATTEMPTS
    assert not relay._RECEIPT_QUEUE
    outcomes = [fields["outcome"] for _e, fields in seen]
    assert outcomes == ["retryable"] * relay._RECEIPT_MAX_ATTEMPTS + ["abandoned"]
    assert seen[-1][1]["attempt"] == relay._RECEIPT_MAX_ATTEMPTS
    relay._RECEIPT_OBSERVER = None


def test_a_token_older_than_its_lifetime_is_dropped_without_a_post(monkeypatch):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    seen = []
    relay._RECEIPT_OBSERVER = _observer(seen)
    monkeypatch.setattr(
        relay, "_post_jsonrpc",
        lambda *_a, **_k: pytest.fail("an expired token must not be posted"),
    )
    relay._queue_receipt("tok", "dig")
    relay._RECEIPT_QUEUE[0]["queued_at"] -= relay._RECEIPT_LOCAL_TTL + 1

    relay._flush_receipts(
        "http://x/mcp", {"id": None}, relay._RelayState(), era=relay._ERA_MODERN,
    )

    assert not relay._RECEIPT_QUEUE
    assert seen == [("receipt_ack", {"outcome": "expired", "attempt": 0})]
    relay._RECEIPT_OBSERVER = None


def test_one_flush_never_exceeds_its_budget(monkeypatch):
    """Whatever the daemon does, the host's next frame waits at most the
    flush budget: tokens left over stay queued for a later flush."""
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr(relay.time, "monotonic", lambda: clock["now"])
    posts = []

    def slow_post(_u, frame, **_k):
        posts.append(frame)
        clock["now"] += relay._RECEIPT_FLUSH_BUDGET  # the daemon is slow
        return _ack_answer(frame, "committed"), None

    monkeypatch.setattr(relay, "_post_jsonrpc", slow_post)
    for index in range(3):
        relay._queue_receipt(f"tok-{index}", "dig")

    relay._flush_receipts(
        "http://x/mcp", {"id": None}, relay._RelayState(), era=relay._ERA_MODERN,
    )

    assert len(posts) == 1
    assert [entry["token"] for entry in relay._RECEIPT_QUEUE] == ["tok-1", "tok-2"]


def test_queue_overflow_drops_the_oldest_token_visibly(monkeypatch):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    seen = []
    relay._RECEIPT_OBSERVER = _observer(seen)
    for index in range(relay._RECEIPT_QUEUE_LIMIT + 1):
        relay._queue_receipt(f"tok-{index}", "dig")

    assert len(relay._RECEIPT_QUEUE) == relay._RECEIPT_QUEUE_LIMIT
    assert relay._RECEIPT_QUEUE[0]["token"] == "tok-1"
    assert seen == [("receipt_ack", {"outcome": "overflow", "attempt": 0})]
    relay._RECEIPT_OBSERVER = None
    relay._RECEIPT_QUEUE.clear()


class _ReceiptingModernTransport(_ModernFakeTransport):
    """A modern daemon whose recall answers carry a receipt and whose
    acknowledgement route settles it."""

    def __init__(self) -> None:
        super().__init__()
        self.acks = []

    def __call__(self, url, payload, *, session_id, timeout, era="legacy"):
        if payload.get("method") == "daecore/receipt/ack":
            self.calls.append((payload, session_id))
            self.eras.append(era)
            self.acks.append(payload)
            return _ack_answer(payload), None
        if payload.get("method") == "tools/call":
            self.calls.append((payload, session_id))
            self.eras.append(era)
            return (
                [{
                    "jsonrpc": "2.0", "id": payload["id"],
                    "result": {
                        "content": [{"type": "text", "text": "delivered body"}],
                        "_meta": {"daecore/receipt": "sealed-token"},
                    },
                }],
                None,
            )
        return super().__call__(url, payload, session_id=session_id, timeout=timeout, era=era)


def test_modern_pump_acknowledges_a_receipt_with_the_host_identity_and_no_host_visible_token():
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    transport = _ReceiptingModernTransport()
    out = _run_pump(
        relay,
        [
            {
                "jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "claude-code", "version": "9"},
                    "capabilities": {},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "recall", "arguments": {"query": "gate"}},
            },
        ],
        transport,
        era=None,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    # The host received the body and never the token.
    assert by_id[1]["result"]["content"][0]["text"] == "delivered body"
    assert "_meta" not in by_id[1]["result"]
    assert "sealed-token" not in json.dumps(out)
    # The daemon received exactly one acknowledgement, on the modern era,
    # carrying the host's identity envelope and the connection episode.
    assert len(transport.acks) == 1
    ack = transport.acks[0]
    assert ack["params"]["token"] == "sealed-token"
    meta = ack["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {}
    assert isinstance(meta["daecore/episode"], str)
    assert transport.eras[-1] == "modern"
    assert not relay._RECEIPT_QUEUE


def test_a_response_write_failure_never_queues_credit_for_an_undelivered_frame(
    monkeypatch,
):
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    response = _receipt_response(relay)
    monkeypatch.setattr(
        relay,
        "_write_frame",
        lambda _out, _frame: (_ for _ in ()).throw(BrokenPipeError("host left")),
    )

    with pytest.raises(BrokenPipeError, match="host left"):
        relay._deliver_responses(
            object(),
            relay._RelayState(),
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call"},
            [response],
            url="http://127.0.0.1:7424/mcp",
            session={"id": "session-1"},
            era=relay._ERA_LEGACY,
        )

    assert not relay._RECEIPT_QUEUE
