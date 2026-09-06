"""Relay envelope, attachment, pipe, and delivery-credit behavior."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.relay._support import RELAY_FILE, SRC, stub_reachable_daemon
from tests.relay._support import FakeTransport as _FakeTransport
from tests.relay._support import load_relay as _load_relay
from tests.relay._support import run_pump as _run_pump

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _session(**overrides) -> dict:
    session = {
        "timeout": 5.0,
        "attached": False,
        "discover": None,
        "daemon_generation": None,
    }
    session.update(overrides)
    return session


_INIT_FRAME = {
    "jsonrpc": "2.0",
    "id": 0,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "claude-code", "version": "9"},
    },
}

_DAEMON_DISCOVER = {
    # Spec shape: the identity rides the ``_meta`` serverInfo stamp because
    # the 2026 DiscoverResult has no top-level serverInfo field.
    "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "daecore", "version": "0.2.0"}},
    "instructions": "policy-text",
    "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
}


# --------------------------------------------------------------------------- #
# Envelope units
# --------------------------------------------------------------------------- #


def test_daemon_headers_carry_version_method_and_name():
    relay = _load_relay()
    headers = relay._daemon_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "recall_decisions"}},
    )
    assert headers["MCP-Protocol-Version"] == "2026-07-28"
    assert headers["Mcp-Method"] == "tools/call"
    assert headers["Mcp-Name"] == "recall_decisions"
    assert "Mcp-Session-Id" not in headers

    listing = relay._daemon_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
    )
    assert listing["MCP-Protocol-Version"] == "2026-07-28"
    assert listing["Mcp-Method"] == "tools/list"
    assert "Mcp-Name" not in listing


def test_daemon_headers_resources_read_names_by_uri():
    """resources/read is name-bearing by its ``uri`` param (the SDK's shared
    emit/validate table); omitting or misreading it fails every resource read
    with HEADER_MISMATCH daemon-side."""
    relay = _load_relay()
    headers = relay._daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": "daecore://sources"},
        },
    )
    assert headers["Mcp-Name"] == "daecore://sources"
    # prompts/get still names by ``name``.
    prompts = relay._daemon_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": "daecore-brief"}},
    )
    assert prompts["Mcp-Name"] == "daecore-brief"
    # Non-name-bearing methods never get the header, even with a name param.
    listing = relay._daemon_headers(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {"name": "stray"}},
    )
    assert "Mcp-Name" not in listing


def test_daemon_headers_skip_values_that_cannot_ride_a_header():
    """CR/LF or non-latin-1 in a host-controlled value must never reach
    http.client (ValueError/UnicodeEncodeError are outside the transport's
    except-contract); the header is skipped so the daemon answers with a
    structured rejection instead of the relay crashing."""
    relay = _load_relay()
    headers = relay._daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad\r\nX-Injected: 1"},
        },
    )
    assert "Mcp-Name" not in headers
    unicode_headers = relay._daemon_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nhớ_lại"}},
    )
    assert "Mcp-Name" not in unicode_headers


def test_stamp_daemon_meta_uses_captured_initialize():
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
    relay._stamp_daemon_meta(frame, state)
    meta = frame["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {"roots": {}}


def test_stamp_daemon_meta_synthesizes_identity_without_initialize():
    relay = _load_relay()
    frame = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
    relay._stamp_daemon_meta(frame, relay._RelayState())
    meta = frame["params"]["_meta"]
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "daecore-relay"


# --------------------------------------------------------------------------- #
# Discover: the attachment probe and capability cache
# --------------------------------------------------------------------------- #


def test_discover_caches_the_daemon_result():
    relay = _load_relay()
    state = relay._RelayState()
    session = _session()
    seen = []

    def _fake_post(url, payload, *, timeout, explicit=None):
        seen.append(payload)
        assert payload["method"] == "server/discover"
        return [
            {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"capabilities": {"tools": {}}, "instructions": "policy"},
            }
        ]

    relay._post_jsonrpc = _fake_post
    relay._discover("http://x/mcp", state, session)
    assert session["attached"] is True
    assert session["discover"]["instructions"] == "policy"
    # The probe rides the daemon envelope and the transport stamps.
    meta = seen[0]["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert isinstance(meta["daecore/episode"], str)


@pytest.mark.parametrize("answer", ["error-frame", "bodyless-404"])
def test_discover_leaves_no_capability_cache_for_a_process_that_is_not_a_daemon(answer):
    relay = _load_relay()
    session = _session(discover={"stale": True})

    def _fake_post(url, payload, *, timeout, explicit=None):
        if answer == "bodyless-404":
            raise relay._EndpointChanged()
        return [
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Bad Request: Missing session ID"},
            }
        ]

    relay._post_jsonrpc = _fake_post
    relay._discover("http://x/mcp", relay._RelayState(), session)
    assert session["attached"] is True
    assert session["discover"] is None
    assert session["discover_error"] is None
    assert "server/discover" in session["unserviceable"]


def test_discover_keeps_the_daemons_typed_refusal_of_the_probe():
    """A daemon that answers the probe with its own error frame IS a daemon:
    the error is kept for the host's initialize, and nothing calls it
    foreign."""
    relay = _load_relay()
    session = _session()

    def _fake_post(url, payload, *, timeout, explicit=None):
        return [{
            "jsonrpc": "2.0", "id": payload["id"],
            "error": {"code": -32000, "message": "credential unproven; reconnect",
                      "data": {"kind": relay.UNAUTHENTICATED_KIND}},
        }]

    relay._post_jsonrpc = _fake_post
    relay._discover("http://x/mcp", relay._RelayState(), session)
    assert session["attached"] is True
    assert session["discover"] is None
    assert session["unserviceable"] is None
    assert session["discover_error"]["message"] == "credential unproven; reconnect"


@pytest.mark.parametrize("frames", [
    [],
    # An unrelated 503 body reaches the relay as a non-JSON-RPC frame.
    [{"error": "server overloaded", "state": "running"}],
])
def test_discover_with_no_correlated_answer_is_the_recovery_paths_case(frames):
    """Nothing answered the probe as a daemon and nothing proved the process
    is not one: recovery waits for or starts the daemon, and the host's
    frame provably never left."""
    relay = _load_relay()
    session = _session(discover={"stale": True})

    def _fake_post(url, payload, *, timeout, explicit=None):
        return list(frames)

    relay._post_jsonrpc = _fake_post
    with pytest.raises(relay._DaemonUnreachable) as unreachable:
        relay._discover("http://x/mcp", relay._RelayState(), session)
    assert unreachable.value.never_sent is True
    assert session["attached"] is False
    assert session["discover"] is None
    assert session["unserviceable"] is None


def test_discover_lets_an_unreachable_daemon_propagate():
    """Recovery owns the unreachable case: it waits for or starts the daemon
    and re-attaches, so the probe must not swallow the signal."""
    relay = _load_relay()
    session = _session()

    def _fake_post(url, payload, *, timeout, explicit=None):
        raise relay._DaemonUnreachable("down", never_sent=True)

    relay._post_jsonrpc = _fake_post
    with pytest.raises(relay._DaemonUnreachable):
        relay._discover("http://x/mcp", relay._RelayState(), session)
    assert session["attached"] is False
    assert session["discover"] is None


# --------------------------------------------------------------------------- #
# End-to-end pump: the host handshake is translated, calls are sessionless
# --------------------------------------------------------------------------- #


def test_initialize_answered_locally_and_calls_sessionless():
    relay = _load_relay()
    transport = _FakeTransport(discover=_DAEMON_DISCOVER)
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            },
        ],
        transport,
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
    # Upstream traffic: the discover probe + the tools/call; NO initialize and
    # NO notifications/initialized.
    assert transport.methods() == ["server/discover", "tools/call"]
    assert by_id[1]["result"] == {"echo": "tools/call"}
    # The tools/call carried the _meta envelope with the HOST identity plus
    # the relay transport stamps.
    call_meta = transport.calls[1]["params"]["_meta"]
    assert call_meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert call_meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert isinstance(call_meta["daecore/episode"], str)


def test_a_process_that_answers_no_discover_fails_the_handshake_honestly():
    """No fabricated handshake: the host learns that the process at the daemon
    address is not a daemon this relay can serve, and which command fixes it."""
    relay = _load_relay()
    transport = _FakeTransport(discover=None)
    out = _run_pump(
        relay,
        [dict(_INIT_FRAME), {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    # Not retry-me: the condition clears only by an operator action.
    assert by_id[0]["error"]["code"] == relay._UNSERVICEABLE_ERROR_CODE
    assert "server/discover" in by_id[0]["error"]["message"]
    assert "daecore restart" in by_id[0]["error"]["message"]
    assert "result" not in by_id[0]
    # Nothing else is posted to that process; each frame probes once more,
    # because the fix is a restart the relay must notice.
    assert by_id[1]["error"]["code"] == relay._UNSERVICEABLE_ERROR_CODE
    assert transport.methods() == ["server/discover", "server/discover"]


class _RefusingThenServingTransport(_FakeTransport):
    """A daemon whose first probe draws its typed refusal (a maintenance
    hold), and which serves normally afterwards."""

    def __init__(self):
        super().__init__(discover=_DAEMON_DISCOVER)
        self.refusals_left = 1

    def __call__(self, url, payload, *, timeout, explicit=None):
        if payload.get("method") == "server/discover" and self.refusals_left:
            self.refusals_left -= 1
            self.calls.append(payload)
            return [{
                "jsonrpc": "2.0", "id": payload["id"],
                "error": {"code": -32000, "message": "daemon in maintenance"},
            }]
        return super().__call__(url, payload, timeout=timeout)


def test_initialize_relays_the_daemons_typed_refusal_and_a_reconnect_probes_again():
    """The daemon's own answer to the probe is the handshake's answer -- not a
    'foreign process' verdict and not retry-me -- and the host's next
    handshake probes afresh so a refusal that cleared is not reported stale."""
    relay = _load_relay()
    transport = _RefusingThenServingTransport()
    reconnect = dict(_INIT_FRAME, id=5)
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            reconnect,
        ],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[0]["error"] == {"code": -32000, "message": "daemon in maintenance"}
    # The attachment stands (the daemon spoke), so the read is posted plainly.
    assert by_id[1]["result"] == {"echo": "tools/list"}
    assert by_id[5]["result"]["instructions"] == "policy-text"
    assert transport.methods() == ["server/discover", "tools/list", "server/discover"]


def test_bodyless_404_takes_the_recovery_path(monkeypatch):
    """A bodyless 404 means the process behind the address changed shape: the
    tools/call is failed back honestly (a 404 does not prove it never ran),
    recovery re-attaches, and the next frame is posted to the fresh
    attachment. A 404 WITH a JSON-RPC body is a normal METHOD_NOT_FOUND
    answer (below)."""
    relay = _load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    transport = _FakeTransport()
    transport.fail_next_404_for_method = "tools/call"
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "health", "arguments": {}},
            },
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32000
    assert "retry" in by_id[1]["error"]["message"]
    assert any(f.get("method") == "notifications/tools/list_changed" for f in out)
    assert by_id[2]["result"] == {"echo": "tools/list"}
    assert transport.methods() == [
        "server/discover", "tools/call", "server/discover", "tools/list",
    ]


def test_bodyless_404_on_a_squatting_process_is_reported_not_retried_forever(monkeypatch):
    """After a 404 the recovery path re-probes; a process that also answers
    the probe with a bodyless 404 is unserviceable, and the host is told so
    instead of receiving retry-me forever while nothing is posted."""
    relay = _load_relay()
    stub_reachable_daemon(relay, monkeypatch)

    class _SquatsAfterFirstProbe(_FakeTransport):
        def __call__(self, url, payload, *, timeout, explicit=None):
            if self.calls:
                self.calls.append(payload)
                raise self._endpoint_changed()
            return super().__call__(url, payload, timeout=timeout)

    transport = _SquatsAfterFirstProbe()
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert "result" in by_id[0]
    assert by_id[1]["error"]["code"] == relay._UNSERVICEABLE_ERROR_CODE
    assert by_id[2]["error"]["code"] == relay._UNSERVICEABLE_ERROR_CODE
    # id 1: posted, 404, recovery probe (404 -> unserviceable). id 2: one
    # probe, unserviceable again, nothing else posted.
    assert transport.methods() == [
        "server/discover", "tools/list", "server/discover", "server/discover",
    ]


def test_notifications_never_posted():
    """The 2026 protocol defines no client->server notifications over HTTP;
    POSTing one draws an unsolicited id:null error frame. ALL notifications
    are dropped, not only notifications/initialized."""
    relay = _load_relay()
    transport = _FakeTransport()
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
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
    )
    assert transport.methods() == ["server/discover", "tools/call"]
    # No unsolicited id:null error frame reached the host.
    assert not any(f.get("id") is None and "error" in f for f in out)


def test_ping_answered_locally():
    """The 2026 surface does not define ping (the daemon answers
    METHOD_NOT_FOUND / HTTP 404); the relay owns the keepalive in the
    translated session."""
    relay = _load_relay()
    transport = _FakeTransport()
    out = _run_pump(
        relay,
        [dict(_INIT_FRAME), {"jsonrpc": "2.0", "id": 1, "method": "ping"}],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["result"] == {}
    assert transport.methods() == ["server/discover"]


def test_unsendable_tool_name_answers_invalid_params():
    """A tools/call name that cannot ride the Mcp-Name header can never
    succeed; the relay answers invalid-params instead of crashing in
    http.client and looping the host on retry-me."""
    relay = _load_relay()
    transport = _FakeTransport()
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "bad\r\nname", "arguments": {}},
            },
        ],
        transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32602
    assert "Mcp-Name" in by_id[1]["error"]["message"]
    assert transport.methods() == ["server/discover"]  # the call never left the relay


def test_unreachable_daemon_on_initialize_fails_back_honestly(monkeypatch):
    """With no reachable daemon and no way to start one, the initialize fails
    back with retry-me instead of a fabricated handshake (which would strip
    instructions + capabilities for the whole session)."""
    relay = _load_relay()
    calls = []

    def _transport(url, payload, *, timeout, explicit=None):
        calls.append(payload.get("method"))
        raise relay._DaemonUnreachable("down", never_sent=True)

    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(relay, "_maybe_spawn_daemon", lambda *_a, **_k: False)
    out = _run_pump(relay, [dict(_INIT_FRAME)], _transport)
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[0]["error"]["code"] == -32000
    assert "result" not in by_id[0]
    assert calls == ["server/discover"]


def test_reattach_records_the_generation_and_synthesizes_the_handshake():
    """A re-attach records the generation of the daemon that answered, so swap
    detection compares against THIS attachment, and answers a captured
    handshake from the fresh discover."""
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream(dict(_INIT_FRAME))
    session = _session(attached=True, daemon_generation="G1")

    def _fake_post(url, payload, *, timeout, explicit=None):
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"capabilities": {"tools": {}}}}]

    relay._post_jsonrpc = _fake_post
    relay._daemon_generation_from_pidfile = lambda url: "G2"
    init_response = relay._reattach("http://x/mcp", state, session)
    assert session["daemon_generation"] == "G2"
    assert init_response["id"] == 0
    assert init_response["result"]["capabilities"]["tools"] == {"listChanged": True}


def test_reattach_synthesizes_nothing_without_discover():
    """No discover cache means no synthesized handshake (a fabricated one
    would hide the failure from a died-mid-handshake host)."""
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream(dict(_INIT_FRAME))
    session = _session()

    def _fake_post(url, payload, *, timeout, explicit=None):
        return [{"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "bad"}}]

    relay._post_jsonrpc = _fake_post
    relay._daemon_generation_from_pidfile = lambda url: "G1"
    assert relay._reattach("http://x/mcp", state, session) is None
    assert session["discover"] is None
    assert session["daemon_generation"] == "G1"


class _EmptyListTransport(_FakeTransport):
    """Returns zero frames for tools/list -- the shape _post_jsonrpc produces
    for a bodyless HTTP error or malformed 2xx body."""

    def __call__(self, url, payload, *, timeout, explicit=None):
        if payload.get("method") == "tools/list":
            self.calls.append(payload)
            return []
        return super().__call__(url, payload, timeout=timeout)


def test_request_with_no_correlated_frames_gets_retry_me():
    """A bodyless HTTP error or malformed 2xx yields zero frames from the
    transport; the host's pending request must get retry-me, never silence."""
    relay = _load_relay()
    out = _run_pump(
        relay,
        [dict(_INIT_FRAME), {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}],
        _EmptyListTransport(),
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["error"]["code"] == -32000
    assert "retry" in by_id[1]["error"]["message"].lower()


def _http_error(code: int, body: bytes, content_type: str = "application/json"):
    import email.message
    from urllib.error import HTTPError as _HTTPError

    headers = email.message.Message()
    headers["Content-Type"] = content_type
    return _HTTPError("http://x/mcp", code, "err", headers, io.BytesIO(body))


def test_post_jsonrpc_404_with_body_delivers_error_frames():
    """404 = the SDK's METHOD_NOT_FOUND status; the JSON-RPC error body is the
    daemon's real answer and must reach the host -- NOT be misread as a
    changed endpoint (which would churn a discover probe per keepalive ping)."""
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
        frames = relay._post_jsonrpc(
            "http://x/mcp",
            {"jsonrpc": "2.0", "id": 7, "method": "logging/setLevel", "params": {"level": "info"}},
            timeout=5.0,
            explicit=True,
        )
    finally:
        relay.urlopen = saved
    assert frames[0]["error"]["code"] == -32601


def test_post_jsonrpc_bodyless_404_raises_endpoint_changed():
    """A BODYLESS 404 is the endpoint-changed-shape signal (the process at
    the address no longer serves the sessionless surface)."""
    relay = _load_relay()
    saved = relay.urlopen
    relay.urlopen = lambda request, timeout=None: (_ for _ in ()).throw(
        _http_error(404, b"", content_type="text/plain")
    )
    try:
        with pytest.raises(relay._EndpointChanged):
            relay._post_jsonrpc(
                "http://x/mcp",
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                timeout=5.0,
                explicit=True,
            )
    finally:
        relay.urlopen = saved


# --------------------------------------------------------------------------- #
# Envelope: real-socket byte-level proof (headers asserted daemon-side)
# --------------------------------------------------------------------------- #

_ENVELOPE_REALPIPE_DRIVER = r"""
import importlib.util, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

spec = importlib.util.spec_from_file_location("relay_rp_envelope", r"%s")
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
            failures.append("missing protocol version header on " + str(method))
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


def test_relay_envelope_over_real_pipes():
    """The relay against a daemon over real sockets: the child daemon asserts
    the 2026 envelope (version header, Mcp-Method/Mcp-Name, no session header,
    _meta identity + episode) and exits non-zero on any violation; the parent
    asserts the host-visible synthesized initialize."""
    driver = _ENVELOPE_REALPIPE_DRIVER % str(RELAY_FILE)
    env = dict(os.environ)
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
        return _ack_answer(frame)

    monkeypatch.setattr(relay, "_write_frame", write)
    monkeypatch.setattr(relay, "_post_jsonrpc", post)

    relay._deliver_responses(
        object(),
        state,
        request,
        [_receipt_response(relay)],
        url="http://127.0.0.1:7424/mcp",
    )

    assert order == ["host-write", "ack-post"]
    assert relay.RECEIPT_META_KEY not in written[0]["result"].get("_meta", {})
    assert not relay._RECEIPT_QUEUE
    meta = posted[0]["params"]["_meta"]
    assert isinstance(meta[relay.EPISODE_META_KEY], str)


def test_an_acknowledgement_carries_the_envelope_the_daemon_requires(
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

    def post(_url, frame, **_kwargs):
        posted.append(frame)
        return _ack_answer(frame)

    monkeypatch.setattr(relay, "_write_frame", lambda _out, _frame: None)
    monkeypatch.setattr(relay, "_post_jsonrpc", post)

    relay._deliver_responses(
        object(), state, {"jsonrpc": "2.0", "id": 7, "method": "tools/call"},
        [_receipt_response(relay)],
        url="http://127.0.0.1:7424/mcp",
    )

    frame = posted[0]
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
    monkeypatch.setattr(relay, "_post_jsonrpc", lambda _u, f, **_k: answer(f))
    relay._queue_receipt("tok", "dig")

    relay._flush_receipts("http://x/mcp", relay._RelayState())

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

    relay._flush_receipts("http://x/mcp", relay._RelayState())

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
        return _ack_answer(frame, "retryable_unavailable")

    monkeypatch.setattr(relay, "_post_jsonrpc", post)
    relay._queue_receipt("tok", "dig")
    state = relay._RelayState()

    # A flush that arrives before the back-off elapses does not re-post.
    relay._flush_receipts("http://x/mcp", state)
    relay._flush_receipts("http://x/mcp", state)
    assert len(posts) == 1
    # Later flushes, each after the back-off elapsed, until the budget ends.
    while relay._RECEIPT_QUEUE:
        relay._RECEIPT_QUEUE[0]["not_before"] = 0.0
        relay._flush_receipts("http://x/mcp", state)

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

    relay._flush_receipts("http://x/mcp", relay._RelayState())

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
        return _ack_answer(frame, "committed")

    monkeypatch.setattr(relay, "_post_jsonrpc", slow_post)
    for index in range(3):
        relay._queue_receipt(f"tok-{index}", "dig")

    relay._flush_receipts("http://x/mcp", relay._RelayState())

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


class _ReceiptingTransport(_FakeTransport):
    """A daemon whose recall answers carry a receipt and whose acknowledgement
    route settles it."""

    def __init__(self) -> None:
        super().__init__()
        self.acks = []

    def __call__(self, url, payload, *, timeout, explicit=None):
        if payload.get("method") == "daecore/receipt/ack":
            self.calls.append(payload)
            self.acks.append(payload)
            return _ack_answer(payload)
        if payload.get("method") == "tools/call":
            self.calls.append(payload)
            return [{
                "jsonrpc": "2.0", "id": payload["id"],
                "result": {
                    "content": [{"type": "text", "text": "delivered body"}],
                    "_meta": {"daecore/receipt": "sealed-token"},
                },
            }]
        return super().__call__(url, payload, timeout=timeout)


def test_the_pump_acknowledges_a_receipt_with_the_host_identity_and_no_host_visible_token():
    relay = _load_relay()
    relay._RECEIPT_QUEUE.clear()
    transport = _ReceiptingTransport()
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
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    # The host received the body and never the token.
    assert by_id[1]["result"]["content"][0]["text"] == "delivered body"
    assert "_meta" not in by_id[1]["result"]
    assert "sealed-token" not in json.dumps(out)
    # The daemon received exactly one acknowledgement, carrying the host's
    # identity envelope and the connection episode.
    assert len(transport.acks) == 1
    ack = transport.acks[0]
    assert ack["params"]["token"] == "sealed-token"
    meta = ack["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "claude-code"
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {}
    assert isinstance(meta["daecore/episode"], str)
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
        )

    assert not relay._RECEIPT_QUEUE
