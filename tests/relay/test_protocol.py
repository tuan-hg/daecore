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


def _state(relay):
    return relay._RelayState(endpoint=relay.RelayEndpoint("http://x/mcp", "x", 80, 1.0, True), timeout=5.0)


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
    headers = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "recall_decisions"}},
    )
    assert headers["MCP-Protocol-Version"] == "2026-07-28"
    assert headers["Mcp-Method"] == "tools/call"
    assert headers["Mcp-Name"] == "recall_decisions"
    assert "Mcp-Session-Id" not in headers

    listing = relay.daemon_headers(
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
    headers = relay.daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": "daecore://capabilities"},
        },
    )
    assert headers["Mcp-Name"] == "daecore://capabilities"
    # prompts/get still names by ``name``.
    prompts = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": "daecore-brief"}},
    )
    assert prompts["Mcp-Name"] == "daecore-brief"
    # Non-name-bearing methods never get the header, even with a name param.
    listing = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {"name": "stray"}},
    )
    assert "Mcp-Name" not in listing


def test_daemon_headers_skip_values_that_cannot_ride_a_header():
    """CR/LF or non-latin-1 in a host-controlled value must never reach
    http.client (ValueError/UnicodeEncodeError are outside the transport's
    except-contract); the header is skipped so the daemon answers with a
    structured rejection instead of the relay crashing."""
    relay = _load_relay()
    headers = relay.daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad\r\nX-Injected: 1"},
        },
    )
    assert "Mcp-Name" not in headers
    unicode_headers = relay.daemon_headers(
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


@pytest.mark.parametrize('supplied,expected', [('devin', 'devin'), ('  ', 'rmcp'), (None, 'rmcp')])
def test_a_setup_supplied_client_name_replaces_only_the_hosts_name(monkeypatch, supplied, expected):
    relay = _load_relay()
    if supplied is None:
        monkeypatch.delenv('DAECORE_CLIENT_NAME', raising=False)
    else:
        monkeypatch.setenv('DAECORE_CLIENT_NAME', supplied)
    state = relay._RelayState()
    state.observe_downstream({'jsonrpc': '2.0', 'id': 0, 'method': 'initialize', 'params': {
        'protocolVersion': '2025-06-18', 'clientInfo': {'name': 'rmcp', 'version': '9'}, 'capabilities': {},
    }})
    frame = {'jsonrpc': '2.0', 'id': 5, 'method': 'tools/list', 'params': {}}
    relay._stamp_daemon_meta(frame, state)
    assert frame['params']['_meta']['io.modelcontextprotocol/clientInfo'] == {'name': expected, 'version': '9'}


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
    seen = []

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        seen.append(payload)
        assert payload["method"] == "server/discover"
        return [
            {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"capabilities": {"tools": {}}, "instructions": "policy"},
            }
        ]

    relay.post_jsonrpc = _fake_post
    connection = relay._discover(_state(relay), relay.DaemonConnection(), timeout=5.0)
    assert connection.attached is True
    assert connection.discover["instructions"] == "policy"
    # The probe rides the daemon envelope and the transport stamps.
    meta = seen[0]["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert isinstance(meta["daecore/episode"], str)


@pytest.mark.parametrize("answer", ["error-frame", "bodyless-404"])
def test_discover_leaves_no_capability_cache_for_a_process_that_is_not_a_daemon(answer):
    relay = _load_relay()

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        if answer == "bodyless-404":
            raise relay._EndpointChanged()
        return [
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Bad Request: Missing session ID"},
            }
        ]

    relay.post_jsonrpc = _fake_post
    connection = relay._discover(_state(relay), relay.DaemonConnection(discover={"stale": True}), timeout=5.0)
    assert connection.attached is True
    assert connection.discover is None
    assert connection.discover_error is None
    assert "server/discover" in connection.unserviceable


def test_discover_keeps_the_daemons_typed_refusal_of_the_probe():
    """A daemon that answers the probe with its own error frame IS a daemon:
    the error is kept for the host's initialize, and nothing calls it
    foreign."""
    relay = _load_relay()

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        return [{
            "jsonrpc": "2.0", "id": payload["id"],
            "error": {"code": -32000, "message": "credential unproven; reconnect",
                      "data": {"kind": relay.UNAUTHENTICATED_KIND}},
        }]

    relay.post_jsonrpc = _fake_post
    connection = relay._discover(_state(relay), relay.DaemonConnection(), timeout=5.0)
    assert connection.attached is True
    assert connection.discover is None
    assert connection.unserviceable is None
    assert connection.discover_error["message"] == "credential unproven; reconnect"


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

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        return list(frames)

    relay.post_jsonrpc = _fake_post
    with pytest.raises(relay._DaemonUnreachable) as unreachable:
        relay._discover(_state(relay), relay.DaemonConnection(discover={"stale": True}), timeout=5.0)
    assert unreachable.value.never_sent is True


def test_discover_lets_an_unreachable_daemon_propagate():
    """Recovery owns the unreachable case: it waits for or starts the daemon
    and re-attaches, so the probe must not swallow the signal."""
    relay = _load_relay()

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        raise relay._DaemonUnreachable("down", never_sent=True)

    relay.post_jsonrpc = _fake_post
    with pytest.raises(relay._DaemonUnreachable):
        relay._discover(_state(relay), relay.DaemonConnection(), timeout=5.0)


def _probe(relay, state, attempt):
    return state.refresh(lambda current, timeout: relay._discover(state, current, timeout=timeout), attempt)


def test_a_failed_probe_detaches_and_its_request_id_is_used_again():
    """A daemon that went away must not keep answering handshakes from its old
    cache, and only a published discovery spends a probe number."""
    relay = _load_relay()
    state = _state(relay)
    state.connection = relay.DaemonConnection("G1", True, discover={"stale": True})
    attempt = state.observe_downstream({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    ids = []
    answers = [None, {"capabilities": {"tools": {}}}, {"capabilities": {"tools": {}}}]

    def _fake_post(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        ids.append(payload["id"])
        answer = answers.pop(0)
        if answer is None:
            raise relay._DaemonUnreachable("down", never_sent=True)
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": answer}]

    relay.post_jsonrpc = _fake_post
    relay._daemon_generation_from_pidfile = lambda url: "G1"
    with pytest.raises(relay._DaemonUnreachable):
        _probe(relay, state, attempt)
    assert state.connection.attached is False

    assert _probe(relay, state, attempt) is True
    assert _probe(relay, state, attempt) is True
    assert state.connection.attached is True
    assert ids == ["daecore-relay-discover-0", "daecore-relay-discover-0", "daecore-relay-discover-1"]


def test_discovery_with_no_pidfile_keeps_the_accepted_generation():
    """The next request must still be refused for a daemon whose pidfile went
    away, so a discovery that found none cannot forget the last generation."""
    relay = _load_relay()
    state = _state(relay)
    state.notice_generation("G1")
    state.connection = state.connection._replace(attached=False)
    attempt = state.observe_downstream({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    relay._daemon_generation_from_pidfile = lambda url: None
    relay.post_jsonrpc = lambda url, payload, *, timeout: [
        {"jsonrpc": "2.0", "id": payload["id"], "result": {"capabilities": {"tools": {}}}},
    ]

    assert _probe(relay, state, attempt) is True
    assert state.connection.generation == "G1"
    assert state.connection.attached is True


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

    def __call__(self, url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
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
    monkeypatch.setattr(relay, "MAX_INFLIGHT_REQUESTS", 1)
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
    monkeypatch.setattr(relay, "MAX_INFLIGHT_REQUESTS", 1)
    stub_reachable_daemon(relay, monkeypatch)

    class _SquatsAfterFirstProbe(_FakeTransport):
        def __call__(self, url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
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


@pytest.mark.parametrize("updating", [False, True], ids=["down", "updating"])
def test_unavailable_daemon_at_the_handshake_is_answered_without_tools(monkeypatch, updating):
    """Hosts do not retry a failed handshake: the relay accepts it without
    tools, never waiting for a daemon start, and lists none until the
    conversation worker announces them. The host's initialized notification
    neither probes nor starts the daemon ahead of its tool list."""
    relay = _load_relay()
    calls = []

    def _transport(url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        calls.append(payload.get("method"))
        raise relay._DaemonUnreachable("down", never_sent=True)

    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_update_in_progress", lambda: updating)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("the handshake waited for a daemon start"),
    )
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        ],
        _transport,
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[0]["result"]["instructions"] == relay._UNAVAILABLE_INSTRUCTIONS
    assert by_id[0]["result"]["capabilities"] == {"tools": {"listChanged": True}}
    assert by_id[1]["result"] == {"tools": []}
    assert calls == ["server/discover"]


def test_explicit_endpoint_handshake_keeps_the_refusal_while_unavailable(monkeypatch):
    """No worker can announce a remote endpoint's tools later, so its handshake
    is refused rather than answered without tools."""
    relay = _load_relay()
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "disabled")
    out = io.StringIO()
    relay.run_relay(
        io.StringIO(json.dumps(dict(_INIT_FRAME)) + "\n"), out,
        url="http://x/mcp", host="127.0.0.1", port=7424, timeout=5.0, allow_spawn=False,
    )
    answer = json.loads(out.getvalue())
    assert answer["error"]["code"] == -32000
    assert "daecore enable" in answer["error"]["message"]


def test_disabled_relay_never_probes_or_proxies_a_reachable_daemon(monkeypatch):
    """A workspace sentinel leaves the shared daemon running; the relay stays
    quiet anyway: a handshake without tools, no tools, and calls refused."""
    relay = _load_relay()
    posted = []
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "disabled")
    out = _run_pump(
        relay,
        [
            dict(_INIT_FRAME),
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "recall", "arguments": {}}},
        ],
        lambda url, payload, **_kwargs: posted.append(payload) or [],
    )
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[0]["result"]["instructions"] == relay._UNAVAILABLE_INSTRUCTIONS
    assert by_id[1]["result"] == {"tools": []}
    assert "daecore enable" in by_id[2]["error"]["message"]
    assert posted == []


def test_discovery_records_the_generation_that_supplied_the_capabilities():
    relay = _load_relay()
    generations = []

    def post(url, payload, *, timeout, generation=None):
        generations.append(generation)
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"capabilities": {"tools": {}}}}]

    relay.post_jsonrpc = post
    relay._daemon_generation_from_pidfile = lambda url: "G2"
    connection = relay._discover(_state(relay), relay.DaemonConnection("G1", True), timeout=5.0)
    assert generations == ["G2"]
    assert connection.generation == "G2"
    assert connection.discover == {"capabilities": {"tools": {}}}


class _EmptyListTransport(_FakeTransport):
    """Returns zero frames for tools/list -- the shape post_jsonrpc produces
    for a bodyless HTTP error or malformed 2xx body."""

    def __call__(self, url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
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
    relay.urlopen = lambda request, timeout=None, certificate=None: (_ for _ in ()).throw(
        _http_error(404, error_body)
    )
    try:
        frames = relay.post_jsonrpc(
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
    relay.urlopen = lambda request, timeout=None, certificate=None: (_ for _ in ()).throw(
        _http_error(404, b"", content_type="text/plain")
    )
    try:
        with pytest.raises(relay._EndpointChanged):
            relay.post_jsonrpc(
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
from tests._helpers.daemon_tls import tls_context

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
certificate, context = tls_context()
srv.socket = context.wrap_socket(srv.socket, server_side=True)
# This envelope fixture has no auth gate. Bind its explicit destination to
# its own synthetic pin; authentication behavior has separate socket proofs.
relay.endpoint_certificate = lambda host, port: certificate
threading.Thread(target=srv.serve_forever, daemon=True).start()
relay.run_relay(url="https://127.0.0.1:%%d/mcp" %% port, host="127.0.0.1", port=port, timeout=5.0)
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
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}}
        )
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {"uri": "daecore://capabilities"},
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
    assert read["result"]["uri"] == "daecore://capabilities"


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
    monkeypatch.setattr(relay, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_daecore_serve_commands", lambda _selection: [[sys.executable]])
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_wait_local_daemon_identity", lambda *_a, **_k: True)

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["stderr"] = kwargs["stderr"]
        captured["creationflags"] = kwargs.get("creationflags")
        assert not kwargs["stderr"].closed
        return None

    monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
    assert relay.maybe_spawn_daemon("127.0.0.1", 7424, timeout=1.0) is True

    stderr = captured["stderr"]
    assert stderr is not subprocess_mod.DEVNULL
    assert Path(stderr.name) == tmp_path / "daemon-boot.log"
    assert stderr.closed, "relay must release its boot-log handle after spawn"
    assert captured["cmd"][-4:] == ["--host", "127.0.0.1", "--port", "7424"]
    if os.name == "nt":
        assert captured["creationflags"] & subprocess_mod.CREATE_BREAKAWAY_FROM_JOB
    text = (tmp_path / "daemon-boot.log").read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
