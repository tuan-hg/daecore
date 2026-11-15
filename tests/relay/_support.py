"""Private harness shared by the native-free MCP relay tests.

The relay is deliberately loaded by file path so these tests exercise the
same stdlib-only artifact that hosts execute.  The loopback server helper owns
the repeated start, shutdown, close, and join sequence used by protocol tests;
individual test modules still own their request handlers and assertions.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RELAY_FILE = SRC / "daecore" / "relay.py"
LOOPBACK = "127.0.0.1"


def load_relay(module_name: str = "daecore_mcp_relay_under_test"):
    """Load a fresh relay module without importing the Daecore package."""
    spec = importlib.util.spec_from_file_location(module_name, RELAY_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def installed_home() -> Path:
    """Create the folder the relay resolves as the home, and return it.

    A relay starts the service only where a Daecore folder exists; setup made it on a real installation.
    """
    from daecore.relay_support import home_location

    home = home_location.daecore_home()
    home.mkdir(parents=True, exist_ok=True)
    return home


DISCOVER_RESULT = {
    "capabilities": {"tools": {}},
    "instructions": "fake daemon",
}


class FakeTransport:
    """Scriptable daemon adapter used by relay-pump tests.

    Answers ``server/discover`` with ``discover`` (a result, or None for an
    endpoint that is not a daemon), echoes every other request's method, and
    answers a notification with no frames. ``calls`` holds every posted
    payload in order.
    """

    _endpoint_changed = None

    def __init__(self, discover: dict | None = DISCOVER_RESULT) -> None:
        self.calls: list[dict] = []
        self.discover = discover
        self.fail_next_404_for_method = None

    def __call__(self, url, payload, *, timeout, explicit=None, generation=None, execution_deadline=None, cancellation=None):
        self.calls.append(payload)
        method = payload.get("method")
        if method == self.fail_next_404_for_method:
            self.fail_next_404_for_method = None
            raise self._endpoint_changed()
        if method == "server/discover":
            if self.discover is None:
                return [
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "error": {"code": -32601, "message": "Method not found"},
                    }
                ]
            return [
                {"jsonrpc": "2.0", "id": payload["id"], "result": copy.deepcopy(self.discover)}
            ]
        if payload.get("id") is None:
            return []
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}]

    def methods(self) -> list[str]:
        return [payload.get("method") for payload in self.calls]


def stub_reachable_daemon(relay, monkeypatch) -> None:
    """Make ``relay``'s recovery path see an alive, identified local daemon
    without touching the network or spawning anything, so a pump test can
    exercise re-attachment through ``_recover_unreachable_daemon``."""
    def _never_spawn(*_args, **_kwargs):
        raise AssertionError("an alive daemon must not be respawned")

    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(relay, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(relay, "maybe_spawn_daemon", _never_spawn)


def run_pump(relay, frames, transport, *, url="http://x/mcp"):
    """Drive the relay over scripted host frames and return its responses."""
    transport._endpoint_changed = relay._EndpointChanged
    incoming = io.StringIO("".join(json.dumps(frame) + "\n" for frame in frames))
    outgoing = io.StringIO()
    original_post = relay.post_jsonrpc
    relay.post_jsonrpc = transport
    try:
        relay.run_relay(incoming, outgoing, url=url, timeout=5.0)
    finally:
        relay.post_jsonrpc = original_post
    return [json.loads(line) for line in outgoing.getvalue().splitlines() if line.strip()]


@contextlib.contextmanager
def run_http_server(handler_cls):
    """Run one pinned TLS handler on an ephemeral loopback port."""
    from tests._helpers.daemon_tls import tls_context

    server = _LoopbackServer((LOOPBACK, 0), handler_cls)
    certificate, context = tls_context()
    handler_cls.tls_certificate = certificate
    TLS_CERTIFICATES[server.server_port] = certificate
    # Each connection completes its handshake on its own thread, as on the
    # daemon. Completing it on accept lets one slow client queue all the others.
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[0], server.server_address[1]
    finally:
        TLS_CERTIFICATES.pop(server.server_port, None)
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


class _LoopbackServer(ThreadingHTTPServer):
    # The default five places overflow on a burst of relay calls, and Windows
    # then holds each refused loopback connection for 0.5 to 2 seconds.
    request_queue_size = 128


TLS_CERTIFICATES = {}


__all__ = [
    "DISCOVER_RESULT",
    "FakeTransport",
    "LOOPBACK",
    "stub_reachable_daemon",
    "RELAY_FILE",
    "ROOT",
    "SRC",
    "load_relay",
    "run_http_server",
    "run_pump",
]
