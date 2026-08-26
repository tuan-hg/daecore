"""Private harness shared by the native-free MCP relay tests.

The relay is deliberately loaded by file path so these tests exercise the
same stdlib-only artifact that hosts execute.  The loopback server helper owns
the repeated start, shutdown, close, and join sequence used by protocol tests;
individual test modules still own their request handlers and assertions.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
RELAY_FILE = SRC / "daecore" / "scripts" / "mcp_relay.py"
LOOPBACK = "127.0.0.1"


def load_relay(module_name: str = "daecore_mcp_relay_under_test"):
    """Load a fresh relay module without importing the Daecore package."""
    spec = importlib.util.spec_from_file_location(module_name, RELAY_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeTransport:
    """Scriptable legacy daemon adapter used by relay-pump tests."""

    _terminated = None

    def __init__(self) -> None:
        self.calls = []
        self.eras = []
        self.session_counter = 0
        self.fail_next_404_for_method = None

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
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": "Bad Request: Missing session ID",
                        },
                    }
                ],
                session_id,
            )
        if method == "initialize":
            self.session_counter += 1
            next_session = f"sess-{self.session_counter}"
            return (
                [
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {"protocolVersion": "2025-06-18"},
                    }
                ],
                next_session,
            )
        if method == "notifications/initialized" or payload.get("id") is None:
            return [], session_id
        return (
            [
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"echo": method},
                }
            ],
            session_id,
        )


def run_pump(relay, frames, transport, *, url="http://x/mcp", era="legacy"):
    """Drive the relay over scripted host frames and return its responses."""
    transport._terminated = relay._SessionTerminated
    incoming = io.StringIO("".join(json.dumps(frame) + "\n" for frame in frames))
    outgoing = io.StringIO()
    original_post = relay._post_jsonrpc
    prior_era = os.environ.get("DAECORE_RELAY_ERA")
    relay._post_jsonrpc = transport
    if era is None:
        os.environ.pop("DAECORE_RELAY_ERA", None)
    else:
        os.environ["DAECORE_RELAY_ERA"] = era
    try:
        relay.run_relay(incoming, outgoing, url=url, timeout=5.0)
    finally:
        relay._post_jsonrpc = original_post
        if prior_era is None:
            os.environ.pop("DAECORE_RELAY_ERA", None)
        else:
            os.environ["DAECORE_RELAY_ERA"] = prior_era
    return [json.loads(line) for line in outgoing.getvalue().splitlines() if line.strip()]


@contextlib.contextmanager
def run_http_server(handler_cls):
    """Run one stdlib handler on an ephemeral loopback port."""
    server = ThreadingHTTPServer((LOOPBACK, 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[0], server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


__all__ = [
    "FakeTransport",
    "LOOPBACK",
    "RELAY_FILE",
    "ROOT",
    "SRC",
    "load_relay",
    "run_http_server",
    "run_pump",
]
