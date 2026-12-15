"""Private harness shared by the service-launch and agent connection tests.

The relay is deliberately loaded by file path so these tests exercise the
same stdlib-only helper that the compiled program verifies.  The loopback server helper owns
the repeated start, shutdown, close, and join sequence used by protocol tests;
individual test modules still own their request handlers and assertions.
"""

from __future__ import annotations

import contextlib
import importlib.util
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
    "LOOPBACK",
    "RELAY_FILE",
    "ROOT",
    "SRC",
    "load_relay",
    "run_http_server",
]
