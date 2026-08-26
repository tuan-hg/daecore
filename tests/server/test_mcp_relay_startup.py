"""Relay cold-startup discipline around the readiness boundary.

The host's MCP `initialize` deadline starts the moment the relay process is
spawned, so the stdio pump must start immediately: the authenticated
readiness boundary is observed on a concurrent diagnostic thread, never as a
pre-pump gate (per-request readiness is daemon-side — recall-class calls
park on the readiness event inside their own tool deadline). The boundary
wait itself must also fail fast on pidfile states that can never
authenticate, instead of burning the tokenless grace against them.

Sibling of ``test_mcp_relay_attach.py`` (test-file size ratchet); the stub
daemon harness is deliberately duplicated to keep both files self-contained.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from daecore.daemon import pidfile as daemon_pidfile

ROOT = Path(__file__).resolve().parents[2]
RELAY_FILE = ROOT / "src" / "daecore" / "scripts" / "mcp_relay.py"

LOOPBACK = "127.0.0.1"


@pytest.fixture
def relay():
    spec = importlib.util.spec_from_file_location(
        "daecore_mcp_relay_startup_test", RELAY_FILE,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _ReadyHandler(BaseHTTPRequestHandler):
    """Minimal stdlib daemon stand-in answering every POST with readiness."""

    seen: list

    def log_message(self, *args):  # noqa: A003 - stdlib hook, silence the log
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self.seen.append(self.path)
        body = json.dumps(
            {"readiness": {"phase": "ready", "posture": "model-free"}}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _stub_daemon(seen: list):
    handler = type("_Handler", (_ReadyHandler,), {"seen": seen})
    server = ThreadingHTTPServer((LOOPBACK, 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[0], server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.parametrize("state", ["shutdown-incomplete"])
def test_attach_ready_fails_fast_on_a_terminal_tokenless_state(
    relay, monkeypatch, tmp_path, state,
):
    """A recovery record or interrupted-shutdown marker never gains a token.

    Unlike the cold-spawn window (where the token appears moments after the
    bind), these states are terminal for authentication: waiting the tokenless
    grace against them is pure lost budget."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    document = json.dumps({
        "schema": daemon_pidfile.PIDFILE_SCHEMA,
        "state": state,
        "pid": 4321,
        "host": LOOPBACK,
        "port": 7424,
    })
    seen: list = []
    with _stub_daemon(seen) as (host, port):
        (tmp_path / "daemon.pid").write_text(document, encoding="utf-8")
        started = time.monotonic()
        readiness = relay._wait_daemon_ready(host, port, 30.0)
        elapsed = time.monotonic() - started

    assert readiness is None
    assert seen == []
    assert elapsed < 3.0, "terminal tokenless states must not burn the grace"


def test_main_starts_the_pump_without_waiting_for_readiness(relay, monkeypatch):
    """The host's MCP `initialize` deadline starts at relay spawn: a cold
    model warm-up must never hold the stdio pump hostage. Readiness is a
    background stderr diagnostic; per-request waits are daemon-side (the
    recall-class warm gate)."""
    release = threading.Event()
    pumped = threading.Event()
    pump_kwargs = {}
    monkeypatch.setattr(relay, "_force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "_start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "_native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay, "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "_tcp_alive", lambda *a, **k: True)
    monkeypatch.setattr(
        relay, '_wait_local_daemon_identity', lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        relay, "_wait_daemon_ready",
        lambda *a, **k: release.wait(timeout=10) and None,
    )
    def _run_relay(**kwargs):
        pump_kwargs.update(kwargs)
        pumped.set()

    monkeypatch.setattr(relay, "run_relay", _run_relay)

    started = time.monotonic()
    try:
        relay.main()
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert pumped.is_set()
    assert pump_kwargs['hold_conversation'] is True
    assert elapsed < 5.0, "main must not block the pump on the readiness wait"


def test_diagnostic_thread_start_failure_does_not_kill_the_pump(relay, monkeypatch):
    pumped = []

    class _UnstartableThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError('thread unavailable')

    monkeypatch.setattr(relay, '_force_utf8_stdio', lambda: None)
    monkeypatch.setattr(relay, '_start_parent_watchdog', lambda: None)
    monkeypatch.setattr(relay, '_native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(
        relay,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(relay, '_tcp_alive', lambda *_a, **_k: True)
    monkeypatch.setattr(
        relay, '_wait_local_daemon_identity', lambda *_a, **_k: True,
    )
    monkeypatch.setattr(relay.threading, 'Thread', _UnstartableThread)
    monkeypatch.setattr(relay, 'run_relay', lambda **_kwargs: pumped.append(True))

    relay.main()

    assert pumped == [True]


def test_attachment_thread_start_failure_does_not_kill_the_pump(
    relay, monkeypatch, capsys,
):
    class _Attachment:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            raise RuntimeError('thread unavailable')

        def close(self):
            pytest.fail('an attachment that never started must not be closed')

    monkeypatch.setattr(relay, '_ConversationAttachment', _Attachment)

    relay.run_relay(
        io.StringIO(''), io.StringIO(),
        url='http://127.0.0.1:7424/mcp', host='127.0.0.1', port=7424,
        timeout=1.0, spawn_timeout=1.0, hold_conversation=True,
    )

    assert 'conversation attachment unavailable' in capsys.readouterr().err


def test_parent_watchdog_thread_failure_is_best_effort(relay, monkeypatch):
    class _Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError('thread unavailable')

    monkeypatch.setattr(relay.os, 'name', 'posix')
    monkeypatch.setattr(relay.os, 'getppid', lambda: 123)
    monkeypatch.setattr(relay.threading, 'Thread', _Thread)

    relay._start_parent_watchdog()


def test_main_demand_starts_a_missing_local_daemon(relay, monkeypatch):
    spawned = []
    pumped = []
    monkeypatch.setattr(relay, '_force_utf8_stdio', lambda: None)
    monkeypatch.setattr(relay, '_start_parent_watchdog', lambda: None)
    monkeypatch.setattr(relay, '_native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(
        relay,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(relay, '_tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay, '_maybe_spawn_daemon',
        lambda host, port, timeout: spawned.append((host, port, timeout)) or True,
    )
    monkeypatch.setattr(relay, 'start_readiness_reporter', lambda *_a, **_k: None)
    monkeypatch.setattr(relay, 'run_relay', lambda **kwargs: pumped.append(kwargs))

    relay.main()

    assert spawned == [('127.0.0.1', 7424, 60.0)]
    assert len(pumped) == 1


def test_recovery_refuses_a_foreign_process_on_the_managed_port(
    relay, monkeypatch,
):
    state = relay._RelayState()
    frame = {'jsonrpc': '2.0', 'id': 17, 'method': 'tools/list'}
    state.observe_downstream(frame)
    out = io.StringIO()
    monkeypatch.setattr(relay, '_native_lifecycle_disabled', lambda: False)
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(relay, '_tcp_alive', lambda *_a, **_k: True)
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay, '_maybe_spawn_daemon',
        lambda *_a, **_k: pytest.fail('an occupied foreign port must not spawn'),
    )
    monkeypatch.setattr(
        relay, '_reattach',
        lambda *_a, **_k: pytest.fail('MCP must not be forwarded to a foreign port'),
    )

    recovered = relay._recover_unreachable_daemon(
        'http://127.0.0.1:7424/mcp', '127.0.0.1', 7424,
        frame, state, {'id': None, 'timeout': 1.0}, out, 1.0,
    )

    assert recovered is False
    response = json.loads(out.getvalue())
    assert response['id'] == 17
    assert response['error']['code'] == -32000
