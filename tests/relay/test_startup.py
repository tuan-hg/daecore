"""Relay cold-startup discipline around the readiness boundary.

The host's MCP `initialize` deadline starts the moment the relay process is
spawned, so the stdio pump must start immediately: the authenticated
readiness boundary is observed on a concurrent diagnostic thread, never as a
pre-pump gate (per-request readiness is daemon-side — recall-class calls
park on the readiness event inside their own tool deadline). The boundary
wait itself must also fail fast on pidfile states that can never
authenticate, instead of burning the tokenless grace against them.

The shared relay harness owns the loopback server lifecycle; this module owns
only startup and diagnostic-thread behavior.
"""

from __future__ import annotations

import contextlib
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from tests._helpers.broken_stream import BrokenStream
from tests.relay._support import LOOPBACK, installed_home, load_relay, run_http_server


@pytest.fixture
def relay():
    return load_relay("daecore_mcp_relay_startup_test")


@pytest.fixture(autouse=True)
def _installed_home():
    """Every start here happens where Daecore is installed; a relay refuses a folder that is not there."""
    installed_home()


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
        body = json.dumps({"readiness": {"phase": "ready", "posture": "model-free"}}).encode(
            "utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _stub_daemon(seen: list):
    handler = type("_Handler", (_ReadyHandler,), {"seen": seen})
    with run_http_server(handler) as endpoint:
        yield endpoint


@pytest.mark.parametrize("state", ["shutdown-incomplete"])
def test_attach_ready_fails_fast_on_a_terminal_tokenless_state(
    relay,
    monkeypatch,
    tmp_path,
    state,
):
    """A recovery record or interrupted-shutdown marker never gains a token.

    Unlike the cold-spawn window (where the token appears moments after the
    bind), these states are terminal for authentication: waiting the tokenless
    grace against them is pure lost budget."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    document = json.dumps(
        {
            "schema": daemon_pidfile.PIDFILE_SCHEMA,
            "state": state,
            "pid": 4321,
            "host": LOOPBACK,
            "port": 7424,
        }
    )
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
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *a, **k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: True)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("a published daemon needs no start"),
    )
    monkeypatch.setattr(
        relay,
        "_wait_daemon_ready",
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
    assert pump_kwargs["hold_conversation"] is True
    assert elapsed < 5.0, "main must not block the pump on the readiness wait"


def test_diagnostic_thread_start_failure_does_not_kill_the_pump(relay, monkeypatch):
    pumped = []

    class _UnstartableThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("thread unavailable")

    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: True)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("a published daemon needs no start"),
    )
    monkeypatch.setattr(relay.threading, "Thread", _UnstartableThread)
    monkeypatch.setattr(relay, "run_relay", lambda **_kwargs: pumped.append(True))

    relay.main()

    assert pumped == [True]


def test_attachment_thread_start_failure_does_not_kill_the_pump(
    relay,
    monkeypatch,
    capsys,
):
    class _Attachment:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("thread unavailable")

        def close(self):
            pytest.fail("an attachment that never started must not be closed")

    monkeypatch.setattr(relay, "ConversationAttachment", _Attachment)

    relay.run_relay(
        io.StringIO(""),
        io.StringIO(),
        url="https://127.0.0.1:7424/mcp",
        host="127.0.0.1",
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        hold_conversation=True,
    )

    err = capsys.readouterr().err
    assert "could not attach to Daecore" in err and "reconnect this MCP server" in err


def test_without_its_worker_a_relay_refuses_a_handshake_it_cannot_serve(relay, monkeypatch):
    """Nothing can announce tools later, so the handshake is refused as for an
    explicit endpoint instead of being answered without tools that never come."""

    class _Attachment:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("thread unavailable")

    monkeypatch.setattr(relay, "ConversationAttachment", _Attachment)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "disabled")
    initialize = {
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "host", "version": "0"}},
    }
    out = io.StringIO()

    relay.run_relay(
        io.StringIO(json.dumps(initialize) + "\n"), out,
        url="https://127.0.0.1:7424/mcp", host="127.0.0.1", port=7424,
        timeout=1.0, spawn_timeout=1.0, hold_conversation=True,
    )

    answer = json.loads(out.getvalue())
    assert answer["error"]["code"] == -32000
    assert "daecore enable" in answer["error"]["message"]


def test_parent_watchdog_thread_failure_is_best_effort(relay, monkeypatch):
    class _Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("thread unavailable")

    monkeypatch.setattr(relay.os, "name", "posix")
    monkeypatch.setattr(relay.os, "getppid", lambda: 123)
    monkeypatch.setattr(relay.threading, "Thread", _Thread)

    relay.start_parent_watchdog()


def test_main_demand_starts_a_missing_local_daemon(relay, monkeypatch):
    spawned = []
    pumped = []
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay,
        "maybe_spawn_daemon",
        lambda host, port, timeout: spawned.append((host, port, timeout)) or True,
    )
    monkeypatch.setattr(relay, "start_readiness_reporter", lambda *_a, **_k: None)
    monkeypatch.setattr(relay, "run_relay", lambda **kwargs: pumped.append(kwargs))

    relay.main()

    assert spawned == [("127.0.0.1", 7424, 60.0)]
    assert len(pumped) == 1


@pytest.mark.parametrize("condition", ["update-in-progress", "start-failed"])
def test_main_keeps_the_relay_up_when_the_daemon_is_unavailable(relay, monkeypatch, condition):
    """The handshake is then answered without tools; an exited stdio server
    would need a manual reconnect once the daemon returns."""
    spawned = []
    pumped = []
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: condition == "update-in-progress")
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon", lambda *args: bool(spawned.append(args)),
    )
    monkeypatch.setattr(
        relay, "start_readiness_reporter",
        lambda *_a, **_k: pytest.fail("no daemon to report readiness for"),
    )
    monkeypatch.setattr(relay, "run_relay", lambda **kwargs: pumped.append(kwargs))

    started = time.monotonic()
    relay.main()

    assert time.monotonic() - started < 5.0, "a finished start must not wait out the allowance"
    assert spawned == ([] if condition == "update-in-progress" else [("127.0.0.1", 7424, 60.0)])
    assert len(pumped) == 1


def test_main_stays_up_and_elects_when_the_port_has_no_published_identity(relay, monkeypatch):
    """A listener that never published, such as a process an abandoned start
    left behind, goes through the start's election, whose settlement can stop
    it; the relay never exits on it, so its tools can still appear later."""
    spawned = []
    pumped = []
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon", lambda *args: bool(spawned.append(args)),
    )
    monkeypatch.setattr(
        relay, "start_readiness_reporter",
        lambda *_a, **_k: pytest.fail("no daemon to report readiness for"),
    )
    monkeypatch.setattr(relay, "run_relay", lambda **kwargs: pumped.append(kwargs))

    relay.main()

    assert spawned == [("127.0.0.1", 7424, 60.0)]
    assert len(pumped) == 1 and pumped[0]["allow_spawn"] is True


@pytest.mark.parametrize("interrupted", [True, False])
def test_main_says_why_tools_are_late_when_maintenance_was_interrupted(relay, monkeypatch, capsys, interrupted):
    """A start that first finishes an interrupted update says so, instead of only that Daecore is not answering."""
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay, "_resolve_daemon_url", lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "maybe_spawn_daemon", lambda *_args: False)
    monkeypatch.setattr(
        relay, "_native_maintenance_artifact_refusal",
        lambda: {"operation": "daecore.internal.runtime.update"} if interrupted else None,
    )
    monkeypatch.setattr(relay, "run_relay", lambda **_kwargs: None)

    relay.main()

    err = capsys.readouterr().err
    assert ("finishing an interrupted update or restore" in err) is interrupted
    assert ("not answering at 127.0.0.1:7424 yet" in err) is not interrupted
    assert "run `daecore restart` if they do not" in err


def test_main_answers_the_handshake_while_a_slow_start_continues(relay, monkeypatch):
    """The host's handshake deadline starts at launch: a daemon start that
    outlasts the allowance keeps running while the pump answers."""
    release = threading.Event()
    spawned = []
    pumped = []
    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_HANDSHAKE_START_WAIT_SEC", 0.2)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon", lambda *args: spawned.append(args) or release.wait(10),
    )
    monkeypatch.setattr(
        relay, "start_readiness_reporter",
        lambda *_a, **_k: pytest.fail("no daemon to report readiness for"),
    )
    monkeypatch.setattr(relay, "run_relay", lambda **kwargs: pumped.append(kwargs))

    started = time.monotonic()
    try:
        relay.main()
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert spawned == [("127.0.0.1", 7424, 60.0)]
    assert len(pumped) == 1
    assert elapsed < 5.0


def test_main_answers_the_handshake_at_once_when_no_start_thread_can_run(relay, monkeypatch):
    """Run inline, the daemon start could hold the handshake for its whole
    budget; the conversation worker starts the daemon instead."""
    pumped = []

    class _NoThread:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay.threading, "Thread", _NoThread)
    monkeypatch.setattr(
        relay, "maybe_spawn_daemon", lambda *_a: pytest.fail("the handshake must not wait on an inline start"),
    )
    monkeypatch.setattr(
        relay, "start_readiness_reporter",
        lambda *_a, **_k: pytest.fail("no daemon to report readiness for"),
    )
    monkeypatch.setattr(relay, "run_relay", lambda **kwargs: pumped.append(kwargs))

    relay.main()

    assert len(pumped) == 1
    assert pumped[0]["hold_conversation"] is True and pumped[0]["allow_spawn"] is True


def _spawn_guards_open(relay, monkeypatch):
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_maintenance_artifact_refusal", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_state", lambda: "enabled")
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    # Nothing listens yet: a listener without identity would refuse the start.
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)


def test_native_maintenance_delegates_recovery_to_package_serve(
    relay,
    monkeypatch,
):
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        relay,
        "_native_maintenance_artifact_refusal",
        lambda: {"kind": "daecore.lifecycle.maintenance"},
    )
    monkeypatch.setattr(
        relay,
        "native_lifecycle_state",
        lambda: pytest.fail("package recovery election must happen first"),
    )
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 1) == "lead"


def test_a_listener_without_identity_is_never_started_into(relay, monkeypatch):
    """Settlement already ran for the elected caller; whatever still listens
    unidentified is no start's to replace, and a new `serve` could not bind."""
    _spawn_guards_open(relay, monkeypatch)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_OCCUPIED_GRACE_SEC", 0.2)
    monkeypatch.setattr(
        relay, "spawn_daemon_process",
        lambda *_a, **_k: pytest.fail("serve must not be started into an occupied port"),
    )

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 5) == "occupied"
    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=5.0) is False


def test_a_listener_that_proves_its_identity_within_the_grace_is_adopted(relay, monkeypatch):
    """A published daemon can answer /health slowly just after it starts; that
    is not an occupied port, and its tools belong in the handshake."""
    _spawn_guards_open(relay, monkeypatch)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    answers = iter((False, False, False, True))
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: next(answers, True))
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 10) == "ready"


@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_native_maintenance_with_live_lifecycle_owner_is_refused(
    relay,
    monkeypatch,
    capsys,
    stream_state,
):
    refusal = {
        "kind": "daecore.lifecycle.maintenance",
        "active": True,
        "retryable": True,
        "reason": "lifecycle maintenance/startup lease is active",
    }
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        relay,
        "_native_maintenance_artifact_refusal",
        lambda: {"kind": "daecore.lifecycle.maintenance"},
    )
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: refusal)
    monkeypatch.setattr(
        relay,
        "native_lifecycle_state",
        lambda: pytest.fail("a live owner must refuse before package startup"),
    )

    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(relay.sys, 'stderr', BrokenStream(error))
        assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 1) == "refused"
    captured = capsys.readouterr()
    if stream_state == 'open':
        # One plain sentence for people, then the record itself on one line.
        sentence, record = captured.err.strip().splitlines()
        assert sentence.startswith('daecore relay: Daecore ') and json.loads(record) == refusal
    assert captured.out == ''


def test_spawn_wait_stops_when_package_recovery_child_exits(
    relay,
    monkeypatch,
):
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_args: False)
    monkeypatch.setattr(
        relay.time,
        "sleep",
        lambda _seconds: pytest.fail("an exited recovery child must fail fast"),
    )
    process = type("Process", (), {"poll": lambda self: 2})()

    assert relay._wait_local_daemon_identity(
        LOOPBACK,
        7424,
        60.0,
        process=process,
    ) is False


def test_spawn_waits_for_lifecycle_owner_and_adopts_its_daemon(relay, monkeypatch):
    """An enable or competing spawn can hold the lifecycle lease briefly.

    That is a convergence signal, not a failed cold start: if its daemon
    becomes healthy inside this caller's budget, the first tool call must use
    it instead of returning retry-me.
    """
    _spawn_guards_open(relay, monkeypatch)
    health = iter((False, True))
    monkeypatch.setattr(
        relay,
        "_local_daemon_identity",
        lambda *_a, **_k: next(health, True),
    )
    monkeypatch.setattr(
        relay,
        "_native_lifecycle_spawn_refusal",
        lambda: {"kind": "daecore.lifecycle.maintenance", "retryable": True},
    )
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: pytest.fail("a peer-owned healthy daemon must be adopted"),
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is True


def test_spawn_waits_for_lifecycle_lease_then_starts_daemon(relay, monkeypatch):
    """A lone relay arriving during `daecore enable` starts after the lease clears."""
    _spawn_guards_open(relay, monkeypatch)
    refusals = iter((
        {"kind": "daecore.lifecycle.maintenance", "retryable": True},
        None,
    ))
    spawned = []
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay,
        "_native_lifecycle_spawn_refusal",
        lambda: next(refusals, None),
    )
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(relay, "_daecore_serve_commands", lambda _selection: [["daecore"]])
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    monkeypatch.setattr(
        relay,
        "spawn_daemon_process",
        lambda *_a, **_k: (spawned.append(True) or True, object()),
    )
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: True,
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is True
    assert spawned == [True]


def test_spawn_does_not_try_another_launcher_after_child_exit(
    relay,
    monkeypatch,
):
    _spawn_guards_open(relay, monkeypatch)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: [["broken"], ["broken"], ["safe"]],
    )
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    spawned = []

    class Process:
        def __init__(self, exit_code):
            self.exit_code = exit_code

        def poll(self):
            return self.exit_code

    def spawn(cmd, **_kwargs):
        spawned.append(cmd)
        return True, Process(2 if cmd[0] == "broken" else None)

    waits = iter((False, True))
    monkeypatch.setattr(relay, "spawn_daemon_process", spawn)
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: next(waits),
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is False
    assert [cmd[0] for cmd in spawned] == ["broken"]


def test_spawn_does_not_retry_while_the_first_child_is_still_running(
    relay,
    monkeypatch,
):
    _spawn_guards_open(relay, monkeypatch)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: [["running"], ["must-not-spawn"]],
    )
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    spawned = []
    process = type("Process", (), {"poll": lambda self: None})()
    monkeypatch.setattr(
        relay,
        "spawn_daemon_process",
        lambda cmd, **_kwargs: (spawned.append(cmd) or True, process),
    )
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: False,
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is False
    assert [cmd[0] for cmd in spawned] == ["running"]


def test_one_relay_issues_only_one_concurrent_spawn(relay, monkeypatch):
    """The attachment worker and first tool call share one in-process election."""
    _spawn_guards_open(relay, monkeypatch)
    first_spawn_entered = threading.Event()
    release_first_spawn = threading.Event()
    daemon_ready = threading.Event()
    spawned = []
    results = []

    monkeypatch.setattr(
        relay,
        "_native_lifecycle_spawn_refusal",
        lambda: None,
    )
    monkeypatch.setattr(
        relay,
        "_local_daemon_identity",
        lambda *_a, **_k: daemon_ready.is_set(),
    )
    monkeypatch.setattr(relay, "_daecore_serve_commands", lambda _selection: [["daecore"]])
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)

    def _spawn(*_args, **_kwargs):
        spawned.append(True)
        first_spawn_entered.set()
        assert release_first_spawn.wait(timeout=2.0)
        daemon_ready.set()
        return True, object()

    monkeypatch.setattr(relay, "spawn_daemon_process", _spawn)
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: daemon_ready.is_set(),
    )

    def _call_spawn():
        results.append(relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=2.0))

    second_waiting = threading.Event()
    election = relay._DAEMON_SPAWN_ELECTION

    class ObservedElection:
        def acquire(self, *, timeout):
            if election.acquire(blocking=False):
                return True
            second_waiting.set()
            return election.acquire(timeout=timeout)

        def release(self):
            election.release()

    monkeypatch.setattr(relay, '_DAEMON_SPAWN_ELECTION', ObservedElection())
    first = threading.Thread(target=_call_spawn)
    second = threading.Thread(target=_call_spawn)
    first.start()
    try:
        assert first_spawn_entered.wait(timeout=1.0)
        second.start()
        assert second_waiting.wait(timeout=1.0), 'contender never reached the held election'
        assert spawned == [True]
        assert not daemon_ready.is_set()
    finally:
        release_first_spawn.set()
        first.join(timeout=2.0)
        if second.ident is not None:
            second.join(timeout=2.0)

    assert not first.is_alive() and not second.is_alive()
    assert results == [True, True]
    assert spawned == [True]


def test_recovery_refuses_a_foreign_process_on_the_managed_port(
    relay,
    monkeypatch,
):
    out = io.StringIO()
    endpoint = relay.RelayEndpoint("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, 1.0, True)
    state = relay._RelayState(out=out, endpoint=endpoint, timeout=1.0)
    frame = {"jsonrpc": "2.0", "id": 17, "method": "tools/list"}
    state.observe_downstream(frame)
    monkeypatch.setattr(relay, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(relay, "_update_in_progress", lambda: False)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay,
        "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("an occupied foreign port must not spawn"),
    )
    monkeypatch.setattr(
        relay,
        "_discover",
        lambda *_a, **_k: pytest.fail("MCP must not be forwarded to a foreign port"),
    )

    recovered = relay._recover_unreachable_daemon(frame, state)

    assert recovered is False
    response = json.loads(out.getvalue())
    assert response["id"] == 17
    assert response["error"]["code"] == -32000
