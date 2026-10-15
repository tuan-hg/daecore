"""Relay framing, recovery, ordering, and real-pipe transport."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from tests._helpers.runtime_targets import make_runtime_target
from tests.relay._support import RELAY_FILE, SRC, stub_reachable_daemon
from tests.relay._support import FakeTransport as _FakeTransport
from tests.relay._support import load_relay as _load_relay
from tests.relay._support import run_pump as _run_pump

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# --------------------------------------------------------------------------- #
# SSE frame parsing.
# --------------------------------------------------------------------------- #


def test_parse_sse_single_event():
    relay = _load_relay()
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n\n'
    frames = relay._parse_sse_frames(body)
    assert frames == [{"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}]


def test_parse_sse_multiple_events_all_forwarded():
    """A body with a notification BEFORE the result must yield BOTH frames --
    a first-`data:`-line shortcut would drop the second."""
    relay = _load_relay()
    body = (
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0","id":7,"result":{"done":true}}\n\n'
    )
    frames = relay._parse_sse_frames(body)
    assert len(frames) == 2
    assert frames[0]["method"] == "notifications/message"
    assert frames[1]["id"] == 7


def test_parse_response_body_plain_json():
    """If an operator flips json_response=True daemon-side, a plain JSON body is
    a single frame."""
    relay = _load_relay()
    frames = relay._parse_response_body('{"jsonrpc":"2.0","id":3,"result":5}', "application/json")
    assert frames == [{"jsonrpc": "2.0", "id": 3, "result": 5}]


# --------------------------------------------------------------------------- #
# Pidfile + url resolution (fixture pidfile, never the live ~/.daecore).
# --------------------------------------------------------------------------- #


def test_resolve_daemon_url_from_pidfile(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 123, "host": "127.0.0.1", "port": 9999}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    url, host, port, explicit = relay._resolve_daemon_url()
    assert url == "https://127.0.0.1:9999/mcp"
    assert (host, port, explicit) == ("127.0.0.1", 9999, False)


def test_resolve_daemon_url_explicit_override(monkeypatch):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_DAEMON_URL", "https://127.0.0.1:8888")
    url, host, port, explicit = relay._resolve_daemon_url()
    assert url == "https://127.0.0.1:8888/mcp"  # /mcp appended to bare root
    assert explicit is True


def test_resolve_daemon_url_defaults(monkeypatch, tmp_path):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
    url, host, port, explicit = relay._resolve_daemon_url()
    assert (host, port, explicit) == ("127.0.0.1", 7424, False)


@pytest.mark.parametrize(("raw", "seconds"), [("90.5", 90.5), ("nan", 60.0), ("inf", 60.0), ("soon", 60.0)])
def test_a_numeric_setting_reads_anything_but_a_finite_number_as_its_default(monkeypatch, raw, seconds):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", raw)
    assert relay._env_float("DAECORE_SPAWN_TIMEOUT", 60.0) == seconds


def test_daecore_serve_commands_use_env_cli_without_a_runtime(monkeypatch, tmp_path):
    relay = _load_relay()
    cli = tmp_path / "daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)
    assert relay._daecore_serve_commands() == [[str(cli)]]


def test_daecore_serve_commands_select_only_the_sandboxed_current_runtime(
    monkeypatch, tmp_path,
):
    relay = _load_relay()
    home = tmp_path / "home"
    target = make_runtime_target(home, "daecore-current")
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    (home / "runtime" / "current").write_text(str(target), encoding="utf-8")
    cli = tmp_path / "daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)

    assert relay._daecore_serve_commands() == [
        [str(python), "-I", "-m", "daecore.cli"],
    ]


def test_daecore_serve_commands_refuse_a_current_pointer_escape(
    monkeypatch, tmp_path,
):
    relay = _load_relay()
    home = tmp_path / "home"
    runtime = home / "runtime"
    runtime.mkdir(parents=True)
    outside = tmp_path / "foreign"
    outside_scripts = outside / ("Scripts" if os.name == "nt" else "bin")
    outside_scripts.mkdir(parents=True)
    (outside_scripts / ("pythonw.exe" if os.name == "nt" else "python")).write_text(
        "", encoding="utf-8",
    )
    (runtime / "current").write_text(str(outside), encoding="utf-8")
    cli = tmp_path / "safe-daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)

    with pytest.raises(relay.DaemonRuntimeError, match="repair"):
        relay._daecore_serve_commands()


def test_daecore_serve_commands_skip_current_runtime_without_distribution_evidence(
    monkeypatch, tmp_path,
):
    relay = _load_relay()
    home = tmp_path / "home"
    target = home / "runtime" / "daecore-corrupt"
    scripts = target / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    (scripts / ("pythonw.exe" if os.name == "nt" else "python")).write_text(
        "", encoding="utf-8",
    )
    site = (
        target / "Lib" / "site-packages"
        if os.name == "nt"
        else target / "lib" / "python3.12" / "site-packages"
    )
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (home / "runtime" / "current").write_text(str(target), encoding="utf-8")
    cli = tmp_path / "safe-daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)

    with pytest.raises(relay.DaemonRuntimeError, match="repair"):
        relay._daecore_serve_commands()


def test_daecore_serve_commands_skip_ambiguous_current_distribution(
    monkeypatch, tmp_path,
):
    relay = _load_relay()
    home = tmp_path / "home"
    target = home / "runtime" / "daecore-ambiguous"
    scripts = target / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    (scripts / ("pythonw.exe" if os.name == "nt" else "python")).write_text(
        "", encoding="utf-8",
    )
    site = (
        target / "Lib" / "site-packages"
        if os.name == "nt"
        else target / "lib" / "python3.12" / "site-packages"
    )
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    for version in ("1.0.0", "2.0.0"):
        dist = site / f"daecore-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Name: daecore\nVersion: {version}\n", encoding="utf-8",
        )
        (dist / "RECORD").write_text(
            "daecore/__init__.py,,\n", encoding="utf-8",
        )
    (home / "runtime" / "current").write_text(str(target), encoding="utf-8")
    cli = tmp_path / "safe-daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)

    with pytest.raises(relay.DaemonRuntimeError, match="repair"):
        relay._daecore_serve_commands()


def test_runtime_target_rejects_empty_distribution_record(tmp_path):
    relay = _load_relay()
    target = make_runtime_target(tmp_path)
    package = relay.installed_package_root(target)
    assert package is not None
    (package.parent / "daecore-1.0.0.dist-info/RECORD").write_text("", encoding="utf-8")
    assert relay.runtime_target_problem(target, tmp_path / "runtime") == "distribution RECORD is empty"


def test_daecore_serve_commands_ignore_pidfile_python(monkeypatch, tmp_path):
    """A prior interpreter is diagnostic state, never a launcher authority."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    py = tmp_path / "venv-python.exe"
    py.write_text("", encoding="utf-8")
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "python_executable": str(py)}),
        encoding="utf-8",
    )
    monkeypatch.delenv("DAECORE_CLI", raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(relay, "find_executable", lambda _name: None)
    assert relay._daecore_serve_commands() == []


def test_resolve_tool_timeout_prefers_pidfile(monkeypatch, tmp_path):
    """The daemon's effective tool timeout is read from the pidfile (its
    authoritative published value), NOT from the relay's env -- so a config-only
    timeout bump the relay never saw still sizes the read timeout correctly."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    # Daemon published 120s (e.g. operator raised mcp.tool_timeout_sec in
    # config); the relay env carries the stale 25s default.
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 120.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "25")
    assert relay._resolve_tool_timeout() == 120.0


@pytest.mark.parametrize("override", ["90", "0", "2e6", "-1", "nan"])
def test_resolve_tool_timeout_falls_back_to_env(monkeypatch, tmp_path, override):
    """Before any daemon writes a pidfile (cold start), the env is the fallback
    -- it mirrors the daemon's own highest-precedence input, and like the daemon
    keeps the default for an override outside 0 to the ceiling."""
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", override)
    usable = 0 <= float(override) <= relay.MAX_TOOL_TIMEOUT_SEC
    assert relay._resolve_tool_timeout() == (float(override) if usable else relay._DEFAULT_TOOL_TIMEOUT_SEC)


def test_resolve_tool_timeout_default_when_unset(monkeypatch, tmp_path):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)
    assert relay._resolve_tool_timeout() == relay._DEFAULT_TOOL_TIMEOUT_SEC


@pytest.mark.parametrize("recorded", ["not-a-number", 10**400], ids=["text", "beyond-float-range"])
def test_resolve_tool_timeout_ignores_corrupt_pidfile_field(monkeypatch, tmp_path, recorded):
    """A pidfile value that is not a usable number falls through to env, never crashes."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_text(
        json.dumps(
            {"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": recorded}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "42")
    assert relay._resolve_tool_timeout() == 42.0


@pytest.mark.parametrize(
    "recorded", [float("inf"), 10**100, 3e6], ids=["infinite", "beyond-socket-range", "beyond-windows-socket-range"],
)
def test_read_timeout_treats_an_unwaitable_tool_cap_as_no_cap(monkeypatch, tmp_path, recorded):
    """A socket cannot wait this long; the read timeout used to overflow on every POST."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": recorded}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))

    assert relay._read_timeout_from_pidfile() == relay._DISABLED_TIMEOUT_READ_SEC


def test_read_timeout_for_the_largest_honoured_cap_fits_a_socket(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    largest = relay.MAX_TOOL_TIMEOUT_SEC
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": largest}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))

    timeout = relay._read_timeout_from_pidfile()

    assert timeout == relay._MAX_WAIT_SEC
    with socket.socket() as probe:
        probe.settimeout(timeout)


def test_run_relay_read_timeout_tracks_pidfile_tool_timeout(monkeypatch, tmp_path):
    """End-to-end: run_relay sizes the HTTP read timeout to the daemon's
    pidfile-published tool timeout + the buffer, so a slow-but-alive tool is
    never tripped by the relay before the daemon's own timeout answers.

    Regression for the config-only divergence: a daemon honoring 120s while the
    relay env says 25s must still get a 135s read timeout, not 40s."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 120.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "25")

    seen_timeouts: list[float] = []

    def _capture(url, payload, *, timeout, explicit=None):
        seen_timeouts.append(timeout)
        if payload.get("id") is None:
            return []
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {}}]

    in_stream = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}) + "\n"
    )
    out_stream = io.StringIO()
    saved = relay._post_jsonrpc
    relay._post_jsonrpc = _capture
    try:
        # timeout left as None so run_relay resolves it from the pidfile.
        relay.run_relay(in_stream, out_stream, url="http://x/mcp", host="127.0.0.1", port=7424)
    finally:
        relay._post_jsonrpc = saved

    assert seen_timeouts, "the relay never POSTed"
    assert seen_timeouts[0] == pytest.approx(120.0 + relay._READ_TIMEOUT_BUFFER_SEC), (
        "read timeout must be the daemon's effective tool timeout + buffer"
    )


def test_first_attach_reads_a_timeout_published_after_the_relay_started(monkeypatch, tmp_path):
    """The pump can start before any daemon has published its timeout; the first
    attach re-reads it, so a slow tool is not cut at the default's read limit."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)
    seen: list[tuple[str, float]] = []

    def _capture(url, payload, *, timeout, explicit=None):
        seen.append((payload.get("method"), timeout))
        if payload.get("method") == "server/discover":
            # The daemon publishes its value while starting, after the relay resolved one.
            (home / "daemon.pid").write_text(json.dumps(
                {"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 120.0},
            ), encoding="utf-8")
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {}}]

    saved = relay._post_jsonrpc
    relay._post_jsonrpc = _capture
    try:
        relay.run_relay(
            io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}) + "\n"),
            io.StringIO(), url="http://x/mcp", host="127.0.0.1", port=7424,
        )
    finally:
        relay._post_jsonrpc = saved

    assert seen == [
        ("server/discover", relay._DEFAULT_TOOL_TIMEOUT_SEC + relay._READ_TIMEOUT_BUFFER_SEC),
        ("tools/call", 120.0 + relay._READ_TIMEOUT_BUFFER_SEC),
    ]


def test_read_timeout_refreshes_across_daemon_swap(monkeypatch, tmp_path):
    """The relay survives ``daecore update``; if the swapped daemon enforces a
    LARGER tool timeout (operator raised mcp.tool_timeout_sec in the same
    update), the surviving relay must re-read the pidfile and size its read
    timeout to the NEW value -- not keep its startup-cached one.

    Without the reconnect-path re-read, a long-but-alive tool on the new daemon
    would trip the relay at the old (smaller) timeout across exactly the swap
    the relay is built to span."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    pid = home / "daemon.pid"
    pid.write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 25.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    seen: list[tuple[str, float]] = []
    fired_404 = {"done": False}

    def _transport(url, payload, *, timeout, explicit=None):
        method = payload.get("method")
        seen.append((method, timeout))
        # The first tools/list draws a bodyless 404 (the endpoint changed
        # shape under a swap); at that instant the new daemon has rewritten
        # the pidfile to 120s.
        if method == "tools/list" and not fired_404["done"]:
            fired_404["done"] = True
            pid.write_text(
                json.dumps(
                    {"schema": 3, "pid": 2, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 120.0}
                ),
                encoding="utf-8",
            )
            raise relay._EndpointChanged()
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}]

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
    ]
    stub_reachable_daemon(relay, monkeypatch)
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved = relay._post_jsonrpc
    relay._post_jsonrpc = _transport
    try:
        # timeout=None so run_relay resolves (and later re-resolves) from pidfile.
        relay.run_relay(in_stream, out_stream, url="http://x/mcp", host="127.0.0.1", port=7424)
    finally:
        relay._post_jsonrpc = saved

    buffer = relay._READ_TIMEOUT_BUFFER_SEC
    # The FIRST tools/list used the pre-swap timeout (25 + buffer). Recovery
    # re-read the pidfile before re-attaching, so its in-band replay of that
    # read and the host's next read both used the post-swap timeout.
    list_timeouts = [t for (m, t) in seen if m == "tools/list"]
    assert list_timeouts == [
        pytest.approx(25.0 + buffer),
        pytest.approx(120.0 + buffer),
        pytest.approx(120.0 + buffer),
    ]
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[2]["result"] == {"echo": "tools/list"}
    assert by_id[3]["result"] == {"echo": "tools/list"}


def test_update_in_progress_active_live_pid_ignores_stale_mtime(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    lock = home / "update.lock"
    lock.write_text(
        json.dumps({"pid": 4242, "state": "active"}),
        encoding="utf-8",
    )
    stale = time.time() - 3600
    os.utime(lock, (stale, stale))
    monkeypatch.setattr(relay, "pid_is_alive", lambda _pid: True)

    assert relay._update_in_progress() is True
    assert lock.exists()


def test_update_in_progress_dead_pid_never_unlinks_persistent_lock(
    monkeypatch,
    tmp_path,
):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    lock = home / "update.lock"
    lock.write_text(
        json.dumps({"pid": 4242, "state": "active"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(relay, "pid_is_alive", lambda _pid: False)

    assert relay._update_in_progress() is False
    assert lock.exists()


def test_update_in_progress_idle_state_is_not_held(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    (home / "update.lock").write_text(
        json.dumps({"pid": None, "state": "idle"}),
        encoding="utf-8",
    )

    assert relay._update_in_progress() is False


# --------------------------------------------------------------------------- #
# _RelayState dict contract.
# --------------------------------------------------------------------------- #


def test_relay_state_split_pending_separates_calls_from_protocol():
    relay = _load_relay()
    state = relay._RelayState()
    state.observe_downstream({"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {}})
    state.observe_downstream({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    state.observe_downstream({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}})
    replayable, fail_back = state.split_pending()
    replay_methods = [f["method"] for f in replayable]
    fail_methods = [f["method"] for f in fail_back]
    assert "tools/list" in replay_methods
    assert "initialize" not in replay_methods  # excluded -- handshake replay handles it
    assert fail_methods == ["tools/call"]


def test_relay_state_captures_handshake():
    relay = _load_relay()
    state = relay._RelayState()
    init = {"jsonrpc": "2.0", "id": "h", "method": "initialize", "params": {"x": 1}}
    notif = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
    state.observe_downstream(init)
    state.observe_downstream(notif)
    assert state.initialize_request == init
    assert state.pending == {"h": init}


# --------------------------------------------------------------------------- #
# End-to-end pump against a monkeypatched transport (no real daemon).
# --------------------------------------------------------------------------- #


def test_pump_forwards_initialize_and_tool_call():
    relay = _load_relay()
    transport = _FakeTransport()
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "brief"}},
    ]
    out = _run_pump(relay, frames, transport)
    by_id = {f.get("id"): f for f in out if "id" in f}
    assert by_id[1]["result"]["protocolVersion"] == "2025-06-18"
    assert by_id[2]["result"]["echo"] == "tools/call"


def test_pump_tool_call_404_fails_back_with_retry_me(monkeypatch):
    """A bodyless 404 on a tools/call takes the recovery path: the call is
    failed back to the host with the retry-me error -- never a silent stall
    or a blind replay, because a 404 does not prove the call never ran --
    and the relay re-attaches before the host's re-send is posted."""
    relay = _load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    transport = _FakeTransport()
    transport.fail_next_404_for_method = "tools/call"
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "brief"}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "brief"}},
    ]
    out = _run_pump(relay, frames, transport)
    call_reply = next(f for f in out if f.get("id") == 2)
    assert "error" in call_reply
    assert call_reply["error"]["code"] == -32000
    assert "retry" in call_reply["error"]["message"].lower()
    # Recovery nudged a tool re-list, the host's re-send reached the
    # re-attached daemon, and no handshake was ever posted upstream.
    assert any(f.get("method") == "notifications/tools/list_changed" for f in out)
    assert next(f for f in out if f.get("id") == 3)["result"] == {"echo": "tools/call"}
    assert transport.methods() == [
        "server/discover", "tools/call", "server/discover", "tools/call",
    ]


def test_pump_preflights_daemon_generation_change_before_tool_call(monkeypatch, tmp_path):
    """If the pidfile proves the daemon changed before a tools/call is sent,
    re-discover first so the call is posted exactly once to the new daemon."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    pid = home / "daemon.pid"
    pid.write_text(
        json.dumps(
            {
                "schema": 3,
                "pid": 1,
                "host": "127.0.0.1",
                "port": 7424,
                "started_at": 100.0,
                "runtime_fingerprint": "old",
                "tool_timeout_sec": 25.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    transport = _FakeTransport()

    def _transport(url, payload, *, timeout, explicit=None):
        method = payload.get("method")
        # The daemon is swapped while it answers the tools/list; the new
        # daemon republishes the pidfile before the host's next frame.
        if method == "tools/list":
            pid.write_text(
                json.dumps(
                    {
                        "schema": 3,
                        "pid": 2,
                        "host": "127.0.0.1",
                        "port": 7424,
                        "started_at": 200.0,
                        "runtime_fingerprint": "new",
                        "tool_timeout_sec": 25.0,
                    }
                ),
                encoding="utf-8",
            )
        return transport(url, payload, timeout=timeout)

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "brief"}},
    ]
    out = _run_pump(relay, frames, _transport, url="https://127.0.0.1:7424/mcp")

    call_reply = next(f for f in out if f.get("id") == 3)
    assert call_reply.get("result", {}).get("echo") == "tools/call"
    # Re-discovered BEFORE the call was posted, and posted exactly once.
    assert transport.methods() == [
        "server/discover", "tools/list", "server/discover", "tools/call",
    ]
    assert any(f.get("method") == "notifications/tools/list_changed" for f in out)


def test_pump_protocol_read_404_is_replayed_under_the_fresh_attachment(monkeypatch):
    """A bodyless 404 on a protocol read (tools/list) is replayed once after
    recovery re-attaches: the host gets the real result, not a fail-back,
    and a later read is posted plainly."""
    relay = _load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    transport = _FakeTransport()
    transport.fail_next_404_for_method = "tools/list"
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
    ]
    out = _run_pump(relay, frames, transport)
    assert next(f for f in out if f.get("id") == 2)["result"] == {"echo": "tools/list"}
    assert next(f for f in out if f.get("id") == 3)["result"] == {"echo": "tools/list"}
    assert transport.methods() == [
        "server/discover", "tools/list", "server/discover", "tools/list", "tools/list",
    ]


def _run_pump_with_recovery(
    relay,
    frames,
    transport,
    *,
    spawn_result,
    in_progress,
    daemon_alive=False,
):
    """Drive run_relay with a mocked transport + mocked spawn/update-lock/tcp so
    the daemon-absent recovery path is exercised without a real daemon.

    ``daemon_alive`` controls the tcp_alive probe the recovery path uses to
    distinguish "down" (spawn) from "slow but up" (skip spawn).
    """
    transport._endpoint_changed = relay._EndpointChanged
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    spawn_calls = {"n": 0}

    def _fake_spawn(host, port, timeout):
        spawn_calls["n"] += 1
        return spawn_result

    saved_post = relay._post_jsonrpc
    saved_spawn = relay.maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp, saved_identity = relay.tcp_alive, relay._local_daemon_identity
    relay._post_jsonrpc = transport
    relay.maybe_spawn_daemon = _fake_spawn
    relay._update_in_progress = lambda: in_progress
    relay.tcp_alive = relay._local_daemon_identity = lambda *a, **kw: daemon_alive
    try:
        relay.run_relay(
            in_stream,
            out_stream,
            url="http://x/mcp",
            host="127.0.0.1",
            port=7424,
            timeout=5.0,
            spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay.maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay.tcp_alive, relay._local_daemon_identity = saved_tcp, saved_identity
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    return out, spawn_calls["n"]


class _UnreachableTransport(_FakeTransport):
    """Raises a never_sent=False _DaemonUnreachable (timeout/reset -- the POST may
    already have applied) for non-protocol calls until ``heal`` is set."""

    def __init__(self):
        super().__init__()
        self.healed = False
        self.unreachable_for = "tools/call"

    def __call__(self, url, payload, *, timeout, explicit=None):
        method = payload.get("method")
        if not self.healed and method == self.unreachable_for:
            raise self._DaemonUnreachable("daemon unreachable (timeout/reset)")
        return super().__call__(url, payload, timeout=timeout)


class _RefusedTransport(_UnreachableTransport):
    """A REFUSED connection (never_sent=True): the daemon never received the POST,
    so the relay may safely REPLAY the triggering tools/call after recovery."""

    def __call__(self, url, payload, *, timeout, explicit=None):
        if not self.healed and payload.get("method") == self.unreachable_for:
            raise self._DaemonUnreachable("connection refused", never_sent=True)
        return _FakeTransport.__call__(self, url, payload, timeout=timeout)


def test_pump_unreachable_during_update_fails_back_without_spawning():
    """While `daecore update` holds the lock, a down daemon must NOT be spawned
    (the venv is mid-replacement); the call fails back and retries ride the
    window. This is the load-bearing guard of the non-venv design."""
    relay = _load_relay()
    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
    ]
    out, spawn_n = _run_pump_with_recovery(
        relay,
        frames,
        transport,
        spawn_result=True,
        in_progress=True,
    )
    assert spawn_n == 0, "must not spawn into a venv being replaced"
    reply = next(f for f in out if f.get("id") == 2)
    assert reply["error"]["code"] == -32000


def test_pump_unreachable_respawns_but_fails_back_tools_call_at_most_once():
    """A daemon absent from idle self-shutdown / crash (NOT an update) is
    respawned, but the triggering tools/call is NOT replayed into the fresh
    daemon -- it fails back with -32000 (at-most-once). This transport raises a
    never_sent=False unreachable (a timeout/reset, where the POST MAY have already
    applied), so replaying a non-idempotent tool could double-apply. (A
    connection-REFUSED unreachable is never_sent=True and IS replayed -- see
    test_pump_refused_tools_call_replays_exactly_once.) The host re-sends the
    call, which then succeeds against the now-live daemon -- proven here by the
    SECOND tools/call (id 3), which returns the real result."""
    relay = _load_relay()
    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport._endpoint_changed = relay._EndpointChanged
    spawn_calls = {"n": 0}

    def _heal_on_spawn(host, port, timeout):
        spawn_calls["n"] += 1
        transport.healed = True  # the freshly spawned daemon now answers
        return True

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {}},
    ]
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved_post = relay._post_jsonrpc
    saved_spawn = relay.maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay.tcp_alive
    relay._post_jsonrpc = transport
    relay.maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay.tcp_alive = lambda *a, **kw: False  # daemon down -> spawn
    try:
        relay.run_relay(
            in_stream,
            out_stream,
            url="http://x/mcp",
            host="127.0.0.1",
            port=7424,
            timeout=5.0,
            spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay.maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay.tcp_alive = saved_tcp
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert spawn_calls["n"] == 1, "a down (non-update) daemon must be respawned"
    reply2 = next(f for f in out if f.get("id") == 2)
    # At-most-once: the triggering tools/call FAILS BACK, never replayed.
    assert reply2.get("error", {}).get("code") == -32000, reply2
    # Service restored: the host's re-send (id 3) succeeds against the respawned
    # daemon -- executed exactly once, not double-applied.
    reply3 = next(f for f in out if f.get("id") == 3)
    assert "error" not in reply3, reply3
    assert reply3.get("result", {}).get("echo") == "tools/call"


def test_pump_unreachable_tool_call_but_daemon_alive_fails_back_no_replay():
    """The at-most-once safety the recovery path must hold: an alive-but-SLOW
    daemon (read-timeout, not down) tripping the unreachable path on a tools/call
    must fail back, never replay -- the original call may still be executing on
    the live daemon, so a replay could double-apply. (Post-HIGH#2 a respawned
    down daemon also fails back its triggering tools/call -- no tools/call is
    ever replayed in recovery.)"""
    relay = _load_relay()
    transport = _UnreachableTransport()  # unreachable_for defaults to "tools/call"
    transport._DaemonUnreachable = relay._DaemonUnreachable
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
    ]
    out, spawn_n = _run_pump_with_recovery(
        relay,
        frames,
        transport,
        spawn_result=True,
        in_progress=False,
        daemon_alive=True,  # alive but slow -> no spawn, must fail back
    )
    assert spawn_n == 0, "alive-but-slow daemon must not be respawned"
    reply = next(f for f in out if f.get("id") == 2)
    assert reply["error"]["code"] == -32000, "slow-case tools/call must fail back"


def test_is_connection_refused_only_for_refused():
    """Fix #1's safety hinge: ONLY a refused connection is 'never sent'. A timeout
    or reset must NOT be classified never_sent, or a maybe-applied write would be
    wrongly replayed."""
    import urllib.error

    relay = _load_relay()
    f = relay._is_connection_refused
    assert f(ConnectionRefusedError("refused")) is True
    assert f(urllib.error.URLError(ConnectionRefusedError("refused"))) is True
    assert f(TimeoutError("timed out")) is False
    assert f(ConnectionResetError("reset")) is False
    assert f(OSError("generic")) is False


def test_pump_refused_tools_call_replays_exactly_once():
    """Fix #1: a tools/call whose connection was REFUSED (never_sent=True -> the
    daemon never received the POST, the tool never ran) is REPLAYED exactly once
    against the respawned daemon and returns the real result, instead of failing
    back with retry-me. This is the cold-start / demand-shutdown case the host used
    to have to manually re-send."""
    relay = _load_relay()
    transport = _RefusedTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport._endpoint_changed = relay._EndpointChanged
    spawn_calls = {"n": 0}

    def _heal_on_spawn(host, port, timeout):
        spawn_calls["n"] += 1
        transport.healed = True  # the freshly spawned daemon now answers
        return True

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
    ]
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved = (
        relay._post_jsonrpc,
        relay.maybe_spawn_daemon,
        relay._update_in_progress,
        relay.tcp_alive,
    )
    relay._post_jsonrpc = transport
    relay.maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay.tcp_alive = lambda *a, **kw: False  # down -> spawn
    try:
        relay.run_relay(
            in_stream,
            out_stream,
            url="http://x/mcp",
            host="127.0.0.1",
            port=7424,
            timeout=5.0,
            spawn_timeout=1.0,
        )
    finally:
        (
            relay._post_jsonrpc,
            relay.maybe_spawn_daemon,
            relay._update_in_progress,
            relay.tcp_alive,
        ) = saved
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert spawn_calls["n"] == 1, "a down (refused) daemon must be respawned"
    reply2 = next(f for f in out if f.get("id") == 2)
    assert "error" not in reply2, f"refused tools/call must replay, not fail back: {reply2}"
    assert reply2.get("result", {}).get("echo") == "tools/call"


def test_pump_unreachable_protocol_read_recovers_after_spawn():
    """A protocol read against a down daemon respawns + retries in-band and the
    host gets the real result (not a fail-back)."""
    relay = _load_relay()
    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport.unreachable_for = "tools/list"

    # After the spawn, the transport must heal so the in-band retry succeeds.
    spawn_calls = {"n": 0}

    def _heal_on_spawn(host, port, timeout):
        spawn_calls["n"] += 1
        transport.healed = True
        return True

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    transport._endpoint_changed = relay._EndpointChanged
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved_post = relay._post_jsonrpc
    saved_spawn = relay.maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay.tcp_alive
    relay._post_jsonrpc = transport
    relay.maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay.tcp_alive = lambda *a, **kw: False  # daemon down -> spawn
    try:
        relay.run_relay(
            in_stream,
            out_stream,
            url="http://x/mcp",
            host="127.0.0.1",
            port=7424,
            timeout=5.0,
            spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay.maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay.tcp_alive = saved_tcp
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert spawn_calls["n"] == 1
    list_reply = next(f for f in out if f.get("id") == 2)
    assert list_reply.get("result", {}).get("echo") == "tools/list"


def test_recover_path_refreshes_read_timeout_after_respawn(monkeypatch, tmp_path):
    """The OTHER refresh site: a DOWN daemon (idle self-shutdown, not a 404) is
    respawned, and if the respawned daemon publishes a larger tool timeout the
    in-band retry must use it -- the recover path re-reads the pidfile too.

    Covers _recover_unreachable_daemon's _refresh_session_timeout wiring, which
    the explicit-timeout recovery tests above deliberately skip."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    pid = home / "daemon.pid"
    pid.write_text(
        json.dumps({"schema": 3, "pid": 1, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 25.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport._endpoint_changed = relay._EndpointChanged
    transport.unreachable_for = "tools/list"
    seen: list[tuple[str, float]] = []

    saved_post = relay._post_jsonrpc

    def _record(url, payload, *, timeout, explicit=None):
        seen.append((payload.get("method"), timeout))
        return transport(url, payload, timeout=timeout)

    def _heal_on_spawn(host, port, timeout):
        # The respawned daemon enforces a larger cap and republishes the pidfile.
        transport.healed = True
        pid.write_text(
            json.dumps({"schema": 3, "pid": 2, "host": "127.0.0.1", "port": 7424, "tool_timeout_sec": 120.0}),
            encoding="utf-8",
        )
        return True

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved_spawn = relay.maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay.tcp_alive
    relay._post_jsonrpc = _record
    relay.maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay.tcp_alive = lambda *a, **kw: False  # daemon down -> spawn path
    try:
        # timeout=None so the recover path re-resolves from the pidfile.
        relay.run_relay(
            in_stream,
            out_stream,
            url="http://x/mcp",
            host="127.0.0.1",
            port=7424,
            spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay.maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay.tcp_alive = saved_tcp

    buffer = relay._READ_TIMEOUT_BUFFER_SEC
    list_timeouts = [t for (m, t) in seen if m == "tools/list"]
    # First tools/list (pre-respawn) at 25+buffer; the in-band retry after the
    # respawn at the refreshed 120+buffer.
    assert list_timeouts[0] == pytest.approx(25.0 + buffer)
    assert list_timeouts[-1] == pytest.approx(120.0 + buffer)
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert next(f for f in out if f.get("id") == 2)["result"]["echo"] == "tools/list"


def test_pump_unreachable_but_daemon_alive_skips_spawn():
    """A read-timeout against an alive-but-SLOW daemon must NOT spawn a competing
    daemon (port-bind churn); it re-handshakes against the live daemon."""
    relay = _load_relay()
    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport.unreachable_for = "tools/list"
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    # daemon_alive=True -> the recovery path treats this as "slow, not down" and
    # must skip the spawn entirely.
    _out, spawn_n = _run_pump_with_recovery(
        relay,
        frames,
        transport,
        spawn_result=True,
        in_progress=False,
        daemon_alive=True,
    )
    assert spawn_n == 0, "alive-but-slow daemon must not be respawned"


class _AllUnreachableTransport(_FakeTransport):
    """Raises _DaemonUnreachable for EVERY call — the forward AND the recovery
    re-attach. Models an alive-but-slow daemon that dies before the recovery
    discover, so _reattach raises from inside the recovery path."""

    def __call__(self, url, payload, *, timeout, explicit=None):
        raise self._DaemonUnreachable("daemon died during recovery")


def test_pump_survives_reattach_failure_during_alive_but_slow_recovery():
    """REGRESSION (GAP-2): an alive-but-slow daemon that dies before the
    recovery discover makes _reattach raise from inside the recovery path.
    The relay must fail that frame back with retry-me and KEEP PUMPING —
    never let the raise escape the read loop and kill the host's MCP. Before
    the guard, the first frame's re-attach raise propagated out of the loop
    and the second frame was never processed."""
    relay = _load_relay()
    transport = _AllUnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
    ]
    out, spawn_n = _run_pump_with_recovery(
        relay,
        frames,
        transport,
        spawn_result=True,
        in_progress=False,
        daemon_alive=True,  # alive-but-slow -> the guarded reinit branch
    )
    assert spawn_n == 0, "alive daemon -> no spawn"
    # BOTH frames answered with retry-me => the pump survived the first
    # re-attach raise and went on to process the second frame.
    reply1 = next((f for f in out if f.get("id") == 1), None)
    reply2 = next((f for f in out if f.get("id") == 2), None)
    assert reply1 is not None and reply1["error"]["code"] == -32000
    assert reply2 is not None and reply2["error"]["code"] == -32000, (
        "second frame must be processed — the relay pump must not die on a "
        "recovery-path re-attach failure"
    )


# --------------------------------------------------------------------------- #
# Half-duplex is deliberate: a mid-call cancel is read AFTER the call, and the
# daemon does not honor cancellation anyway (documented constraint).
# --------------------------------------------------------------------------- #


def test_cancel_during_tool_call_is_dropped_after_the_call_completes():
    """A ``notifications/cancelled`` queued behind an in-flight ``tools/call`` is
    read only AFTER the call completes -- the relay is half-duplex -- and is
    then dropped: the protocol defines no client->server notifications over
    HTTP and the daemon has no cancellation handling.

    This pins the DELIBERATE constraint (not a latent full-duplex contract): the
    relay reads one stdin frame at a time, so a cancel buffered in the pipe is
    not acted on mid-call. If the daemon ever gains real cancellation, this
    test must flip to assert the cancel is seen mid-call."""
    relay = _load_relay()
    order: list[str] = []

    def _transport(url, payload, *, timeout, explicit=None):
        method = payload.get("method")
        order.append(method)
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}]

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "brief"}},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
    ]
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved = relay._post_jsonrpc
    relay._post_jsonrpc = _transport
    try:
        relay.run_relay(in_stream, out_stream, url="http://x/mcp", timeout=5.0)
    finally:
        relay._post_jsonrpc = saved

    # The tools/call was forwarded and answered; the cancel never reached the
    # daemon, and the call's answer proves it was not read mid-call.
    assert order == ["server/discover", "tools/call"]
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    call_reply = next(f for f in out if f.get("id") == 1)
    assert call_reply["result"]["echo"] == "tools/call"


# --------------------------------------------------------------------------- #
# Real-pipe Unicode round-trip (the test StringIO cannot exercise).
# --------------------------------------------------------------------------- #

# A piped subprocess on Windows defaults stdio to cp1252, so a Vietnamese
# payload would raise UnicodeEncodeError in the relay's stdout write unless
# main() reconfigures stdio to UTF-8. StringIO pump tests never touch that OS
# boundary; this drives the relay over REAL pipes against a stdlib mock daemon.
_REALPIPE_DRIVER = r"""
import importlib.util, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tests._helpers.daemon_tls import tls_context

spec = importlib.util.spec_from_file_location("relay_rp", r"%s")
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        if req.get("id") is None:
            self.send_response(202); self.send_header("Mcp-Session-Id", "s1"); self.end_headers(); return
        # Echo the params back as the result so we can assert byte-fidelity.
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": req.get("params", {})}
        body = ("event: message\ndata: " + json.dumps(resp) + "\n\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Mcp-Session-Id", "s1")
        self.end_headers()
        self.wfile.write(body)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
certificate, context = tls_context()
srv.socket = context.wrap_socket(srv.socket, server_side=True)
relay.endpoint_certificate = lambda host, port: certificate
threading.Thread(target=srv.serve_forever, daemon=True).start()
relay.run_relay(url="https://127.0.0.1:%%d/mcp" %% port, host="127.0.0.1", port=port, timeout=5.0)
"""


def test_relay_unicode_round_trip_over_real_pipes(tmp_path):
    """A Vietnamese payload must survive stdin->daemon->stdout byte-for-byte.

    Drives the relay's main()-equivalent stdio reconfig + pump over real OS
    pipes (cp1252 default on Windows) against a stdlib mock daemon. Without the
    UTF-8 reconfig in main() this raises UnicodeEncodeError and crashes."""
    vietnamese = "Tieng Viet: ca phe, dong, nguoi gui"  # ascii-safe label
    payload_text = "Tiếng Việt: cà phê đồng người gửi"
    driver = _REALPIPE_DRIVER % str(RELAY_FILE)
    # The driver runs run_relay (not main), so reconfigure stdio here in the
    # child exactly as main() does, to prove the reconfig is what saves it.
    driver = (
        "import sys\n"
        "for s in (sys.stdin, sys.stdout):\n"
        "    r = getattr(s, 'reconfigure', None)\n"
        "    r and r(encoding='utf-8', newline='\\n')\n" + driver
    )
    frames = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        + "\n"
        + json.dumps(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"text": payload_text}}
        )
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        input=frames.encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"relay crashed: {proc.stderr.decode('utf-8', 'replace')}"
    out_text = proc.stdout.decode("utf-8")
    lines = [json.loads(line) for line in out_text.splitlines() if line.strip()]
    echo = next(f for f in lines if f.get("id") == 2)
    assert echo["result"]["text"] == payload_text, (
        f"Unicode payload corrupted in transit; got {echo['result']['text']!r}"
    )
    assert vietnamese  # keep the ascii label referenced
