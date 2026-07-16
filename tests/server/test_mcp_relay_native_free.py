"""Native-free MCP relay: the load-bearing no-native-import guarantee + transport.

The relay must import ZERO ``daecore.*`` and ZERO venv-resident native
extension, or it silently re-locks a venv ``.pyd`` and defeats the Windows
update-sweep fix. The most important test here is a SUBPROCESS that imports ONLY
the relay module in a fresh interpreter and asserts no native extension under
the venv is loaded -- it MUST be a subprocess because the in-process pytest
runner already has ``daecore`` (and its native backend) imported, which would
mask a regression.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RELAY_FILE = SRC / "daecore" / "scripts" / "mcp_relay.py"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_relay():
    """Import the relay module by file path (no package import)."""
    spec = importlib.util.spec_from_file_location("daecore_mcp_relay_under_test", RELAY_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# THE critical test: native-free subprocess assertion.
# --------------------------------------------------------------------------- #

# Stdlib .pyd/.so/.dll live under the interpreter's own DLLs / lib dir, NOT the
# venv site-packages; only a SITE-PACKAGES native module is venv-lockable. The
# guard walks ALL loaded native extensions and flags any under site-packages,
# rather than a hardcoded name list (sqlcipher3/sqlite_vec/onnxruntime) -- that
# list would FALSE-PASS an `mcp` import, which pulls pydantic_core/rpds/
# watchfiles .pyds. It is the trap, not the safety net.
_NATIVE_PROBE = r"""
import importlib.util, sys

spec = importlib.util.spec_from_file_location("relay_probe", r"%s")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

offenders = []
daecore_mods = []
for name, m in list(sys.modules.items()):
    if name == "daecore" or name.startswith("daecore."):
        # the probe module itself was loaded under a non-daecore name, so any
        # real `daecore.*` key means the relay imported the package.
        daecore_mods.append(name)
    f = getattr(m, "__file__", None)
    if not f:
        continue
    low = f.lower()
    if low.endswith((".pyd", ".so", ".dll")) and "site-packages" in low.replace("\\", "/"):
        offenders.append((name, f))

print("DAECORE_MODS=" + ",".join(sorted(daecore_mods)))
print("NATIVE_OFFENDERS=" + ",".join(sorted(n for n, _ in offenders)))
"""


def test_relay_imports_no_native_extension_subprocess():
    """A fresh interpreter importing ONLY the relay loads no venv-resident
    native extension and no ``daecore.*`` module."""
    code = _NATIVE_PROBE % str(RELAY_FILE)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"probe failed: {proc.stderr}"
    out = proc.stdout
    daecore_line = next(line for line in out.splitlines() if line.startswith("DAECORE_MODS="))
    native_line = next(line for line in out.splitlines() if line.startswith("NATIVE_OFFENDERS="))
    daecore_mods = daecore_line.split("=", 1)[1].strip()
    native = native_line.split("=", 1)[1].strip()
    assert daecore_mods == "", f"relay imported daecore modules: {daecore_mods}"
    assert native == "", f"relay loaded venv-native extensions: {native}"


def test_relay_module_source_has_no_daecore_or_thirdparty_import():
    """Static guard: NO actual import statement (anywhere -- module or function
    scope) targets ``daecore`` or a known native-bearing third party.

    Parses the AST so prose mentioning ``from daecore`` in the module docstring
    (which deliberately warns against adding such an import) is not a false hit.
    """
    import ast

    forbidden_roots = {"daecore", "mcp", "anyio", "pydantic", "pydantic_core",
                       "rpds", "watchfiles", "sqlcipher3", "sqlite_vec", "onnxruntime"}
    tree = ast.parse(RELAY_FILE.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_roots:
                    offenders.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in forbidden_roots:
                offenders.append(f"from {node.module} import ...")
    assert not offenders, f"relay imports forbidden native-bearing modules: {offenders}"


def test_relay_user_disabled_exits_before_probe_or_proxy(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(relay, "_force_utf8_stdio", lambda: None)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: pytest.fail("disabled relay must not probe or proxy"),
    )

    with pytest.raises(SystemExit) as exc:
        relay.main()

    assert exc.value.code == 0


def test_relay_project_disabled_exits_before_probe_or_proxy(
    monkeypatch,
    tmp_path,
):
    project = tmp_path / "project"
    (project / ".daecore").mkdir(parents=True)
    (project / ".daecore" / "disabled").write_text("{}", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    relay = _load_relay()
    monkeypatch.setattr(relay, "_force_utf8_stdio", lambda: None)
    monkeypatch.setattr(
        relay,
        "_resolve_daemon_url",
        lambda: pytest.fail("disabled relay must not probe or proxy"),
    )

    with pytest.raises(SystemExit) as exc:
        relay.main()

    assert exc.value.code == 0


def test_relay_disabled_never_spawns(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_command",
        lambda: pytest.fail("disabled relay must not resolve a spawn command"),
    )

    assert relay._maybe_spawn_daemon("127.0.0.1", 7424, 0.1) is False


def test_relay_disabled_recovery_fails_back_without_probe(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        relay,
        "_tcp_alive",
        lambda *_args, **_kwargs: pytest.fail("disabled recovery must not probe"),
    )
    state = relay._RelayState()
    frame = {"jsonrpc": "2.0", "id": 17, "method": "tools/list"}
    state.observe_downstream(frame)
    out = io.StringIO()

    relay._recover_unreachable_daemon(
        "http://127.0.0.1:7424/mcp",
        "127.0.0.1",
        7424,
        frame,
        state,
        {"id": None, "timeout": 1.0},
        out,
        0.1,
    )

    response = json.loads(out.getvalue())
    assert response["id"] == 17
    assert response["error"]["code"] == -32000
    assert 17 not in state.pending


# --------------------------------------------------------------------------- #
# Protocol-version lock-step with the daemon-side constant.
# --------------------------------------------------------------------------- #

def test_relay_protocol_version_matches_identity():
    """The hardcoded relay protocol version must equal the daemon-side constant;
    importing identity here is fine (this in-process test already has daecore)."""
    from daecore.daemon.identity import RELAY_PROTOCOL_VERSION as canonical

    relay = _load_relay()
    assert relay.RELAY_PROTOCOL_VERSION == canonical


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
    the daecore-client.js first-`data:`-line shortcut would drop the second."""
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
        json.dumps({"pid": 123, "host": "127.0.0.1", "port": 9999}), encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    url, host, port, explicit = relay._resolve_daemon_url()
    assert url == "http://127.0.0.1:9999/mcp"
    assert (host, port, explicit) == ("127.0.0.1", 9999, False)


def test_resolve_daemon_url_explicit_override(monkeypatch):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_DAEMON_URL", "http://127.0.0.1:8888")
    url, host, port, explicit = relay._resolve_daemon_url()
    assert url == "http://127.0.0.1:8888/mcp"  # /mcp appended to bare root
    assert explicit is True


def test_resolve_daemon_url_defaults(monkeypatch, tmp_path):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
    url, host, port, explicit = relay._resolve_daemon_url()
    assert (host, port, explicit) == ("127.0.0.1", 7424, False)


def test_daecore_serve_command_prefers_env_cli(monkeypatch, tmp_path):
    relay = _load_relay()
    cli = tmp_path / "daecore.exe"
    cli.write_text("", encoding="utf-8")
    monkeypatch.setenv("DAECORE_CLI", str(cli))
    assert relay._daecore_serve_command() == [str(cli)]


def test_daecore_serve_command_falls_back_to_pidfile_python(monkeypatch, tmp_path):
    """Without DAECORE_CLI, spawn via the pidfile's recorded venv interpreter +
    `-m daecore.cli` (the python_executable field the daemon actually writes)."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    py = tmp_path / "venv-python.exe"
    py.write_text("", encoding="utf-8")
    (home / "daemon.pid").write_text(
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "python_executable": str(py)}),
        encoding="utf-8",
    )
    monkeypatch.delenv("DAECORE_CLI", raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    assert relay._daecore_serve_command() == [str(py), "-m", "daecore.cli"]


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
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "tool_timeout_sec": 120.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "25")
    assert relay._resolve_tool_timeout() == 120.0


def test_resolve_tool_timeout_falls_back_to_env(monkeypatch, tmp_path):
    """Before any daemon writes a pidfile (cold start), the env is the fallback
    -- it mirrors the daemon's own highest-precedence input."""
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "90")
    assert relay._resolve_tool_timeout() == 90.0


def test_resolve_tool_timeout_default_when_unset(monkeypatch, tmp_path):
    relay = _load_relay()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty"))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)
    assert relay._resolve_tool_timeout() == relay._DEFAULT_TOOL_TIMEOUT_SEC


def test_resolve_tool_timeout_ignores_corrupt_pidfile_field(monkeypatch, tmp_path):
    """A non-numeric pidfile value falls through to env, never crashes."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_text(
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "tool_timeout_sec": "not-a-number"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "42")
    assert relay._resolve_tool_timeout() == 42.0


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
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "tool_timeout_sec": 120.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", "25")

    seen_timeouts: list[float] = []

    def _capture(url, payload, *, session_id, timeout):
        seen_timeouts.append(timeout)
        if payload.get("id") is None:
            return [], session_id
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {}}], session_id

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
    assert seen_timeouts[0] == pytest.approx(
        120.0 + relay._READ_TIMEOUT_BUFFER_SEC
    ), "read timeout must be the daemon's effective tool timeout + buffer"


def test_read_timeout_refreshes_across_daemon_swap(monkeypatch, tmp_path):
    """The relay survives ``daecore update``; if the swapped daemon enforces a
    LARGER tool timeout (operator raised mcp.tool_timeout_sec in the same
    update), the surviving relay must re-read the pidfile and size its read
    timeout to the NEW value -- not keep its startup-cached one.

    Without the reconnect-path re-read, a long-but-alive tool on the new daemon
    would trip the relay at the old (smaller) timeout: the Finding-1 divergence
    re-surfacing across exactly the swap the relay is built to span."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    pid = home / "daemon.pid"
    pid.write_text(
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "tool_timeout_sec": 25.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    seen: list[tuple[str, float]] = []
    fired_404 = {"done": False}

    def _transport(url, payload, *, session_id, timeout):
        method = payload.get("method")
        seen.append((method, timeout))
        # First tools/list 404s once (stale session = the daemon was swapped);
        # at that instant the new daemon has rewritten the pidfile to 120s.
        if method == "tools/list" and not fired_404["done"]:
            fired_404["done"] = True
            pid.write_text(
                json.dumps({"pid": 2, "host": "127.0.0.1", "port": 7424,
                            "tool_timeout_sec": 120.0}),
                encoding="utf-8",
            )
            raise relay._SessionTerminated()
        if method == "initialize":
            return [{"jsonrpc": "2.0", "id": payload["id"],
                     "result": {"protocolVersion": "2025-06-18"}}], "sess-new"
        if payload.get("id") is None:
            return [], session_id
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}], session_id

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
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
    # The FIRST tools/list used the pre-swap timeout (25 + buffer).
    first_list = next(t for (m, t) in seen if m == "tools/list")
    assert first_list == pytest.approx(25.0 + buffer)
    # The in-band RETRY (the second tools/list, after the 404 reconnect) used the
    # refreshed post-swap timeout (120 + buffer).
    list_timeouts = [t for (m, t) in seen if m == "tools/list"]
    assert len(list_timeouts) == 2, "expected an in-band retry after the swap 404"
    assert list_timeouts[1] == pytest.approx(120.0 + buffer)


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
    monkeypatch.setattr(
        relay,
        "_update_lock_pid_is_alive",
        lambda _pid: True,
        raising=False,
    )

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
    monkeypatch.setattr(
        relay,
        "_update_lock_pid_is_alive",
        lambda _pid: False,
        raising=False,
    )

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
    assert state.initialized_notification == notif


# --------------------------------------------------------------------------- #
# End-to-end pump against a monkeypatched transport (no real daemon).
# --------------------------------------------------------------------------- #

class _FakeTransport:
    """Records POSTs and returns scripted responses; can inject a 404 once to
    exercise the stale-session reconnect path."""

    def __init__(self):
        self.calls = []
        self.session_counter = 0
        self.fail_next_404_for_method = None

    def __call__(self, url, payload, *, session_id, timeout):
        self.calls.append((payload, session_id))
        method = payload.get("method")
        if method == self.fail_next_404_for_method:
            self.fail_next_404_for_method = None
            raise self._terminated()
        if method == "initialize":
            self.session_counter += 1
            sid = f"sess-{self.session_counter}"
            return [{"jsonrpc": "2.0", "id": payload["id"],
                     "result": {"protocolVersion": "2025-06-18"}}], sid
        if method == "notifications/initialized":
            return [], session_id
        if payload.get("id") is None:
            return [], session_id  # other notifications
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}], session_id

    # set by the test to the relay's _SessionTerminated class
    _terminated = None


def _run_pump(relay, frames, transport, *, url="http://x/mcp"):
    transport._terminated = relay._SessionTerminated
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    monkey = relay._post_jsonrpc
    relay._post_jsonrpc = transport
    try:
        relay.run_relay(in_stream, out_stream, url=url, timeout=5.0)
    finally:
        relay._post_jsonrpc = monkey
    out_lines = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    return out_lines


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


def test_pump_tool_call_404_fails_back_with_retry_me():
    """A stale-session 404 on a tools/call re-initializes (new session) and fails
    the call back to the host with the retry-me error -- never a silent stall or
    a blind replay."""
    relay = _load_relay()
    transport = _FakeTransport()
    transport.fail_next_404_for_method = "tools/call"
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "brief"}},
    ]
    out = _run_pump(relay, frames, transport)
    # The tools/call (id=2) must come back as a retry-me error, and a
    # list_changed nudge must have been emitted after the reconnect.
    call_reply = next(f for f in out if f.get("id") == 2)
    assert "error" in call_reply
    assert call_reply["error"]["code"] == -32000
    assert "retry" in call_reply["error"]["message"].lower()
    assert any(f.get("method") == "notifications/tools/list_changed" for f in out)
    # A SECOND initialize happened (re-handshake under a fresh session).
    init_calls = [c for c in transport.calls if c[0].get("method") == "initialize"]
    assert len(init_calls) == 2


def test_pump_preflights_daemon_generation_change_before_tool_call(monkeypatch, tmp_path):
    """If the pidfile proves the daemon changed before a tools/call is sent,
    re-handshake first so the call reaches the fresh session exactly once."""
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    pid = home / "daemon.pid"
    pid.write_text(
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "started_at": 100.0, "runtime_fingerprint": "old",
                    "tool_timeout_sec": 25.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    transport = _FakeTransport()

    def _transport(url, payload, *, session_id, timeout):
        method = payload.get("method")
        if method == "notifications/initialized" and session_id == "sess-1":
            pid.write_text(
                json.dumps({"pid": 2, "host": "127.0.0.1", "port": 7424,
                            "started_at": 200.0, "runtime_fingerprint": "new",
                            "tool_timeout_sec": 25.0}),
                encoding="utf-8",
            )
        if method == "tools/call" and session_id == "sess-1":
            raise relay._SessionTerminated()
        return transport(url, payload, session_id=session_id, timeout=timeout)

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "brief"}},
    ]
    out = _run_pump(relay, frames, _transport, url="http://127.0.0.1:7424/mcp")

    call_reply = next(f for f in out if f.get("id") == 2)
    assert call_reply.get("result", {}).get("echo") == "tools/call"
    tool_calls = [c for c in transport.calls if c[0].get("method") == "tools/call"]
    assert [session_id for _payload, session_id in tool_calls] == ["sess-2"]
    assert any(f.get("method") == "notifications/tools/list_changed" for f in out)


def test_pump_protocol_read_404_replays_under_fresh_session():
    """A stale-session 404 on a protocol read (tools/list) is retried once under
    the fresh session and the host gets the real result, not a fail-back."""
    relay = _load_relay()
    transport = _FakeTransport()
    transport.fail_next_404_for_method = "tools/list"
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    out = _run_pump(relay, frames, transport)
    list_reply = next(f for f in out if f.get("id") == 2)
    assert list_reply.get("result", {}).get("echo") == "tools/list"


def _run_pump_with_recovery(
    relay, frames, transport, *, spawn_result, in_progress, daemon_alive=False,
):
    """Drive run_relay with a mocked transport + mocked spawn/update-lock/tcp so
    the daemon-absent recovery path is exercised without a real daemon.

    ``daemon_alive`` controls the _tcp_alive probe the recovery path uses to
    distinguish "down" (spawn) from "slow but up" (skip spawn).
    """
    transport._terminated = relay._SessionTerminated
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    spawn_calls = {"n": 0}

    def _fake_spawn(host, port, timeout):
        spawn_calls["n"] += 1
        return spawn_result

    saved_post = relay._post_jsonrpc
    saved_spawn = relay._maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay._tcp_alive
    relay._post_jsonrpc = transport
    relay._maybe_spawn_daemon = _fake_spawn
    relay._update_in_progress = lambda: in_progress
    relay._tcp_alive = lambda *a, **kw: daemon_alive
    try:
        relay.run_relay(
            in_stream, out_stream, url="http://x/mcp", host="127.0.0.1",
            port=7424, timeout=5.0, spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay._maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay._tcp_alive = saved_tcp
    out = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    return out, spawn_calls["n"]


class _UnreachableTransport(_FakeTransport):
    """Raises a never_sent=False _DaemonUnreachable (timeout/reset -- the POST may
    already have applied) for non-protocol calls until ``heal`` is set."""

    def __init__(self):
        super().__init__()
        self.healed = False
        self.unreachable_for = "tools/call"

    def __call__(self, url, payload, *, session_id, timeout):
        method = payload.get("method")
        if not self.healed and method == self.unreachable_for:
            raise self._DaemonUnreachable("daemon unreachable (timeout/reset)")
        return super().__call__(url, payload, session_id=session_id, timeout=timeout)


class _RefusedTransport(_UnreachableTransport):
    """A REFUSED connection (never_sent=True): the daemon never received the POST,
    so the relay may safely REPLAY the triggering tools/call after recovery."""

    def __call__(self, url, payload, *, session_id, timeout):
        if not self.healed and payload.get("method") == self.unreachable_for:
            raise self._DaemonUnreachable("connection refused", never_sent=True)
        return _FakeTransport.__call__(self, url, payload, session_id=session_id, timeout=timeout)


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
        relay, frames, transport, spawn_result=True, in_progress=True,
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
    transport._terminated = relay._SessionTerminated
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
    saved_spawn = relay._maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay._tcp_alive
    relay._post_jsonrpc = transport
    relay._maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay._tcp_alive = lambda *a, **kw: False  # daemon down -> spawn
    try:
        relay.run_relay(
            in_stream, out_stream, url="http://x/mcp", host="127.0.0.1",
            port=7424, timeout=5.0, spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay._maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay._tcp_alive = saved_tcp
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
        relay, frames, transport, spawn_result=True, in_progress=False,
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
    back with retry-me. This is the cold-start / idle-shutdown case the host used
    to have to manually re-send."""
    relay = _load_relay()
    transport = _RefusedTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport._terminated = relay._SessionTerminated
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
    saved = (relay._post_jsonrpc, relay._maybe_spawn_daemon,
             relay._update_in_progress, relay._tcp_alive)
    relay._post_jsonrpc = transport
    relay._maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay._tcp_alive = lambda *a, **kw: False  # down -> spawn
    try:
        relay.run_relay(
            in_stream, out_stream, url="http://x/mcp", host="127.0.0.1",
            port=7424, timeout=5.0, spawn_timeout=1.0,
        )
    finally:
        (relay._post_jsonrpc, relay._maybe_spawn_daemon,
         relay._update_in_progress, relay._tcp_alive) = saved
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
    transport._terminated = relay._SessionTerminated
    in_stream = io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    out_stream = io.StringIO()
    saved_post = relay._post_jsonrpc
    saved_spawn = relay._maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay._tcp_alive
    relay._post_jsonrpc = transport
    relay._maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay._tcp_alive = lambda *a, **kw: False  # daemon down -> spawn
    try:
        relay.run_relay(
            in_stream, out_stream, url="http://x/mcp", host="127.0.0.1",
            port=7424, timeout=5.0, spawn_timeout=1.0,
        )
    finally:
        relay._post_jsonrpc = saved_post
        relay._maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay._tcp_alive = saved_tcp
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
        json.dumps({"pid": 1, "host": "127.0.0.1", "port": 7424,
                    "tool_timeout_sec": 25.0}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_MCP_TOOL_TIMEOUT_SEC", raising=False)

    transport = _UnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    transport._terminated = relay._SessionTerminated
    transport.unreachable_for = "tools/list"
    seen: list[tuple[str, float]] = []

    saved_post = relay._post_jsonrpc

    def _record(url, payload, *, session_id, timeout):
        seen.append((payload.get("method"), timeout))
        return transport(url, payload, session_id=session_id, timeout=timeout)

    def _heal_on_spawn(host, port, timeout):
        # The respawned daemon enforces a larger cap and republishes the pidfile.
        transport.healed = True
        pid.write_text(
            json.dumps({"pid": 2, "host": "127.0.0.1", "port": 7424,
                        "tool_timeout_sec": 120.0}),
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
    saved_spawn = relay._maybe_spawn_daemon
    saved_update = relay._update_in_progress
    saved_tcp = relay._tcp_alive
    relay._post_jsonrpc = _record
    relay._maybe_spawn_daemon = _heal_on_spawn
    relay._update_in_progress = lambda: False
    relay._tcp_alive = lambda *a, **kw: False  # daemon down -> spawn path
    try:
        # timeout=None so the recover path re-resolves from the pidfile.
        relay.run_relay(in_stream, out_stream, url="http://x/mcp", host="127.0.0.1",
                        port=7424, spawn_timeout=1.0)
    finally:
        relay._post_jsonrpc = saved_post
        relay._maybe_spawn_daemon = saved_spawn
        relay._update_in_progress = saved_update
        relay._tcp_alive = saved_tcp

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
        relay, frames, transport, spawn_result=True, in_progress=False,
        daemon_alive=True,
    )
    assert spawn_n == 0, "alive-but-slow daemon must not be respawned"


class _AllUnreachableTransport(_FakeTransport):
    """Raises _DaemonUnreachable for EVERY call — the forward AND the recovery
    reinitialize. Models an alive-but-slow daemon that dies in the
    probe->reinit window, so _reinitialize raises from inside the recovery
    path."""

    def __call__(self, url, payload, *, session_id, timeout):
        raise self._DaemonUnreachable("daemon died during recovery")


def test_pump_survives_reinit_failure_during_alive_but_slow_recovery():
    """REGRESSION (GAP-2): an alive-but-slow daemon that dies in the
    probe->reinit window makes _reinitialize raise from inside the recovery
    path. The relay must fail that frame back with retry-me and KEEP PUMPING —
    never let the raise escape the read loop and kill the host's MCP. Before the
    guard, the first frame's reinit raise propagated out of the loop and the
    second frame was never processed."""
    relay = _load_relay()
    transport = _AllUnreachableTransport()
    transport._DaemonUnreachable = relay._DaemonUnreachable
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}},
    ]
    out, spawn_n = _run_pump_with_recovery(
        relay, frames, transport, spawn_result=True, in_progress=False,
        daemon_alive=True,  # alive-but-slow -> the guarded reinit branch
    )
    assert spawn_n == 0, "alive daemon -> no spawn"
    # BOTH frames answered with retry-me => the pump survived the first reinit
    # raise and went on to process the second frame.
    reply1 = next((f for f in out if f.get("id") == 1), None)
    reply2 = next((f for f in out if f.get("id") == 2), None)
    assert reply1 is not None and reply1["error"]["code"] == -32000
    assert reply2 is not None and reply2["error"]["code"] == -32000, (
        "second frame must be processed — the relay pump must not die on a "
        "recovery-path reinit failure"
    )


# --------------------------------------------------------------------------- #
# Half-duplex is deliberate: a mid-call cancel is observed AFTER the call, and
# the daemon does not honor cancellation anyway (documented constraint).
# --------------------------------------------------------------------------- #

def test_cancel_during_tool_call_is_processed_after_the_call_completes():
    """A ``notifications/cancelled`` queued behind an in-flight ``tools/call`` is
    forwarded only AFTER the call completes -- the relay is half-duplex.

    This pins the DELIBERATE constraint (not a latent full-duplex contract): the
    relay reads one stdin frame at a time, so a cancel buffered in the pipe is
    not acted on mid-call. It is functionally harmless because the daemon does
    not honor cancellation (synchronous worker-thread tools); the cancel is a
    no-op the relay simply forwards in order. If the daemon ever gains real
    cancellation, this test must flip to assert the cancel is seen mid-call."""
    relay = _load_relay()
    order: list[str] = []

    def _transport(url, payload, *, session_id, timeout):
        method = payload.get("method")
        order.append(method)
        if payload.get("id") is None:
            return [], session_id  # notification: 202, no body
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"echo": method}}], session_id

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

    # The tools/call was forwarded and answered BEFORE the cancel was forwarded:
    # strict ordering proves the relay did not read the cancel mid-call.
    assert order == ["tools/call", "notifications/cancelled"]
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
_REALPIPE_DRIVER = r'''
import importlib.util, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
threading.Thread(target=srv.serve_forever, daemon=True).start()
relay.run_relay(url="http://127.0.0.1:%%d/mcp" %% port, host="127.0.0.1", port=port, timeout=5.0)
'''


def test_relay_unicode_round_trip_over_real_pipes(tmp_path):
    """A Vietnamese payload must survive stdin->daemon->stdout byte-for-byte.

    Drives the relay's main()-equivalent stdio reconfig + pump over real OS
    pipes (cp1252 default on Windows) against a stdlib mock daemon. Without the
    UTF-8 reconfig in main() this raises UnicodeEncodeError and crashes."""
    vietnamese = "Tieng Viet: ca phe, dong, nguoi gui"  # ascii-safe label
    payload_text = "Tiếng Việt: cà phê đồng người gửi"
    driver = (_REALPIPE_DRIVER % str(RELAY_FILE))
    # The driver runs run_relay (not main), so reconfigure stdio here in the
    # child exactly as main() does, to prove the reconfig is what saves it.
    driver = (
        "import sys\n"
        "for s in (sys.stdin, sys.stdout):\n"
        "    r = getattr(s, 'reconfigure', None)\n"
        "    r and r(encoding='utf-8', newline='\\n')\n"
        + driver
    )
    frames = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"text": payload_text}}) + "\n"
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
