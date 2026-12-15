"""Service response parsing, startup commands and update ownership."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from tests._helpers.runtime_targets import make_runtime_target
from tests.relay._support import SRC
from tests.relay._support import load_relay as _load_relay

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# --------------------------------------------------------------------------- #
# SSE frame parsing.
# --------------------------------------------------------------------------- #


def test_parse_sse_single_event():
    from daecore.relay_support import http_transport as relay
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n\n'
    frames = relay.parse_response_body(body, 'text/event-stream')
    assert frames == [{"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}]


def test_parse_sse_multiple_events_all_forwarded():
    """A body with a notification BEFORE the result must yield BOTH frames --
    a first-`data:`-line shortcut would drop the second."""
    from daecore.relay_support import http_transport as relay
    body = (
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0","id":7,"result":{"done":true}}\n\n'
    )
    frames = relay.parse_response_body(body, 'text/event-stream')
    assert len(frames) == 2
    assert frames[0]["method"] == "notifications/message"
    assert frames[1]["id"] == 7


def test_parse_response_body_plain_json():
    """If an operator flips json_response=True daemon-side, a plain JSON body is
    a single frame."""
    from daecore.relay_support import http_transport as relay
    frames = relay.parse_response_body('{"jsonrpc":"2.0","id":3,"result":5}', "application/json")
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


def _update_owned_by(monkeypatch, tmp_path, pid):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    (home / "update.lock").write_text(json.dumps({"pid": pid, "state": "active"}), encoding="utf-8")
    return relay


@pytest.mark.skipif(os.name != "nt", reason="a Windows process object outlives its exit")
def test_an_update_whose_owner_exited_is_over_while_a_handle_keeps_its_pid(monkeypatch, tmp_path):
    owner = subprocess.Popen([sys.executable, "-c", "pass"])
    owner.wait(timeout=60)
    assert _update_owned_by(monkeypatch, tmp_path, owner.pid)._update_in_progress() is False


@pytest.mark.skipif(os.name != "nt", reason="the System process refuses inspection")
def test_an_update_whose_owner_cannot_be_inspected_stays_in_progress(monkeypatch, tmp_path):
    assert _update_owned_by(monkeypatch, tmp_path, 4)._update_in_progress() is True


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
