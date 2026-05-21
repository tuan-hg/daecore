"""Tests for the `_check_singleton` daemon startup guard (Item 3)."""
from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path

import pytest


def _load_cli(monkeypatch, tmp_path):
    """Import cli module with DAECORE_HOME pointing at a temp directory."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    import importlib
    import daecore.cli as cli
    importlib.reload(cli)
    return cli


def _bind_free_port() -> tuple[socket.socket, int]:
    """Bind an ephemeral TCP port and return (socket, port). Caller owns the socket."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    return srv, srv.getsockname()[1]


def test_singleton_returns_0_when_alive_daemon_matches(monkeypatch, tmp_path):
    """When pidfile points at a live TCP socket with matching env, return 0."""
    import daecore.cli as cli

    srv, port = _bind_free_port()
    try:
        pidfile = tmp_path / "daemon.pid"
        pidfile.write_text(json.dumps({
            "pid": 99999999,          # not checked when TCP alive in this path
            "host": "127.0.0.1",
            "port": port,
            "python_executable": sys.executable,
            "config": None,
        }), encoding="utf-8")

        # Patch process-alive check so the PID probe succeeds
        import os as _os
        real_kill = getattr(_os, "kill", None)

        monkeypatch.setattr("daecore.cli.sys", sys)

        # Provide a fake pid that appears alive by patching _check_singleton
        # internals via monkeypatching os.kill / ctypes only on POSIX.
        # On Windows the handle path is used; skip PID liveness by writing
        # an actual alive PID.
        import os
        alive_pid = os.getpid()
        pidfile.write_text(json.dumps({
            "pid": alive_pid,
            "host": "127.0.0.1",
            "port": port,
            "python_executable": sys.executable,
            "config": None,
        }), encoding="utf-8")

        captured = []
        monkeypatch.setattr("builtins.print", lambda *a, **kw: captured.append(" ".join(str(x) for x in a)))

        result = cli._check_singleton("127.0.0.1", port, pidfile)

        assert result == 0, f"expected 0, got {result!r}"
        assert any("already running" in line for line in captured), (
            f"expected 'already running' in output, got: {captured}"
        )
    finally:
        srv.close()


def test_singleton_clears_stale_pidfile(tmp_path):
    """When pidfile references a dead PID, return None (continue with clean start)."""
    import daecore.cli as cli

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(json.dumps({
        "pid": 99999999,   # no such process
        "host": "127.0.0.1",
        "port": 7424,
        "python_executable": sys.executable,
        "config": None,
    }), encoding="utf-8")

    result = cli._check_singleton("127.0.0.1", 7424, pidfile)

    assert result is None, f"expected None for stale pidfile, got {result!r}"


def test_singleton_refuses_on_env_mismatch(tmp_path, capsys):
    """When pidfile references a different interpreter, return 2."""
    import daecore.cli as cli
    import os

    alive_pid = os.getpid()
    fake_python = tmp_path / "other-env" / "python.exe"
    fake_python.parent.mkdir()
    fake_python.write_text("")

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(json.dumps({
        "pid": alive_pid,
        "host": "127.0.0.1",
        "port": 7424,
        "python_executable": str(fake_python),
        "config": None,
    }), encoding="utf-8")

    result = cli._check_singleton("127.0.0.1", 7424, pidfile)

    assert result == 2, f"expected 2 for env mismatch, got {result!r}"
    captured = capsys.readouterr()
    assert "refusing to start" in captured.err or "different interpreter" in captured.err
