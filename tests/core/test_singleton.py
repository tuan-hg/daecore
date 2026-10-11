"""Tests for the `_check_singleton` daemon startup guard (Item 3)."""
from __future__ import annotations

import json
import socket
import sys


def _bind_free_port() -> tuple[socket.socket, int]:
    """Bind an ephemeral TCP port and return (socket, port). Caller owns the socket."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    return srv, srv.getsockname()[1]


def test_singleton_refuses_tcp_only_listener_even_when_pidfile_matches(
    monkeypatch, tmp_path, capsys,
):
    """A live socket is not daemon identity without the Daecore health PID."""
    from daecore.cli.commands.daemon.serve import _check_singleton

    srv, port = _bind_free_port()
    try:
        pidfile = tmp_path / "daemon.pid"
        monkeypatch.setattr("daecore.cli.commands.daemon.sys", sys)

        import os
        alive_pid = os.getpid()
        pidfile.write_text(json.dumps({
            "schema": 2,
            "state": "running",
            "pid": alive_pid,
            "host": "127.0.0.1",
            "port": port,
            "python_executable": sys.executable,
            "config": None,
        }), encoding="utf-8")

        result = _check_singleton("127.0.0.1", port, pidfile)

        assert result == 2, f"expected ownership refusal, got {result!r}"
        captured = capsys.readouterr()
        assert "do not prove one process" in captured.err
    finally:
        srv.close()


def test_singleton_clears_stale_pidfile(tmp_path):
    """When pidfile references a dead PID, return None (continue with clean start)."""
    from daecore.cli.commands.daemon.serve import _check_singleton

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(json.dumps({
        "schema": 2,
        "state": "running",
        "pid": 99999999,   # no such process
        "host": "127.0.0.1",
        "port": 7424,
        "python_executable": sys.executable,
        "config": None,
    }), encoding="utf-8")

    result = _check_singleton("127.0.0.1", 7424, pidfile)

    assert result is None, f"expected None for stale pidfile, got {result!r}"


def test_singleton_refuses_on_env_mismatch(tmp_path, capsys):
    """When pidfile references a different interpreter, return 2."""
    import os

    from daecore.cli.commands.daemon.serve import _check_singleton

    alive_pid = os.getpid()
    fake_python = tmp_path / "other-env" / "python.exe"
    fake_python.parent.mkdir()
    fake_python.write_text("")

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(json.dumps({
        "schema": 2,
        "state": "running",
        "pid": alive_pid,
        "host": "127.0.0.1",
        "port": 7424,
        "python_executable": str(fake_python),
        "config": None,
    }), encoding="utf-8")

    result = _check_singleton("127.0.0.1", 7424, pidfile)

    assert result == 2, f"expected 2 for env mismatch, got {result!r}"
    captured = capsys.readouterr()
    assert "refusing to start" in captured.err or "different interpreter" in captured.err


def test_singleton_treats_a_pre_schema_pidfile_as_no_record(tmp_path):
    """A pidfile from a daemon older than the versioned contract is not read.

    Its endpoint and interpreter are never adopted, so the guard proceeds as
    if the file were absent; `daemon.lock`, which that daemon holds for its
    lifetime, is what refuses a second daemon on the same home.
    """
    import os

    from daecore.cli.commands.daemon.serve import _check_singleton

    srv, port = _bind_free_port()
    try:
        pidfile = tmp_path / "daemon.pid"
        pidfile.write_text(json.dumps({
            "pid": os.getpid(),
            "host": "127.0.0.1",
            "port": port,
            "python_executable": sys.executable,
            "config": None,
        }), encoding="utf-8")

        assert _check_singleton("127.0.0.1", port, pidfile) is None
    finally:
        srv.close()
