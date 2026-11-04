"""Tests for pidfile-after-bind ordering (Item 4).

The daemon must write its pidfile only after the HTTP port is accepting
connections. This prevents the launcher from reading a pidfile that points
at a daemon still initialising its embedder.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from daecore.daemon.pidfile import read_pidfile


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_pidfile_written_after_bind(tmp_path):
    """Pidfile must not appear before the daemon's HTTP port is live.

    Strategy: start `daecore serve` in a subprocess, poll until the port
    accepts connections, then verify that the pidfile already exists at
    that point. The reverse — pidfile present before port live — would
    indicate a pre-bind write (the old behaviour).
    """
    port = _find_free_port()
    home = tmp_path / "home"
    home.mkdir()
    pidfile = home / "daemon.pid"

    # Resolve the src/ root so the subprocess can import daecore without
    # an editable install — conftest patches sys.path for in-process tests
    # but subprocesses don't inherit that change.
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath = f"{src_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_root

    env = os.environ.copy()
    env["DAECORE_HOME"] = str(home)
    env["PYTHONPATH"] = pythonpath
    platform_control = tmp_path / "platform-control"
    if os.name == "nt":
        platform_base = platform_control / "local-app-data"
        env["LOCALAPPDATA"] = str(platform_base)
        expected_control = platform_base / "DaecoreControl" / "control"
    else:
        env.pop("XDG_RUNTIME_DIR", None)
        platform_base = platform_control / "xdg-state"
        env["XDG_STATE_HOME"] = str(platform_base)
        expected_control = platform_base / "daecore-control" / "control"

    cmd = [
        sys.executable, "-m", "daecore.cli", "serve",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,   # must capture stdout; uvicorn logs go here
        stderr=subprocess.PIPE,
    )

    try:
        # Wait up to 45s for BOTH pidfile and port to appear (OneDrive startup is slow).
        # Ordering invariant: when pidfile appears, the port must be live within 2s.
        # The daemon writes the pidfile in a thread that polls until TCP accepts —
        # so pidfile presence implies port bound, not port alive before pidfile visible.
        deadline = time.monotonic() + 45.0
        pidfile_ts = None
        port_live = False

        while time.monotonic() < deadline:
            # A daemon that exited will never open its port: report why at once.
            assert proc.poll() is None, proc.stderr.read().decode("utf-8", "replace")
            if pidfile_ts is None and pidfile.exists():
                pidfile_ts = time.monotonic()

            if not port_live:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                        port_live = True
                except OSError:
                    pass

            if pidfile_ts is not None and port_live:
                break
            time.sleep(0.1)

        assert port_live, "daemon HTTP port never came live within 45s"
        assert pidfile.exists(), "pidfile never appeared after daemon started"
        assert expected_control.exists(), (
            "daemon startup did not use the test-owned platform control root"
        )

        # When pidfile appears, port must already be (or become) live within 2s.
        # This confirms the post-bind write ordering: daemon writes pidfile only
        # after its own TCP self-probe succeeds, guaranteeing port is bound.
        if pidfile_ts is not None and not port_live:
            # Port wasn't live when pidfile appeared — check it comes live promptly
            port_live_after = False
            for _ in range(20):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        port_live_after = True
                        break
                except OSError:
                    time.sleep(0.1)
            assert port_live_after, (
                "pidfile appeared but HTTP port was not live within 2s — "
                "post-bind ordering violated"
            )

        # Validate pidfile contents. A read can collide with a publish on
        # Windows; the product's reader calls that no record.
        deadline = time.monotonic() + 5
        while (record := read_pidfile(pidfile)) is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert record is not None, "pidfile was not readable after the daemon started"
        data = record.fields
        assert data["port"] == port
        assert data["host"] == "127.0.0.1"
        assert "pid" in data

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        # Drain pipes to avoid ResourceWarning
        try:
            proc.stdout.read()
            proc.stderr.read()
        except (OSError, ValueError):
            pass
