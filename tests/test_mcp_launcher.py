import importlib.util
import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "daecore_mcp_launcher.py"


def load_launcher(monkeypatch, tmp_path):
    old_cwd = Path.cwd()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("daecore_mcp_launcher_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
    return module


def test_pidfile_claim_accepts_same_python_environment(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(python_executable),
            "config": str(config),
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_rejects_wrong_python_environment(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"
    wrong_python = tmp_path / "other-env" / ("python.exe" if os.name == "nt" else "python")

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(wrong_python),
            "config": str(config),
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_route_falls_back_instead_of_proxying_untrusted_tcp_listener(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port: False)
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))
    monkeypatch.setattr(
        launcher,
        "_proxy_or_fallback",
        lambda url: pytest.fail("untrusted daemon should not be proxied"),
    )

    launcher._route_and_run()

    assert calls == ["stdio"]


def test_route_trusts_explicit_daemon_url(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, True),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port: False)
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: pytest.fail("explicit URL should proxy"))
    monkeypatch.setattr(launcher, "_proxy_or_fallback", lambda url: calls.append(url))

    launcher._route_and_run()

    assert calls == ["http://127.0.0.1:7424/mcp"]


def test_route_falls_back_when_spawn_lock_unavailable(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: False)
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: None)
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))
    monkeypatch.setattr(
        launcher,
        "_spawn_daemon_detached",
        lambda host, port: pytest.fail("spawn should not run without a lock"),
    )

    launcher._route_and_run()

    assert calls == ["stdio"]
