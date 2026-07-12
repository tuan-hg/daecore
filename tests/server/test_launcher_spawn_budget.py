from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_launcher(tmp_home: Path):
    old_env = os.environ.get("DAECORE_HOME")
    os.environ["DAECORE_HOME"] = str(tmp_home)
    spec = importlib.util.spec_from_file_location("mcp_launcher_budget_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        if old_env is None:
            os.environ.pop("DAECORE_HOME", None)
        else:
            os.environ["DAECORE_HOME"] = old_env
    return module


def test_spawn_budget_tracks_remaining_time(monkeypatch):
    from daecore.launcher.spawn_budget import SpawnBudget

    now = iter([10.0, 12.5, 40.5])
    monkeypatch.setattr("daecore.launcher.spawn_budget.time.monotonic", lambda: next(now))

    budget = SpawnBudget(total_seconds=30.0)

    assert budget.remaining() == 27.5
    assert budget.exceeded is True


def test_spawn_budget_caps_per_attempt_timeout(monkeypatch):
    from daecore.launcher.spawn_budget import SpawnBudget

    now = iter([100.0, 107.0])
    monkeypatch.setattr("daecore.launcher.spawn_budget.time.monotonic", lambda: next(now))

    budget = SpawnBudget(total_seconds=10.0)

    assert budget.cap_timeout(30.0) == 3.0


def test_launcher_stops_retrying_when_overall_budget_exhausted(tmp_path, monkeypatch):
    launcher = _load_launcher(tmp_path)
    wait_timeouts: list[float] = []

    def wait_for_daemon(_host, _port, timeout_sec, **_kwargs):
        wait_timeouts.append(timeout_sec)
        return False

    with mock.patch.dict(os.environ, {"DAECORE_SPAWN_TIMEOUT": "10", "DAECORE_LAUNCHER_SPAWN_BUDGET_SEC": "3"}), \
         mock.patch.object(launcher, "_tcp_alive", return_value=False), \
         mock.patch.object(launcher, "_spawn_daemon_detached", return_value=None), \
         mock.patch.object(launcher, "_wait_for_daemon", side_effect=wait_for_daemon), \
         mock.patch.object(launcher, "_daemon_alive_and_trusted", return_value=False):
        assert launcher._spawn_and_wait_with_backoff("127.0.0.1", 7424, False) is False

    assert wait_timeouts
    assert all(timeout <= 3.0 for timeout in wait_timeouts)
