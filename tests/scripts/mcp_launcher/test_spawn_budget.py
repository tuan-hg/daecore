from __future__ import annotations

import os
from unittest import mock

from tests.scripts.mcp_launcher._support import load_launcher_isolated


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
    launcher = load_launcher_isolated(
        tmp_path, module_name="mcp_launcher_budget_test",
    )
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
