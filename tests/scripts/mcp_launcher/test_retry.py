"""Tests for _spawn_and_wait_with_backoff in mcp_launcher.

Covers:
  - first-attempt success → no retry
  - timeout doubles on each attempt (exponential backoff)
  - three failed attempts → returns False
  - daemon already alive before spawn → skips _spawn_daemon_detached
  - a spawned child that exits before bind → stops waiting and is not retried
  - per-attempt ceiling of 300s caps very large base timeouts
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.scripts.mcp_launcher._support import load_launcher_isolated


class SpawnAndWaitBackoffTests(unittest.TestCase):
    """Unit tests for _spawn_and_wait_with_backoff — all I/O fully mocked."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp()
        cls.launcher = load_launcher_isolated(
            Path(cls._tmp), module_name="mcp_launcher_retry_test",
        )

    def _patch_spawn_timeout(self, value: str = '10'):
        """Patch DAECORE_SPAWN_TIMEOUT via envconf."""
        return mock.patch.object(
            self.launcher.envconf,
            'get',
            side_effect=lambda key, *a, **kw: value if key == 'DAECORE_SPAWN_TIMEOUT' else
            self.launcher.envconf.__class__.__dict__.get('get', lambda s, k, *a, **kw: None)(
                self.launcher.envconf, key, *a, **kw
            ),
        )

    def _run(self, *, tcp_alive_values, wait_results, trust_result=True, base_timeout='2'):
        """Run _spawn_and_wait_with_backoff with mocked helpers.

        tcp_alive_values: iterable of bool returned by _tcp_alive (consumed in order).
        wait_results: iterable of bool returned by _wait_for_daemon (consumed in order).
        trust_result: value returned by _daemon_alive_and_trusted.
        """
        launcher = self.launcher
        spawn_calls = []

        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': base_timeout}), \
             mock.patch.object(launcher, '_tcp_alive', side_effect=list(tcp_alive_values)), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', side_effect=list(wait_results)), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted',
                               return_value=trust_result):
            result = launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        return result, spawn_calls

    def test_first_attempt_succeeds_no_retry(self):
        """_wait_for_daemon returns True on first attempt — only one spawn, returns True."""
        # tcp_alive: attempt1 check (False → spawn needed)
        # wait_results: first call succeeds
        result, spawn_calls = self._run(
            tcp_alive_values=[False],
            wait_results=[True],
            trust_result=True,
        )
        self.assertTrue(result)
        self.assertEqual(len(spawn_calls), 1)

    def test_retry_doubles_timeout_on_each_attempt(self):
        """Timeout passed to _wait_for_daemon doubles each attempt (capped at 300)."""
        launcher = self.launcher
        recorded_timeouts = []

        def capture_wait(host, port, timeout_sec, **kw):
            recorded_timeouts.append(timeout_sec)
            return False  # always fail to force all three attempts

        spawn_calls = []
        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '2'}), \
             mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', side_effect=capture_wait), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted', return_value=False):
            result = launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        self.assertFalse(result)
        # Three attempts with base=2: timeouts should be [2, 4, 8]
        self.assertEqual(len(recorded_timeouts), 3)
        self.assertAlmostEqual(recorded_timeouts[0], 2.0)
        self.assertAlmostEqual(recorded_timeouts[1], 4.0)
        self.assertAlmostEqual(recorded_timeouts[2], 8.0)

    def test_three_attempts_then_give_up(self):
        """All three _wait_for_daemon calls fail → function returns False."""
        launcher = self.launcher
        spawn_calls = []
        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '1'}), \
             mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', return_value=False), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted', return_value=False):
            result = launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        self.assertFalse(result)
        self.assertEqual(len(spawn_calls), 3)

    def test_spawned_child_exit_stops_the_readiness_wait(self):
        launcher = self.launcher
        process = mock.Mock(spec=launcher.subprocess.Popen)
        process.poll.return_value = 9
        process.returncode = 9

        with mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(launcher.time, 'monotonic', side_effect=[0.0, 0.0, 11.0]), \
             mock.patch.object(launcher.time, 'sleep') as sleep:
            result = launcher._wait_for_daemon(
                '127.0.0.1',
                7424,
                timeout_sec=10.0,
                spawned_process=process,
            )

        self.assertIs(result, False)
        sleep.assert_not_called()

    def test_exited_spawn_is_not_retried_as_a_slow_start(self):
        launcher = self.launcher
        process = mock.Mock(spec=launcher.subprocess.Popen)
        process.poll.return_value = 9
        process.returncode = 9

        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '10'}), \
             mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(launcher, '_spawn_daemon_detached', return_value=process) as spawn, \
             mock.patch.object(launcher, '_wait_for_daemon', return_value=False) as wait:
            result = launcher._spawn_and_wait_with_backoff(
                '127.0.0.1', 7424, False,
            )

        self.assertFalse(result)
        spawn.assert_called_once_with('127.0.0.1', 7424)
        wait.assert_called_once()

    def test_pid_monitor_from_windows_broker_waits_for_readiness(self):
        launcher = self.launcher

        class PidMonitor:
            pid = 41

            @staticmethod
            def poll():
                return None

        process = PidMonitor()
        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '10'}), \
             mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(
                 launcher, '_spawn_daemon_detached', return_value=process,
             ), \
             mock.patch.object(
                 launcher, '_wait_for_daemon', return_value=True,
             ) as wait, \
             mock.patch.object(
                 launcher, '_daemon_alive_and_trusted', return_value=True,
             ):
            result = launcher._spawn_and_wait_with_backoff(
                '127.0.0.1', 7424, False,
            )

        self.assertTrue(result)
        self.assertIs(wait.call_args.kwargs['spawned_process'], process)

    def test_existing_daemon_skips_spawn(self):
        """If TCP is alive before attempt 1, no spawn and trust check is returned."""
        launcher = self.launcher
        spawn_calls = []
        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '2'}), \
             mock.patch.object(launcher, '_tcp_alive', return_value=True), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', return_value=True), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted', return_value=True):
            result = launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        self.assertTrue(result)
        # No spawn because port was already alive
        self.assertEqual(len(spawn_calls), 0)

    def test_timeout_ceiling_applies(self):
        """With base_timeout=200 and ceiling=300, attempt timeouts are [200, 300, 300]."""
        launcher = self.launcher
        recorded_timeouts = []

        def capture_wait(host, port, timeout_sec, **kw):
            recorded_timeouts.append(timeout_sec)
            return False

        spawn_calls = []
        with mock.patch.dict(os.environ, {
                 'DAECORE_SPAWN_TIMEOUT': '200',
                 'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC': '1000',
             }), \
             mock.patch.object(launcher, '_tcp_alive', return_value=False), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', side_effect=capture_wait), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted', return_value=False):
            launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        self.assertEqual(len(recorded_timeouts), 3)
        self.assertAlmostEqual(recorded_timeouts[0], 200.0)   # 200 * 1 = 200 < 300
        self.assertAlmostEqual(recorded_timeouts[1], 300.0)   # 200 * 2 = 400 → capped at 300
        self.assertAlmostEqual(recorded_timeouts[2], 300.0)   # 200 * 4 = 800 → capped at 300

    def test_second_attempt_skips_spawn_if_daemon_appeared(self):
        """On attempt 2, if port became alive between attempts, no second spawn."""
        launcher = self.launcher
        spawn_calls = []
        # Attempt 1: tcp_alive=False → spawn, wait → False (timeout)
        # Attempt 2 pre-check: tcp_alive=True → skip spawn, return trust check
        tcp_alive_iter = iter([False, True])

        with mock.patch.dict(os.environ, {'DAECORE_SPAWN_TIMEOUT': '1'}), \
             mock.patch.object(launcher, '_tcp_alive',
                               side_effect=lambda h, p, **kw: next(tcp_alive_iter)), \
             mock.patch.object(launcher, '_spawn_daemon_detached',
                               side_effect=lambda h, p: spawn_calls.append((h, p))), \
             mock.patch.object(launcher, '_wait_for_daemon', return_value=False), \
             mock.patch.object(launcher, '_daemon_alive_and_trusted', return_value=True):
            result = launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)

        self.assertTrue(result)
        # Only one spawn (attempt 1); attempt 2 found TCP alive and short-circuited
        self.assertEqual(len(spawn_calls), 1)


if __name__ == '__main__':
    unittest.main()
