"""`daecore restart` — drain, terminate, respawn, fingerprint verification."""
from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from daecore.cli import restart_commands as rc

_LAUNCHER = 'daecore.scripts.mcp_launcher'


def _health(fingerprint, version='0.2.0'):
    return {
        'version': version,
        'runtime_fingerprint': fingerprint,
        'drain': {'state': 'active'},
    }


class RestartFlowTests(unittest.TestCase):
    def _patches(self, tmp, *, alive=True, old_fp='aaaa1111', new_fp='bbbb2222',
                 pid=4242, terminate_ok=True, tcp_down_ok=True, spawn_ok=True,
                 daecore_health=True, pidfile_claims=True):
        old_payload = (
            _health(old_fp) if daecore_health else {'version': 'x'}  # no drain → not daecore
        )
        health_sequence = iter([old_payload if alive else None, _health(new_fp)])
        return {
            '_resolve_daemon_url': mock.patch(
                f'{_LAUNCHER}._resolve_daemon_url',
                return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
            ),
            '_read_daemon_health': mock.patch(
                f'{_LAUNCHER}._read_daemon_health',
                side_effect=lambda *a, **k: next(health_sequence, _health(new_fp)),
            ),
            '_pidfile_claims_daemon': mock.patch(
                f'{_LAUNCHER}._pidfile_claims_daemon', return_value=pidfile_claims,
            ),
            '_tcp_alive': mock.patch(f'{_LAUNCHER}._tcp_alive', return_value=alive),
            '_request_daemon_replace': mock.patch(
                f'{_LAUNCHER}._request_daemon_replace', return_value=True,
            ),
            '_pidfile_daemon_pid': mock.patch(
                f'{_LAUNCHER}._pidfile_daemon_pid', return_value=pid,
            ),
            '_terminate_pid': mock.patch(
                f'{_LAUNCHER}._terminate_pid', return_value=terminate_ok,
            ),
            '_wait_for_tcp_down': mock.patch(
                f'{_LAUNCHER}._wait_for_tcp_down', return_value=tcp_down_ok,
            ),
            '_pidfile_path': mock.patch(
                f'{_LAUNCHER}._pidfile_path',
                return_value=Path(tmp) / 'daemon.pid',
            ),
            '_spawn_and_wait_with_backoff': mock.patch(
                f'{_LAUNCHER}._spawn_and_wait_with_backoff', return_value=spawn_ok,
            ),
        }

    def _run(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            patches = self._patches(tmp, **kw)
            mocks = {name: p.start() for name, p in patches.items()}
            try:
                code = rc.cmd_restart(Namespace())
            finally:
                for p in patches.values():
                    p.stop()
        return code, mocks

    def test_running_daemon_is_drained_terminated_and_respawned(self):
        code, mocks = self._run()
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_called_once()
        mocks['_terminate_pid'].assert_called_once_with(4242)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_stopped_daemon_is_simply_started(self):
        code, mocks = self._run(alive=False)
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_termination_failure_aborts_before_spawn(self):
        code, mocks = self._run(terminate_ok=False)
        self.assertEqual(code, 1)
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_port_still_bound_after_kill_aborts(self):
        code, mocks = self._run(tcp_down_ok=False)
        self.assertEqual(code, 1)
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_spawn_failure_exits_nonzero(self):
        code, _mocks = self._run(spawn_ok=False)
        self.assertEqual(code, 1)

    def test_no_live_pidfile_skips_terminate_and_falls_through_to_wait(self):
        # Kills: cmd_restart's `if pid is not None and not
        # _terminate_pid(pid)` guard regressing to call _terminate_pid(None)
        # or to skip the wait-for-tcp-down fall-through entirely when no
        # live pidfile claims the port. Every other fixture hardcodes
        # pid=4242; this is the only test driving the pid=None branch.
        code, mocks = self._run(pid=None)
        self.assertEqual(code, 0)
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_called_once_with('127.0.0.1', 7424)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_no_live_pidfile_and_port_still_bound_aborts(self):
        # Kills: a mutant that ignores _wait_for_tcp_down's return value on
        # the pid=None path specifically (e.g. always falls through to
        # spawn once pid is None, instead of aborting when the port never
        # frees). Distinct from test_port_still_bound_after_kill_aborts,
        # which covers the same guard on the pid-known/_terminate_pid path.
        code, mocks = self._run(pid=None, tcp_down_ok=False)
        self.assertEqual(code, 1)
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_untrusted_port_is_never_terminated(self):
        # Port bound, health does not answer as daecore, pidfile fails the
        # launcher's identity check: a stale pidfile plus a recycled PID
        # must not get an unrelated process killed.
        code, mocks = self._run(daecore_health=False, pidfile_claims=False)
        self.assertEqual(code, 1)
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_trusted_pidfile_allows_restart_when_health_is_not_daecore(self):
        # Health unreadable/foreign but the pidfile passes the full identity
        # check (interpreter, config, fingerprint) — the launcher's own
        # recovery trust gate — so the restart may proceed.
        code, mocks = self._run(daecore_health=False, pidfile_claims=True)
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_not_called()  # no daecore health → no drain
        mocks['_terminate_pid'].assert_called_once_with(4242)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()


if __name__ == '__main__':
    unittest.main()
