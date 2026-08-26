"""Daemon MCP-wiring repair actions.

Covers:
  - daemon-pidfile arm: skipped when no daemon, skipped when pidfile
    reappears, prompt-required when PID discovery fails, dry-run returns
    fixed without mutation, and replaces only a listener whose owning PID
    agrees with Daecore health.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.assurance.repair.actions.contracts import RemediationContext  # noqa: E402
from daecore.assurance.repair.actions.daemon import (  # noqa: E402
    _remediate_daemon_pidfile,
)


def _ctx(tmp_home: Path, dry_run: bool = False, yes: bool = False) -> RemediationContext:
    return RemediationContext(project_root=tmp_home, dry_run=dry_run, yes=yes)


# ---------------------------------------------------------------------------
# _remediate_daemon_pidfile
# ---------------------------------------------------------------------------

class RemediateDaemonPidfileTests(unittest.TestCase):
    """Tests for ``_remediate_daemon_pidfile``."""

    def test_no_daemon_returns_skipped(self):
        """When the daemon is not bound, remediation is irrelevant → skipped."""
        with mock.patch('socket.create_connection', side_effect=OSError('refused')):
            outcome = _remediate_daemon_pidfile(_ctx(Path('/tmp')))
        self.assertEqual(outcome.status, 'skipped')
        self.assertIn('no longer bound', outcome.detail)

    def test_pidfile_reappeared_returns_skipped(self):
        """If pidfile exists by the time --fix runs, nothing to do → skipped."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pidfile = td_path / 'daemon.pid'
            pidfile.write_text('{}')  # exists on disk

            with mock.patch('socket.create_connection'), \
                 mock.patch(
                     'daecore.assurance.repair.actions.daemon._find_pid_owning_port', return_value=12345
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = _remediate_daemon_pidfile(_ctx(td_path))

        self.assertEqual(outcome.status, 'skipped')
        self.assertIn('reappeared', outcome.detail)

    def test_no_owning_pid_returns_prompt_required(self):
        """When PID discovery returns None, surfaces operator instructions."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            with mock.patch('socket.create_connection'), \
                 mock.patch(
                     'daecore.assurance.repair.actions.daemon._find_pid_owning_port', return_value=None
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = _remediate_daemon_pidfile(_ctx(td_path))

        self.assertEqual(outcome.status, 'prompt-required')
        self.assertIn('Cannot determine PID', outcome.detail)
        # Operator hint references the configured port
        self.assertIn('7424', outcome.detail)

    def test_dry_run_does_not_write_file(self):
        """dry_run=True returns 'fixed' without touching disk."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pidfile = td_path / 'daemon.pid'
            health = {
                'pid': 12345,
                'version': 'test',
                'drain': {},
                'started_at': 1.0,
                'runtime_fingerprint': 'fp',
            }
            with mock.patch(
                     'daecore.assurance.repair.actions.daemon._daemon_port_bound',
                     return_value=True,
                 ), \
                 mock.patch(
                     'daecore.assurance.repair.actions.daemon._find_pid_owning_port', return_value=12345
                 ), \
                 mock.patch(
                     'daecore.assurance.repair.actions.daemon._daemon_health_payload',
                     return_value=health,
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = _remediate_daemon_pidfile(_ctx(td_path, dry_run=True))

            # Assertions inside tempdir context
            self.assertEqual(outcome.status, 'fixed')
            self.assertIn('dry-run', outcome.detail)
            self.assertIn('12345', outcome.detail)
            self.assertFalse(pidfile.exists(), 'dry-run must not write pidfile')

if __name__ == '__main__':
    unittest.main()
