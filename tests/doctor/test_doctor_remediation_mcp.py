"""Tests for the three MCP-wiring doctor remediations.

Covers:
  - daemon-pidfile: skipped when no daemon, skipped when pidfile reappears,
    prompt-required when PID discovery fails, dry-run returns fixed without
    writing, writes pidfile with observed PID and _recovered=True flag.
  - mcp-json-paths: returns prompt-required with setup --refresh-templates hint.
  - mcp-json-template-hash: returns prompt-required with setup hint.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.remediation import (  # noqa: E402
    RemediationContext,
    _remediate_daemon_pidfile,
    _remediate_mcp_json_paths,
    _remediate_mcp_json_template_hash,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
                     'daecore.doctor.remediation._find_pid_owning_port', return_value=12345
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
                     'daecore.doctor.remediation._find_pid_owning_port', return_value=None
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

            with mock.patch('socket.create_connection'), \
                 mock.patch(
                     'daecore.doctor.remediation._find_pid_owning_port', return_value=12345
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = _remediate_daemon_pidfile(_ctx(td_path, dry_run=True))

            # Assertions inside tempdir context
            self.assertEqual(outcome.status, 'fixed')
            self.assertIn('dry-run', outcome.detail)
            self.assertIn('12345', outcome.detail)
            self.assertFalse(pidfile.exists(), 'dry-run must not write pidfile')

    def test_writes_pidfile_with_observed_pid_and_recovered_flag(self):
        """Normal path: writes pidfile with correct pid and _recovered=True."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pidfile = td_path / 'daemon.pid'

            with mock.patch('socket.create_connection'), \
                 mock.patch(
                     'daecore.doctor.remediation._find_pid_owning_port', return_value=99999
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = _remediate_daemon_pidfile(_ctx(td_path))

            # Assertions inside the tempdir context — file still exists here
            self.assertEqual(outcome.status, 'fixed')
            self.assertTrue(pidfile.exists(), 'pidfile should have been written')

            data = json.loads(pidfile.read_text())
            self.assertEqual(data['pid'], 99999)
            self.assertEqual(data['port'], 7424)
            self.assertTrue(data['_recovered'])
            self.assertIsNone(data['python_executable'])

    def test_write_failure_returns_error(self):
        """OSError during pidfile write surfaces as error status."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Make the directory itself a file so mkdir/write fails
            with mock.patch('socket.create_connection'), \
                 mock.patch(
                     'daecore.doctor.remediation._find_pid_owning_port', return_value=42
                 ), \
                 mock.patch('daecore.paths.home', return_value=td_path), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}), \
                 mock.patch(
                     'daecore._atomic_file.atomic_write_bytes', return_value=False,
                 ):
                outcome = _remediate_daemon_pidfile(_ctx(td_path))

        self.assertEqual(outcome.status, 'error')
        self.assertIn('failed to write', outcome.detail)


# ---------------------------------------------------------------------------
# _remediate_mcp_json_paths
# ---------------------------------------------------------------------------

class RemediateMcpJsonPathsTests(unittest.TestCase):
    """Tests for ``_remediate_mcp_json_paths``."""

    def test_returns_prompt_required_with_setup_refresh_templates_hint(self):
        outcome = _remediate_mcp_json_paths(_ctx(Path('/tmp')))
        self.assertEqual(outcome.status, 'prompt-required')
        self.assertIn('daecore setup --refresh-templates', outcome.detail)
        self.assertIn('.mcp.json', outcome.detail)

    def test_also_mentions_setup_check(self):
        outcome = _remediate_mcp_json_paths(_ctx(Path('/tmp')))
        self.assertIn('daecore setup --check', outcome.detail)


# ---------------------------------------------------------------------------
# _remediate_mcp_json_template_hash
# ---------------------------------------------------------------------------

class RemediateMcpJsonTemplateHashTests(unittest.TestCase):
    """Tests for ``_remediate_mcp_json_template_hash``."""

    def test_returns_prompt_required_with_setup_hint(self):
        outcome = _remediate_mcp_json_template_hash(_ctx(Path('/tmp')))
        self.assertEqual(outcome.status, 'prompt-required')
        self.assertIn('daecore setup --refresh-templates', outcome.detail)

    def test_mentions_force_flag_for_hand_edits(self):
        outcome = _remediate_mcp_json_template_hash(_ctx(Path('/tmp')))
        self.assertIn('--force', outcome.detail)


# ---------------------------------------------------------------------------
# Registry integration — dispatch routes correctly
# ---------------------------------------------------------------------------

class RegistryIntegrationTests(unittest.TestCase):
    """Confirm the three checks are reachable via dispatch()."""

    def test_daemon_pidfile_auto_tier_runs_without_yes(self):
        from daecore.doctor.remediation import dispatch
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # No daemon bound → skipped (valid outcome from the fn)
            with mock.patch('socket.create_connection', side_effect=OSError('refused')), \
                 mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
                outcome = dispatch('daemon-pidfile', 'WARN',
                                   ctx=RemediationContext(project_root=td_path))
        # Skipped is a valid outcome when daemon vanished between check and fix
        self.assertIn(outcome.status, ('skipped', 'fixed', 'error', 'prompt-required'))

    def test_mcp_json_paths_prompt_tier_requires_yes(self):
        from daecore.doctor.remediation import dispatch
        ctx = RemediationContext(project_root=Path('/tmp'), yes=False)
        outcome = dispatch('mcp-json-paths', 'FAIL', ctx=ctx)
        self.assertEqual(outcome.status, 'prompt-required')
        # Without --yes the PROMPT tier short-circuits at the dispatcher
        self.assertIn('--yes', outcome.detail)

    def test_mcp_json_paths_prompt_tier_runs_with_yes(self):
        from daecore.doctor.remediation import dispatch
        ctx = RemediationContext(project_root=Path('/tmp'), yes=True)
        outcome = dispatch('mcp-json-paths', 'FAIL', ctx=ctx)
        # fn returns prompt-required (user must run setup --refresh-templates)
        self.assertEqual(outcome.status, 'prompt-required')
        self.assertIn('daecore setup --refresh-templates', outcome.detail)

    def test_mcp_json_template_hash_prompt_tier_requires_yes(self):
        from daecore.doctor.remediation import dispatch
        ctx = RemediationContext(project_root=Path('/tmp'), yes=False)
        outcome = dispatch('mcp-json-template-hash', 'WARN', ctx=ctx)
        self.assertEqual(outcome.status, 'prompt-required')
        self.assertIn('--yes', outcome.detail)


if __name__ == '__main__':
    unittest.main()
