"""Daemon and static MCP-wiring repair probes.

  - ``_daemon_pidfile_finding``   — surfaces bound-but-no-pidfile gap
  - ``_daemon_http_health_finding`` — surfaces bound-but-unhealthy daemon
  - ``_codex_config_transport_finding`` — static Codex config safety (host-templates arm)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.assurance.repair.probes.daemon import (  # noqa: E402,I001
    _DaemonSnapshot,
    _daemon_http_health_finding,
    _daemon_pidfile_finding,
)
from daecore.assurance.repair.probes.mcp import (  # noqa: E402,I001
    _codex_config_transport_finding,
)


# ---------------------------------------------------------------------------
# Check 1: daemon-pidfile
# ---------------------------------------------------------------------------

def _daemon_snapshot(**changes) -> _DaemonSnapshot:
    values = {
        'host': '127.0.0.1',
        'port': 7424,
        'tcp_alive': True,
        'pidfile': Path('C:/daemon.pid'),
        'pidfile_exists': True,
        'pidfile_raw': '42',
        'health_payload': {
            'pid': 42,
            'version': '0.1.0',
            'runtime_fingerprint': 'runtime-current',
            'drain': {'state': 'active'},
        },
        'current_fingerprint': 'runtime-current',
    }
    values.update(changes)
    return _DaemonSnapshot(**values)


class CheckDaemonPidfileTests(unittest.TestCase):
    def test_no_daemon_returns_ok(self):
        finding = _daemon_pidfile_finding(_daemon_snapshot(tcp_alive=False))
        self.assertEqual(finding.status, 'OK')
        self.assertIn('no daemon listening', finding.message)

    def test_missing_pidfile_warns(self):
        finding = _daemon_pidfile_finding(_daemon_snapshot(pidfile_exists=False))
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('daecore doctor --fix', finding.message)
        self.assertIn('attachment token', finding.message)

    def test_empty_and_unparseable_pidfiles_warn(self):
        for raw, expected in (('', 'empty'), ('not-a-pid-{{{', 'unparseable')):
            finding = _daemon_pidfile_finding(_daemon_snapshot(pidfile_raw=raw))
            self.assertEqual(finding.status, 'WARN')
            self.assertIn(expected, finding.message)

    def test_integer_and_json_pidfiles_are_accepted(self):
        for raw, expected in (
            ('12345', '12345'),
            (json.dumps({'state': 'alive', 'pid': 99887}), '99887'),
        ):
            finding = _daemon_pidfile_finding(_daemon_snapshot(pidfile_raw=raw))
            self.assertEqual(finding.status, 'OK')
            self.assertIn(expected, finding.message)

class CheckDaemonHealthTests(unittest.TestCase):
    def test_no_daemon_returns_ok(self):
        finding = _daemon_http_health_finding(_daemon_snapshot(tcp_alive=False))
        self.assertEqual(finding.status, 'OK')
        self.assertIn('no daemon listening', finding.message)

    def test_bound_but_unhealthy_returns_warn(self):
        finding = _daemon_http_health_finding(
            _daemon_snapshot(health_payload=None, health_error=TimeoutError('hung')),
        )
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('TimeoutError', finding.message)

    def test_valid_health_payload_returns_ok(self):
        finding = _daemon_http_health_finding(_daemon_snapshot())
        self.assertEqual(finding.status, 'OK')
        self.assertIn('0.1.0', finding.message)

    def test_stale_or_missing_runtime_fingerprint_requires_activation(self):
        for daemon_fingerprint in ('runtime-stale', None):
            payload = {
                'pid': 42, 'version': '0.1.0', 'drain': {'state': 'active'},
            }
            if daemon_fingerprint is not None:
                payload['runtime_fingerprint'] = daemon_fingerprint
            finding = _daemon_http_health_finding(
                _daemon_snapshot(health_payload=payload),
            )
            self.assertEqual(finding.status, 'ACTIVATION')
            self.assertIn('stale runtime', finding.message)


class CodexConfigTransportFindingTests(unittest.TestCase):
    """Static Codex transport checks used by host-template repair."""

    def setUp(self):
        import tempfile
        self._td_obj = tempfile.TemporaryDirectory(prefix='daecore_codex_')
        self.tmp = Path(self._td_obj.name)
        self.home = self.tmp / '_home'
        self.home.mkdir()
        codex_config = self.home / '.codex' / 'config.toml'
        codex_config.parent.mkdir()
        codex_config.write_text(
            '[mcp_servers.daecore]\n'
            "command = 'python'\n",
            encoding='utf-8',
        )

    def tearDown(self):
        self._td_obj.cleanup()

    def test_transportless_daecore_server_is_a_static_fail(self):
        """Regression for the Codex-brick defect: the base [mcp_servers.daecore]
        table (the transport) gone, only the .env sub-table left. The static
        transport probe must be a hard FAIL naming the heal command, because
        Codex will not launch — and the live probe must defer to it (one
        diagnosis per root cause) rather than stacking a confusing WARN."""
        cfg = self.home / '.codex' / 'config.toml'
        cfg.write_text(
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '7424'\n",
            encoding='utf-8',
        )
        static = _codex_config_transport_finding(cfg)
        self.assertEqual(static.name, 'host-templates')
        self.assertEqual(static.status, 'FAIL')
        self.assertIn('no transport', static.message)
        self.assertIn('daecore setup --host codex', static.message)

    def test_unparseable_codex_config_is_a_static_fail(self):
        cfg = self.home / '.codex' / 'config.toml'
        cfg.write_text(
            '[mcp_servers.daecore]\n'
            'command = "unterminated\n',  # invalid TOML: unterminated string
            encoding='utf-8',
        )
        static = _codex_config_transport_finding(cfg)
        self.assertEqual(static.status, 'FAIL')
        self.assertIn('not valid TOML', static.message)

    def test_unreadable_codex_config_is_not_reported_as_absent(self):
        cfg = self.home / '.codex' / 'config.toml'

        with patch.object(Path, 'read_text', side_effect=PermissionError('denied')):
            static = _codex_config_transport_finding(cfg)

        self.assertIsNotNone(static)
        self.assertEqual(static.status, 'WARN')
        self.assertIn('could not inspect', static.message)

    def test_stale_relay_path_is_a_static_warn(self):
        cfg = self.home / '.codex' / 'config.toml'
        missing = self.tmp / 'gone' / 'mcp_relay.py'
        cfg.write_text(
            '[mcp_servers.daecore]\n'
            "command = 'python'\n"
            f"args = ['{missing.as_posix()}']\n",
            encoding='utf-8',
        )
        static = _codex_config_transport_finding(cfg)
        self.assertEqual(static.name, 'host-templates')
        self.assertEqual(static.status, 'WARN')
        self.assertIn('no longer exists', static.message)


if __name__ == '__main__':
    unittest.main()
