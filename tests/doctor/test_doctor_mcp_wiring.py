"""Tests for MCP-wiring and runtime-isolation doctor probes.

  - ``_daemon_pidfile_finding``   — surfaces bound-but-no-pidfile gap
  - ``_daemon_http_health_finding`` — surfaces bound-but-unhealthy daemon
  - ``_mcp_json_paths_finding``   — .mcp.json paths resolve on disk (host-templates arm)
  - ``_mcp_json_template_hash_finding`` — template/content hash drift (host-templates arm)
  - ``_codex_config_transport_finding`` — static Codex config safety (host-templates arm)
  - ``_codex_runtime_finding``    — live Codex wiring evidence (host-runtime arm)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks.daemon_health import (  # noqa: E402,I001
    _DaemonSnapshot,
    _daemon_http_health_finding,
    _daemon_pidfile_finding,
)
from daecore.doctor.checks.mcp_surface import (  # noqa: E402,I001
    _codex_config_transport_finding,
    _codex_runtime_finding,
    _mcp_json_paths_finding,
    _mcp_json_template_hash_finding,
)
from daecore.doctor.checks.runtime import (  # noqa: E402,I001
    _check_runtime_install_isolation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_mcp_json(tmp_path: Path, data: dict) -> Path:
    """Write a .mcp.json fixture to tmp_path and return the path."""
    p = tmp_path / '.mcp.json'
    p.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return p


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
        self.assertIn('DAECORE_DAEMON_URL', finding.message)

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
            payload = {'version': '0.1.0', 'drain': {'state': 'active'}}
            if daemon_fingerprint is not None:
                payload['runtime_fingerprint'] = daemon_fingerprint
            finding = _daemon_http_health_finding(
                _daemon_snapshot(health_payload=payload),
            )
            self.assertEqual(finding.status, 'ACTIVATION')
            self.assertIn('stale runtime', finding.message)


class CheckRuntimeInstallIsolationTests(unittest.TestCase):
    """Tests for ``_check_runtime_install_isolation``."""

    def test_non_editable_runtime_is_ok(self):
        with patch('daecore.setup.render.runtime_project_location', return_value=None):
            _finding_12 = _check_runtime_install_isolation()
            name, status, msg = _finding_12.name, _finding_12.status, _finding_12.message
        self.assertEqual(name, 'runtime-install')
        self.assertEqual(status, 'OK')
        self.assertIn('non-editable', msg)

    def test_editable_runtime_warns(self):
        with patch('daecore.setup.render.runtime_project_location', return_value=ROOT):
            _finding_13 = _check_runtime_install_isolation()
            name, status, msg = _finding_13.name, _finding_13.status, _finding_13.message
        self.assertEqual(name, 'runtime-install')
        self.assertEqual(status, 'WARN')
        self.assertIn('editable', msg)
        self.assertIn(str(ROOT), msg)


# ---------------------------------------------------------------------------
# host-templates arm: .mcp.json path resolution
# ---------------------------------------------------------------------------

class McpJsonPathsFindingTests(unittest.TestCase):
    """Tests for ``_mcp_json_paths_finding`` (drift-or-None probe)."""

    def setUp(self):
        import tempfile
        self._td_obj = tempfile.TemporaryDirectory(prefix='daecore_mcp_')
        self.tmp = Path(self._td_obj.name)

    def tearDown(self):
        self._td_obj.cleanup()

    def test_no_mcp_json_reports_nothing(self):
        self.assertIsNone(_mcp_json_paths_finding(self.tmp))

    def test_valid_paths_report_nothing(self):
        """All referenced paths exist on disk → healthy, no finding."""
        py_script = self.tmp / 'launcher.py'
        py_script.write_text('# launcher', encoding='utf-8')
        data2 = {
            'mcpServers': {
                'daecore': {
                    'args': [str(py_script)],
                }
            }
        }
        _write_mcp_json(self.tmp, data2)
        self.assertIsNone(_mcp_json_paths_finding(self.tmp))

    def test_missing_command_path_returns_fail(self):
        """command is an absolute path that doesn't exist → FAIL."""
        missing = self.tmp / 'does-not-exist' / 'python.exe'
        data = {
            'mcpServers': {
                'daecore': {
                    'command': str(missing),
                    'args': [],
                }
            }
        }
        _write_mcp_json(self.tmp, data)
        finding = _mcp_json_paths_finding(self.tmp)
        self.assertEqual(finding.name, 'host-templates')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('missing', finding.message.lower())
        self.assertIn('daecore.command', finding.message)

    def test_missing_arg_script_returns_fail(self):
        """args contains a .py path that doesn't exist → FAIL."""
        missing_script = self.tmp / 'absent_launcher.py'
        data = {
            'mcpServers': {
                'daecore': {
                    'args': [str(missing_script)],
                }
            }
        }
        _write_mcp_json(self.tmp, data)
        finding = _mcp_json_paths_finding(self.tmp)
        self.assertEqual(finding.name, 'host-templates')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('daecore.args[0]', finding.message)

    def test_bare_command_no_separator_reports_nothing(self):
        """command has no '/' or '\\' (e.g. bare 'python', PATH-resolved)
        -> the separator heuristic must skip the filesystem-existence
        check entirely, not FAIL on a nonexistent './python' file. Kills
        a mutant that drops the ``'/' in command or '\\' in command``
        guard and always resolves ``command`` as a literal path."""
        data = {
            'mcpServers': {
                'daecore': {
                    'command': 'python',
                    'args': [],
                }
            }
        }
        _write_mcp_json(self.tmp, data)
        self.assertIsNone(_mcp_json_paths_finding(self.tmp))

    def test_unparseable_mcp_json_returns_fail(self):
        """Corrupt JSON → FAIL."""
        (self.tmp / '.mcp.json').write_text('{bad json', encoding='utf-8')
        finding = _mcp_json_paths_finding(self.tmp)
        self.assertEqual(finding.name, 'host-templates')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('unparseable', finding.message)

    def test_js_arg_missing_returns_fail(self):
        """args contains a .js path that doesn't exist → FAIL."""
        missing_js = self.tmp / 'hook.js'
        data = {
            'mcpServers': {
                'other': {
                    'args': [str(missing_js)],
                }
            }
        }
        _write_mcp_json(self.tmp, data)
        finding = _mcp_json_paths_finding(self.tmp)
        self.assertEqual(finding.status, 'FAIL')


# ---------------------------------------------------------------------------
# host-templates arm: .mcp.json template/content hash
# ---------------------------------------------------------------------------

class McpJsonTemplateHashFindingTests(unittest.TestCase):
    """Tests for ``_mcp_json_template_hash_finding`` (drift-or-None probe)."""

    def setUp(self):
        import tempfile
        self._td_obj = tempfile.TemporaryDirectory(prefix='daecore_tmph_')
        self.tmp = Path(self._td_obj.name)

    def tearDown(self):
        self._td_obj.cleanup()

    def _current_template_hash(self) -> str:
        """Compute the current expected template hash the same way plan.py does."""
        from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
        from daecore.setup import template_root

        tmpl = template_root() / 'claude-code' / 'mcp.json.patch'
        return compute_content_hash(normalise_newlines(tmpl.read_text(encoding='utf-8')))

    def test_no_mcp_json_reports_nothing(self):
        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))

    def test_claude_host_present_no_mcp_json_reports_nothing(self):
        """A .claude/ dir with no .mcp.json is the NORMAL user-scope-wired
        state, not an activation gap: daecore setup wires the Claude MCP
        server at USER scope (~/.claude.json) by default, and a project
        .mcp.json only exists under --scope project. This used to be a
        false-positive ACTIVATION finding telling the operator to run
        `daecore install` on a perfectly healthy setup."""
        (self.tmp / '.claude').mkdir()
        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))

    def test_no_hash_recorded_reports_nothing(self):
        """Legacy / non-daecore-managed .mcp.json is not owned drift."""
        data = {'mcpServers': {'other': {'command': 'python', 'args': []}}}
        _write_mcp_json(self.tmp, data)
        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))

    def test_matching_hash_reports_nothing(self):
        expected = self._current_template_hash()
        data = {
            '_daecore_setup_template_hash': expected,
        }
        _write_mcp_json(self.tmp, data)
        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))

    def test_drift_template_hash_returns_warn(self):
        """Stale template hash -> WARN with refresh-templates hint."""
        data = {
            '_daecore_setup_template_hash': 'deadbeef',
        }
        _write_mcp_json(self.tmp, data)
        finding = _mcp_json_template_hash_finding(self.tmp)
        self.assertEqual(finding.name, 'host-templates')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('deadbeef', finding.message)
        self.assertIn('--refresh-templates', finding.message)

    def test_unparseable_mcp_json_reports_nothing(self):
        """Corrupt JSON → the paths probe owns the FAIL; no second finding."""
        (self.tmp / '.mcp.json').write_text('{bad', encoding='utf-8')
        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))

    def test_content_hash_drift_returns_warn(self):
        """Template hash matches but content hash drifted (hand-edit) → WARN."""
        from daecore.setup.merge.json_patch import (
            SETUP_HASH_BASIS,
            SETUP_HASH_BASIS_KEY,
        )

        expected_tmpl = self._current_template_hash()
        # Build a doc with a daecore-owned sentinel entry so the content hash matters.
        data = {
            '_daecore_setup_template_hash': expected_tmpl,
            '_daecore_setup_content_hash': 'stale0000',  # intentionally wrong
            SETUP_HASH_BASIS_KEY: SETUP_HASH_BASIS,
            'mcpServers': {
                'daecore': {
                    '_daecore_owned': 'claude.mcp.daecore@1',
                    'command': 'python',
                    'args': [],
                }
            },
        }
        _write_mcp_json(self.tmp, data)
        finding = _mcp_json_template_hash_finding(self.tmp)
        self.assertEqual(finding.name, 'host-templates')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('hand-edited', finding.message)

    def test_legacy_hash_basis_is_not_misreported_as_a_hand_edit(self):
        expected_tmpl = self._current_template_hash()
        data = {
            '_daecore_setup_template_hash': expected_tmpl,
            '_daecore_setup_content_hash': 'legacy-basis',
            'mcpServers': {
                'daecore': {
                    '_daecore_owned': 'claude.mcp.daecore@1',
                    'command': 'python',
                    'args': [],
                }
            },
        }
        _write_mcp_json(self.tmp, data)

        self.assertIsNone(_mcp_json_template_hash_finding(self.tmp))


class CodexRuntimeFindingTests(unittest.TestCase):
    """Tests for ``_codex_runtime_finding`` (host-runtime arm) and the static
    ``_codex_config_transport_finding`` (host-templates arm)."""

    def setUp(self):
        import tempfile
        self._td_obj = tempfile.TemporaryDirectory(prefix='daecore_codex_')
        self.tmp = Path(self._td_obj.name)
        self.home = self.tmp / '_home'
        self.home.mkdir()
        self.project = self.tmp / 'project'
        self.project.mkdir()
        codex_config = self.home / '.codex' / 'config.toml'
        codex_config.parent.mkdir()
        codex_config.write_text(
            '[mcp_servers.daecore]\n'
            "command = 'python'\n",
            encoding='utf-8',
        )

    def tearDown(self):
        self._td_obj.cleanup()

    def test_warns_when_codex_only_sees_config_with_codex_home(self):
        calls = []

        def fake_run(env=None):
            calls.append(env)
            if env and env.get('CODEX_HOME') == str(self.home / '.codex'):
                return (0, 'Name     Command\ndaeccore? no\n daecore python\n', '')
            return (0, 'No MCP servers configured yet.', '')

        with patch.dict('os.environ', {}, clear=True), \
             patch('pathlib.Path.home', return_value=self.home), \
             patch('daecore.doctor.checks.mcp_surface._run_codex_mcp_list', side_effect=fake_run):
            finding = _codex_runtime_finding([self.project])
        self.assertEqual(finding.name, 'host-runtime')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('Set CODEX_HOME', finding.message)
        self.assertEqual(len(calls), 2)

    def test_no_daecore_codex_config_reports_nothing(self):
        """An unwired Codex host is absence, not a defect."""
        (self.home / '.codex' / 'config.toml').unlink()
        with patch.dict('os.environ', {}, clear=True), \
             patch('pathlib.Path.home', return_value=self.home):
            self.assertIsNone(_codex_runtime_finding([self.project]))

    def test_ok_when_codex_home_is_set(self):
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            finding = _codex_runtime_finding([self.project])
        self.assertEqual(finding.name, 'host-runtime')
        self.assertEqual(finding.status, 'OK')
        self.assertIn('CODEX_HOME', finding.message)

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
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            self.assertIsNone(_codex_runtime_finding([self.project]))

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
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            self.assertIsNone(_codex_runtime_finding([self.project]))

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
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            self.assertIsNone(_codex_runtime_finding([self.project]))


if __name__ == '__main__':
    unittest.main()
