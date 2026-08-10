"""Tests for MCP-wiring and runtime-isolation doctor checks.

  - ``_check_daemon_pidfile``   — surfaces bound-but-no-pidfile gap
  - ``_check_daemon_http_health`` — surfaces bound-but-unhealthy daemon
  - ``_check_mcp_json_paths``   — verifies .mcp.json paths resolve on disk
  - ``_check_mcp_json_template_hash`` — detects template and content hash drift
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402,I001
    _check_codex_cli_config_home,
    _check_daemon_http_health,
    _check_daemon_pidfile,
    _check_mcp_json_paths,
    _check_mcp_json_template_hash,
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

class CheckDaemonPidfileTests(unittest.TestCase):
    """Tests for ``_check_daemon_pidfile``."""

    def _patch_tcp(self, alive: bool):
        """Return a context manager that mocks socket.create_connection."""
        if alive:
            return patch('socket.create_connection', return_value=MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)))
        return patch('socket.create_connection', side_effect=OSError('refused'))

    def test_no_daemon_returns_ok(self):
        """Port closed → OK regardless of pidfile state."""
        with self._patch_tcp(alive=False):
            _finding_1 = _check_daemon_pidfile()
            name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'OK')
        self.assertIn('no daemon listening', msg)

    def test_daemon_alive_pidfile_missing_returns_warn(self):
        """Daemon bound + no pidfile → WARN with restart hint."""
        # Redirect `home()` so the pidfile cannot accidentally exist.
        with self._patch_tcp(alive=True), \
             patch('daecore.doctor.checks.home', return_value=Path('C:/nonexistent/__daecore_test__')):
            _finding_2 = _check_daemon_pidfile()
            name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'WARN')
        self.assertIn('missing', msg)
        self.assertIn('DAECORE_DAEMON_URL', msg)

    def test_daemon_alive_pidfile_empty_returns_warn(self, tmp_path=None):
        """Daemon bound + empty pidfile → WARN."""
        import tempfile

        td = Path(tempfile.mkdtemp(prefix='daecore_pf_'))
        try:
            (td / 'daemon.pid').write_text('', encoding='utf-8')
            with self._patch_tcp(alive=True), \
                 patch('daecore.doctor.checks.home', return_value=td):
                _finding_3 = _check_daemon_pidfile()
                name, status, msg = _finding_3.name, _finding_3.status, _finding_3.message
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'WARN')
        self.assertIn('empty', msg)

    def test_daemon_alive_pidfile_unparseable_returns_warn(self):
        """Daemon bound + garbage pidfile → WARN."""
        import tempfile
        td = Path(tempfile.mkdtemp(prefix='daecore_pf_'))
        try:
            (td / 'daemon.pid').write_text('not-a-pid-{{{', encoding='utf-8')
            with self._patch_tcp(alive=True), \
                 patch('daecore.doctor.checks.home', return_value=td):
                _finding_4 = _check_daemon_pidfile()
                name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'WARN')
        self.assertIn('unparseable', msg)

    def test_daemon_alive_pidfile_legacy_int_returns_ok(self):
        """Daemon bound + legacy bare-int pidfile → OK."""
        import tempfile
        td = Path(tempfile.mkdtemp(prefix='daecore_pf_'))
        try:
            (td / 'daemon.pid').write_text('12345\n', encoding='utf-8')
            with self._patch_tcp(alive=True), \
                 patch('daecore.doctor.checks.home', return_value=td):
                _finding_5 = _check_daemon_pidfile()
                name, status, msg = _finding_5.name, _finding_5.status, _finding_5.message
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'OK')
        self.assertIn('12345', msg)

    def test_daemon_alive_pidfile_json_form_returns_ok(self):
        """Daemon bound + valid JSON pidfile → OK."""
        import tempfile
        td = Path(tempfile.mkdtemp(prefix='daecore_pf_'))
        try:
            pid_data = json.dumps({'state': 'alive', 'pid': 99887})
            (td / 'daemon.pid').write_text(pid_data, encoding='utf-8')
            with self._patch_tcp(alive=True), \
                 patch('daecore.doctor.checks.home', return_value=td):
                _finding_6 = _check_daemon_pidfile()
                name, status, msg = _finding_6.name, _finding_6.status, _finding_6.message
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        self.assertEqual(name, 'daemon-pidfile')
        self.assertEqual(status, 'OK')
        self.assertIn('99887', msg)


class CheckDaemonHealthTests(unittest.TestCase):
    """Tests for ``_check_daemon_http_health``."""

    def _patch_tcp(self, alive: bool):
        if alive:
            return patch('socket.create_connection', return_value=MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)))
        return patch('socket.create_connection', side_effect=OSError('refused'))

    def test_no_daemon_returns_ok(self):
        with self._patch_tcp(alive=False):
            _finding_7 = _check_daemon_http_health()
            name, status, msg = _finding_7.name, _finding_7.status, _finding_7.message
        self.assertEqual(name, 'daemon-health')
        self.assertEqual(status, 'OK')
        self.assertIn('no daemon listening', msg)

    def test_bound_but_unhealthy_returns_warn(self):
        with self._patch_tcp(alive=True), \
             patch('urllib.request.urlopen', side_effect=TimeoutError('hung')):
            _finding_8 = _check_daemon_http_health()
            name, status, msg = _finding_8.name, _finding_8.status, _finding_8.message
        self.assertEqual(name, 'daemon-health')
        self.assertEqual(status, 'WARN')
        self.assertIn('/health', msg)
        self.assertIn('TimeoutError', msg)

    def test_valid_health_payload_returns_ok(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = json.dumps({
            'version': '0.1.0',
            'runtime_fingerprint': 'runtime-current',
            'drain': {'state': 'active'},
        }).encode('utf-8')

        with self._patch_tcp(alive=True), \
             patch('daecore.doctor.checks.runtime_fingerprint', return_value='runtime-current', create=True), \
             patch('urllib.request.urlopen', return_value=response):
            _finding_9 = _check_daemon_http_health()
            name, status, msg = _finding_9.name, _finding_9.status, _finding_9.message
        self.assertEqual(name, 'daemon-health')
        self.assertEqual(status, 'OK')
        self.assertIn('0.1.0', msg)

    def test_health_payload_stale_runtime_returns_activation(self):
        # A running daemon serving a stale runtime fingerprint is the daemon's
        # genuine applicable-but-DEGRADED case: loud (ACTIVATION), not WARN.
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = json.dumps({
            'version': '0.1.0',
            'runtime_fingerprint': 'runtime-stale',
            'drain': {'state': 'active'},
        }).encode('utf-8')

        with self._patch_tcp(alive=True), \
             patch('daecore.doctor.checks.runtime_fingerprint', return_value='runtime-current', create=True), \
             patch('urllib.request.urlopen', return_value=response):
            _finding_10 = _check_daemon_http_health()
            name, status, msg = _finding_10.name, _finding_10.status, _finding_10.message
        self.assertEqual(name, 'daemon-health')
        self.assertEqual(status, 'ACTIVATION')
        self.assertIn('stale runtime', msg)

    def test_health_payload_missing_runtime_fingerprint_returns_activation(self):
        # No runtime_fingerprint in the payload reads as a mismatch against the
        # current fingerprint, so it routes through the same stale/degraded
        # branch — also loud ACTIVATION.
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = json.dumps({
            'version': '0.1.0',
            'drain': {'state': 'active'},
        }).encode('utf-8')

        with self._patch_tcp(alive=True), \
             patch('daecore.doctor.checks.runtime_fingerprint', return_value='runtime-current', create=True), \
             patch('urllib.request.urlopen', return_value=response):
            _finding_11 = _check_daemon_http_health()
            name, status, msg = _finding_11.name, _finding_11.status, _finding_11.message
        self.assertEqual(name, 'daemon-health')
        self.assertEqual(status, 'ACTIVATION')
        self.assertIn('stale runtime', msg)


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
# Check 2: mcp-json-paths
# ---------------------------------------------------------------------------

class CheckMcpJsonPathsTests(unittest.TestCase):
    """Tests for ``_check_mcp_json_paths``."""

    def setUp(self):
        import tempfile
        self._td_obj = tempfile.TemporaryDirectory(prefix='daecore_mcp_')
        self.tmp = Path(self._td_obj.name)

    def tearDown(self):
        self._td_obj.cleanup()

    def test_no_mcp_json_returns_ok(self):
        _finding_14 = _check_mcp_json_paths(self.tmp)
        name, status, msg = _finding_14.name, _finding_14.status, _finding_14.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'OK')
        self.assertIn('no .mcp.json', msg)

    def test_valid_paths_returns_ok(self):
        """All referenced paths exist on disk → OK."""
        py_script = self.tmp / 'launcher.py'
        py_script.write_text('# launcher', encoding='utf-8')
        # Create a fake 'python' so command-path check passes if heuristic fires.
        # The command doesn't end with .py so path-sep heuristic applies separately.
        # Simplest: just check that an existing .py arg passes.
        data2 = {
            'mcpServers': {
                'daecore': {
                    'args': [str(py_script)],
                }
            }
        }
        _write_mcp_json(self.tmp, data2)
        _finding_15 = _check_mcp_json_paths(self.tmp)
        name, status, _msg = _finding_15.name, _finding_15.status, _finding_15.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'OK')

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
        _finding_16 = _check_mcp_json_paths(self.tmp)
        name, status, msg = _finding_16.name, _finding_16.status, _finding_16.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'FAIL')
        self.assertIn('missing', msg.lower())
        self.assertIn('daecore.command', msg)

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
        _finding_17 = _check_mcp_json_paths(self.tmp)
        name, status, msg = _finding_17.name, _finding_17.status, _finding_17.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'FAIL')
        self.assertIn('daecore.args[0]', msg)

    def test_bare_command_no_separator_returns_ok(self):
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
        _finding = _check_mcp_json_paths(self.tmp)
        name, status, msg = _finding.name, _finding.status, _finding.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'OK')
        self.assertEqual(msg, 'all paths in .mcp.json resolve')

    def test_unparseable_mcp_json_returns_fail(self):
        """Corrupt JSON → FAIL."""
        (self.tmp / '.mcp.json').write_text('{bad json', encoding='utf-8')
        _finding_18 = _check_mcp_json_paths(self.tmp)
        name, status, msg = _finding_18.name, _finding_18.status, _finding_18.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'FAIL')
        self.assertIn('unparseable', msg)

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
        _finding_19 = _check_mcp_json_paths(self.tmp)
        name, status, _msg = _finding_19.name, _finding_19.status, _finding_19.message
        self.assertEqual(name, 'mcp-json-paths')
        self.assertEqual(status, 'FAIL')


# ---------------------------------------------------------------------------
# Check 3: mcp-json-template-hash
# ---------------------------------------------------------------------------

class CheckMcpJsonTemplateHashTests(unittest.TestCase):
    """Tests for ``_check_mcp_json_template_hash``."""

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

    def test_no_mcp_json_returns_ok(self):
        _finding_20 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_20.name, _finding_20.status, _finding_20.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'OK')
        self.assertIn('no .mcp.json', msg)

    def test_claude_host_present_no_mcp_json_returns_ok(self):
        """A .claude/ dir with no .mcp.json is the NORMAL user-scope-wired
        state, not an activation gap: daecore setup wires the Claude MCP
        server at USER scope (~/.claude.json) by default, and a project
        .mcp.json only exists under --scope project. This used to be a
        false-positive ACTIVATION finding telling the operator to run
        `daecore install` on a perfectly healthy setup."""
        (self.tmp / '.claude').mkdir()
        _finding = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding.name, _finding.status, _finding.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'OK')
        self.assertIn('user scope', msg)

    def test_no_hash_recorded_returns_skip(self):
        """File exists but has no _daecore_setup_template_hash → SKIP."""
        data = {'mcpServers': {'other': {'command': 'python', 'args': []}}}
        _write_mcp_json(self.tmp, data)
        _finding_21 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_21.name, _finding_21.status, _finding_21.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'SKIP')
        self.assertIn('legacy', msg.lower())

    def test_matching_hash_returns_ok(self):
        """File with the current template hash → OK."""
        expected = self._current_template_hash()
        data = {
            '_daecore_setup_template_hash': expected,
        }
        _write_mcp_json(self.tmp, data)
        _finding_22 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_22.name, _finding_22.status, _finding_22.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'OK')
        self.assertIn(expected, msg)

    def test_drift_template_hash_returns_warn(self):
        """Stale template hash -> WARN with refresh-templates hint."""
        data = {
            '_daecore_setup_template_hash': 'deadbeef',
        }
        _write_mcp_json(self.tmp, data)
        _finding_23 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_23.name, _finding_23.status, _finding_23.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'WARN')
        self.assertIn('deadbeef', msg)
        self.assertIn('--refresh-templates', msg)

    def test_unparseable_mcp_json_returns_skip(self):
        """Corrupt JSON → SKIP (covered by mcp-json-paths already)."""
        (self.tmp / '.mcp.json').write_text('{bad', encoding='utf-8')
        _finding_24 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_24.name, _finding_24.status, _finding_24.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'SKIP')
        self.assertIn('mcp-json-paths', msg)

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
        _finding_25 = _check_mcp_json_template_hash(self.tmp)
        name, status, msg = _finding_25.name, _finding_25.status, _finding_25.message
        self.assertEqual(name, 'mcp-json-template-hash')
        self.assertEqual(status, 'WARN')
        self.assertIn('hand-edited', msg)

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

        finding = _check_mcp_json_template_hash(self.tmp)
        self.assertEqual(finding.status, 'OK')
        self.assertNotIn('hand-edited', finding.message)


class CheckCodexCliConfigHomeTests(unittest.TestCase):
    """Tests for ``_check_codex_cli_config_home``."""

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
             patch('daecore.doctor.checks._run_codex_mcp_list', side_effect=fake_run):
            _finding = _check_codex_cli_config_home(self.project)
            name, status, msg = _finding.name, _finding.status, _finding.message
        self.assertEqual(name, 'codex-cli-config-home')
        self.assertEqual(status, 'WARN')
        self.assertIn('Set CODEX_HOME', msg)
        self.assertEqual(len(calls), 2)

    def test_ok_when_codex_home_is_set(self):
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            _finding_27 = _check_codex_cli_config_home(self.project)
            name, status, msg = _finding_27.name, _finding_27.status, _finding_27.message
        self.assertEqual(name, 'codex-cli-config-home')
        self.assertEqual(status, 'OK')
        self.assertIn('CODEX_HOME', msg)

    def test_transportless_daecore_server_returns_fail_even_with_codex_home(self):
        """Regression for the Codex-brick defect: the base [mcp_servers.daecore]
        table (the transport) gone, only the .env sub-table left. Even with
        CODEX_HOME set — the path that used to short-circuit to OK — this must be
        a hard FAIL naming the heal command, because Codex will not launch."""
        cfg = self.home / '.codex' / 'config.toml'
        cfg.write_text(
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '7424'\n",
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            f = _check_codex_cli_config_home(self.project)
        self.assertEqual(f.name, 'codex-cli-config-home')
        self.assertEqual(f.status, 'FAIL')
        self.assertIn('no transport', f.message)
        self.assertIn('daecore setup --host codex', f.message)

    def test_unparseable_codex_config_returns_fail(self):
        cfg = self.home / '.codex' / 'config.toml'
        cfg.write_text(
            '[mcp_servers.daecore]\n'
            'command = "unterminated\n',  # invalid TOML: unterminated string
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            f = _check_codex_cli_config_home(self.project)
        self.assertEqual(f.status, 'FAIL')
        self.assertIn('not valid TOML', f.message)

    def test_stale_relay_path_returns_warn(self):
        cfg = self.home / '.codex' / 'config.toml'
        missing = self.tmp / 'gone' / 'mcp_relay.py'
        cfg.write_text(
            '[mcp_servers.daecore]\n'
            "command = 'python'\n"
            f"args = ['{missing.as_posix()}']\n",
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'CODEX_HOME': str(self.home / '.codex')}, clear=True):
            f = _check_codex_cli_config_home(self.project)
        self.assertEqual(f.status, 'WARN')
        self.assertIn('no longer exists', f.message)


if __name__ == '__main__':
    unittest.main()
