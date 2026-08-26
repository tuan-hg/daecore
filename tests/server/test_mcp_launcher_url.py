"""Tests for mcp_launcher URL normalisation — _ensure_mcp_path and
_resolve_daemon_url explicit-URL branch.

Pins the fix: DAECORE_DAEMON_URL=http://127.0.0.1:7424 (no /mcp path) must
not cause a 404 by POSTing to '/'. The _ensure_mcp_path helper appends /mcp
when the URL's path is empty or root; it leaves non-root paths alone so
operator-proxied endpoints such as /v1/mcp are respected.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_launcher(tmp_home: Path):
    """Load mcp_launcher as an isolated module, pointing DAECORE_HOME at tmp_home."""
    old_cwd = Path.cwd()
    old_env = os.environ.get("DAECORE_HOME")
    os.environ["DAECORE_HOME"] = str(tmp_home)
    spec = importlib.util.spec_from_file_location("mcp_launcher_url_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
        if old_env is None:
            os.environ.pop("DAECORE_HOME", None)
        else:
            os.environ["DAECORE_HOME"] = old_env
    return module


class EnsureMcpPathTests(unittest.TestCase):
    """Unit tests for _ensure_mcp_path — no I/O, pure string transformation."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.mkdtemp()
        cls.launcher = _load_launcher(Path(cls._tmp))

    def test_url_without_path_gets_mcp_appended(self):
        result = self.launcher._ensure_mcp_path('http://127.0.0.1:7424')
        self.assertEqual(result, 'http://127.0.0.1:7424/mcp')

    def test_url_with_root_path_gets_mcp_appended(self):
        result = self.launcher._ensure_mcp_path('http://127.0.0.1:7424/')
        self.assertEqual(result, 'http://127.0.0.1:7424/mcp')

    def test_url_with_mcp_path_unchanged(self):
        result = self.launcher._ensure_mcp_path('http://127.0.0.1:7424/mcp')
        self.assertEqual(result, 'http://127.0.0.1:7424/mcp')

    def test_url_with_custom_path_unchanged(self):
        # Operator may proxy MCP under /v1/mcp etc. — respect their intent.
        result = self.launcher._ensure_mcp_path('http://127.0.0.1:7424/v1/mcp')
        self.assertEqual(result, 'http://127.0.0.1:7424/v1/mcp')

    def test_url_with_non_mcp_subpath_unchanged(self):
        result = self.launcher._ensure_mcp_path('http://10.0.0.5:9000/proxy/daecore')
        self.assertEqual(result, 'http://10.0.0.5:9000/proxy/daecore')

    def test_preserves_host_and_port_after_normalisation(self):
        result = self.launcher._ensure_mcp_path('http://192.168.1.10:8080')
        self.assertIn('192.168.1.10', result)
        self.assertIn('8080', result)
        self.assertTrue(result.endswith('/mcp'))


class HealthIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.launcher = _load_launcher(Path(tempfile.mkdtemp()))

    def test_health_requires_one_positive_integer_process_id(self):
        for pid in (None, True, 0, -1, '4321'):
            with self.subTest(pid=pid):
                self.assertFalse(self.launcher._health_claims_daecore({
                    'pid': pid,
                    'version': '0.2.0',
                    'drain': {'state': 'active'},
                }))

    def test_protocol_identity_rejects_a_boolean_version(self):
        with mock.patch.object(
            self.launcher, '_current_protocol_version', return_value=1,
        ):
            self.assertFalse(self.launcher._protocol_version_matches(True))


class ResolveDaemonUrlExplicitTests(unittest.TestCase):
    """_resolve_daemon_url with DAECORE_DAEMON_URL set — normalization applied."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.mkdtemp()
        cls.launcher = _load_launcher(Path(cls._tmp))

    def test_explicit_url_without_path_resolves_to_mcp(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_URL': 'http://127.0.0.1:7424'}, clear=False):
            url, host, port, is_explicit = self.launcher._resolve_daemon_url()
        self.assertEqual(url, 'http://127.0.0.1:7424/mcp')
        self.assertEqual(host, '127.0.0.1')
        self.assertEqual(port, 7424)
        self.assertTrue(is_explicit)

    def test_explicit_url_with_root_path_resolves_to_mcp(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_URL': 'http://127.0.0.1:7424/'}, clear=False):
            url, host, port, is_explicit = self.launcher._resolve_daemon_url()
        self.assertEqual(url, 'http://127.0.0.1:7424/mcp')
        self.assertTrue(is_explicit)

    def test_explicit_url_with_mcp_path_unchanged(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_URL': 'http://127.0.0.1:7424/mcp'}, clear=False):
            url, host, port, is_explicit = self.launcher._resolve_daemon_url()
        self.assertEqual(url, 'http://127.0.0.1:7424/mcp')
        self.assertTrue(is_explicit)

    def test_explicit_url_with_custom_path_unchanged(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_URL': 'http://127.0.0.1:7424/v1/mcp'}, clear=False):
            url, host, port, is_explicit = self.launcher._resolve_daemon_url()
        self.assertEqual(url, 'http://127.0.0.1:7424/v1/mcp')
        self.assertTrue(is_explicit)

    def test_no_explicit_url_falls_back_to_pidfile_or_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_DAEMON_URL', None)
            url, host, port, is_explicit = self.launcher._resolve_daemon_url()
        self.assertFalse(is_explicit)
        self.assertIn('/mcp', url)

if __name__ == '__main__':
    unittest.main()
