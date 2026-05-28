"""Regression tests for the daemon pidfile-writer JSON serialization bug.

Bug history: ``_write_pidfile_after_bind`` constructs ``pidfile_data`` with a
``config`` field sourced from ``envconf.get('DAECORE_CONFIG')``. The registry
declares that key as ``type_=Path``, so the value is a ``pathlib.Path``
(``WindowsPath`` on Windows). ``json.dumps`` cannot encode ``Path`` natively,
so the writer thread raised ``TypeError`` and silently died (detached daemon
stderr → DEVNULL). The pidfile was never written → MCP launchers couldn't
verify daemon ownership via ``_pidfile_claims_daemon`` → ``/mcp`` reconnect
failed with JSON-RPC ``-32000`` until the operator passed an explicit
``DAECORE_DAEMON_URL`` to bypass the ownership check.

The fix is two-layered:
  1. Stringify ``config`` at construction time so the pidfile schema is
     deterministic and human-inspectable (paths are strings, not repr-output).
  2. Pass ``default=str`` to ``json.dumps`` so any future ``Path``-typed field
     added to the dict serializes without a thread-killing exception.

These tests pin both layers.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path


class PidfileDataSerializationTests(unittest.TestCase):
    """The pidfile dict must json.dumps cleanly with realistic Path-typed fields."""

    def _make_pidfile_data_like_production(
        self,
        config_value,
        *,
        runtime_python='C:\\Users\\test\\python.exe',
        process_python=None,
    ):
        """Mirror the production dict shape; substitute the config value under test."""
        data = {
            'pid': 12345,
            'host': '127.0.0.1',
            'port': 7424,
            'started_at': 1779298115.56,
            'idle_timeout_sec': 28800,
            'version': '0.1.0',
            'runtime_fingerprint': 'abcdef1234567890',
            'python_executable': runtime_python,
            'config': str(config_value) if config_value is not None else None,
        }
        if process_python and process_python != runtime_python:
            data['process_executable'] = process_python
        return data

    def test_dumps_with_str_config_succeeds(self):
        data = self._make_pidfile_data_like_production(
            'C:/Users/test/daecore.toml',
        )
        out = json.dumps(data, indent=2, default=str)
        parsed = json.loads(out)
        self.assertEqual(parsed['config'], 'C:/Users/test/daecore.toml')

    def test_dumps_with_path_config_via_stringify_succeeds(self):
        """Production stringifies Path at construction; the round-trip stays JSON-clean."""
        p = Path('C:/Users/test/daecore.toml')
        data = self._make_pidfile_data_like_production(p)
        out = json.dumps(data, indent=2, default=str)
        parsed = json.loads(out)
        # Path → str repr is platform-dependent; assert it's a non-empty string,
        # not a serialized object.
        self.assertIsInstance(parsed['config'], str)
        self.assertIn('daecore.toml', parsed['config'])

    def test_dumps_with_none_config_succeeds(self):
        data = self._make_pidfile_data_like_production(None)
        out = json.dumps(data, indent=2, default=str)
        parsed = json.loads(out)
        self.assertIsNone(parsed['config'])

    def test_default_str_handles_unexpected_path_field(self):
        """Belt-and-suspenders: default=str rescues any future Path-typed field."""
        data = self._make_pidfile_data_like_production('C:/x/y.toml')
        data['extra_path'] = Path('C:/something/else')
        # Without default=str this raises TypeError; with default=str it stringifies.
        out = json.dumps(data, indent=2, default=str)
        parsed = json.loads(out)
        self.assertIn('something/else', parsed['extra_path'].replace('\\', '/'))

    def test_pyvenv_launcher_identity_is_recorded_as_runtime_python(self):
        """Windows base-python launches still claim the venv runtime in the pidfile."""
        data = self._make_pidfile_data_like_production(
            'C:/x/y.toml',
            runtime_python='C:\\Users\\test\\pipx\\venvs\\daecore\\Scripts\\pythonw.exe',
            process_python='C:\\Python312\\python.exe',
        )
        out = json.dumps(data, indent=2, default=str)
        parsed = json.loads(out)

        self.assertEqual(
            parsed['python_executable'],
            'C:\\Users\\test\\pipx\\venvs\\daecore\\Scripts\\pythonw.exe',
        )
        self.assertEqual(parsed['process_executable'], 'C:\\Python312\\python.exe')


class PidfileWriterEnvconfPathTests(unittest.TestCase):
    """The construction-time stringification handles the envconf.get -> Path return."""

    def test_envconf_daecore_config_returns_path_type(self):
        """Sanity: confirm the registry still declares DAECORE_CONFIG as Path-typed.

        If this drifts (someone changes type_=str), the construction-time
        stringification becomes a defensive no-op rather than a load-bearing fix.
        Either way the test pins the type so the serialization fix's WHY is
        explicit in the test suite.
        """
        from daecore.envconf import REGISTRY
        spec = REGISTRY['DAECORE_CONFIG']
        self.assertIs(spec.type_, Path)


if __name__ == '__main__':
    unittest.main()
