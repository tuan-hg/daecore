"""Tests for :mod:`daecore.envconf` — registry + coercion + 5 hardening patches."""
from __future__ import annotations

import os
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import envconf  # noqa: E402
from daecore.envconf import EnvVar, OwnerCategory  # noqa: E402


class EntryStubVarsTests(unittest.TestCase):
    def test_entry_stub_process_vars_are_registered(self):
        # The entry stub sets these on every redirected child; the env-vars
        # doctor check must never flag daecore's own process plumbing as an
        # unknown variable.
        with mock.patch.dict(os.environ, {
            'DAECORE_REEXEC': '1',
            'DAECORE_SEED_VENV': 'C:/pipx/venvs/daecore',
            'DAECORE_INSTALL_TRANSACTION_ID': 'completed-uninstall-id',
        }, clear=False):
            unknown = envconf.unknown_env_vars()
        self.assertNotIn('DAECORE_REEXEC', unknown)
        self.assertNotIn('DAECORE_SEED_VENV', unknown)
        self.assertNotIn('DAECORE_INSTALL_TRANSACTION_ID', unknown)


class GetTests(unittest.TestCase):
    def test_returns_default_when_env_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(envconf.get('DAECORE_DAEMON_PORT'), 7424)

    def test_int_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '9999'}, clear=False):
            self.assertEqual(envconf.get('DAECORE_DAEMON_PORT'), 9999)

    def test_bool_coercion_truthy(self):
        # Pick a bool-typed registry entry. DAECORE_RESULT_CACHE defaults True.
        for raw in ('1', 'true', 'yes', 'on', 'TRUE', 'On'):
            with mock.patch.dict(os.environ, {'DAECORE_PARAPHRASE_ROUTE': raw}, clear=False):
                self.assertTrue(envconf.get('DAECORE_PARAPHRASE_ROUTE'), f'expected truthy for {raw!r}')

    def test_bool_coercion_falsy(self):
        for raw in ('0', 'false', 'no', 'off'):
            with mock.patch.dict(os.environ, {'DAECORE_PARAPHRASE_ROUTE': raw}, clear=False):
                self.assertFalse(envconf.get('DAECORE_PARAPHRASE_ROUTE'), f'expected falsy for {raw!r}')

    def test_bool_coercion_empty_string_returns_default(self):
        # Empty string is treated as unset → registry default applies (True here).
        with mock.patch.dict(os.environ, {'DAECORE_PARAPHRASE_ROUTE': ''}, clear=False):
            self.assertTrue(envconf.get('DAECORE_PARAPHRASE_ROUTE'))

    def test_path_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_HOME': '/tmp/dae'}, clear=False):
            self.assertEqual(envconf.get('DAECORE_HOME'), Path('/tmp/dae'))

    def test_float_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_RERANK_FUNCWORD_THRESHOLD': '0.7'}, clear=False):
            self.assertAlmostEqual(envconf.get('DAECORE_RERANK_FUNCWORD_THRESHOLD'), 0.7)

    def test_empty_string_falls_through_to_default(self):
        with mock.patch.dict(os.environ, {'DAECORE_BUNDLE_REGISTRY_OWNER': ''}, clear=False):
            self.assertEqual(envconf.get('DAECORE_BUNDLE_REGISTRY_OWNER'), 'tuan-hg')

    def test_unregistered_name_raises_key_error(self):
        with self.assertRaises(KeyError):
            envconf.get('DAECORE_DOES_NOT_EXIST')


class UnknownEnvVarsTests(unittest.TestCase):
    def test_returns_empty_when_only_registered(self):
        with mock.patch.dict(os.environ, {'DAECORE_HOME': '/tmp'}, clear=True):
            self.assertEqual(envconf.unknown_env_vars(), [])

    def test_returns_unknown_keys(self):
        with mock.patch.dict(os.environ, {'DAECORE_TYPO': 'x'}, clear=True):
            self.assertEqual(envconf.unknown_env_vars(), ['DAECORE_TYPO'])

    def test_ignores_non_daecore_keys(self):
        with mock.patch.dict(os.environ, {'PATH': '/usr/bin'}, clear=True):
            self.assertEqual(envconf.unknown_env_vars(), [])


class DaemonDefaultsTests(unittest.TestCase):
    def test_spawn_timeout_default_is_60(self):
        # ONNX cold start can take 30-60s; 15s was insufficient on Windows+OneDrive.
        self.assertEqual(envconf.REGISTRY['DAECORE_SPAWN_TIMEOUT'].default, 60)

    def test_daemon_port_default_is_7424(self):
        self.assertEqual(envconf.REGISTRY['DAECORE_DAEMON_PORT'].default, 7424)

    def test_mcp_tool_timeout_default_is_below_codex_client_timeout(self):
        # 30s + the relay's 15s read buffer = 45s, still under the ~60s MCP client
        # read timeout, so the daemon's own timeout error always arrives first.
        self.assertEqual(envconf.REGISTRY['DAECORE_MCP_TOOL_TIMEOUT_SEC'].default, 30.0)
        self.assertLess(envconf.REGISTRY['DAECORE_MCP_TOOL_TIMEOUT_SEC'].default, 60.0)


class RegistryShapeTests(unittest.TestCase):
    def test_at_least_30_entries(self):
        self.assertGreaterEqual(len(envconf.REGISTRY), 30)

    def test_every_entry_has_description(self):
        for name, spec in envconf.REGISTRY.items():
            self.assertTrue(spec.description, f'{name} has empty description')

    def test_every_entry_owner_is_enum(self):
        for name, spec in envconf.REGISTRY.items():
            self.assertIsInstance(spec.owner, OwnerCategory, f'{name} has non-enum owner')


# === Default-vs-type validation at construction ===


class EnvVarTypeValidationTests(unittest.TestCase):
    def test_envvar_rejects_mistyped_int_default(self):
        with self.assertRaises(TypeError):
            EnvVar('DAECORE_X', int, 'abc', 'bogus', OwnerCategory.SEARCH)

    def test_envvar_rejects_mistyped_path_default(self):
        with self.assertRaises(TypeError):
            EnvVar('DAECORE_X', Path, 'a string is not a Path', 'bogus', OwnerCategory.SEARCH)

    def test_envvar_accepts_none_default_for_any_type(self):
        # None means "no default — caller's burden"; no type check applies.
        EnvVar('DAECORE_X', int, None, 'fine', OwnerCategory.SEARCH)
        EnvVar('DAECORE_X', Path, None, 'fine', OwnerCategory.SEARCH)


# === OwnerCategory enum coverage ===


class OwnerCategoryTests(unittest.TestCase):
    def test_owner_categories_in_registry_are_subset_of_enum(self):
        expected = set(OwnerCategory)
        actual = {spec.owner for spec in envconf.REGISTRY.values()}
        self.assertLessEqual(actual, expected, f'unknown owners in registry: {actual - expected}')


# === REGISTRY is read-only via MappingProxyType ===


class RegistryReadOnlyTests(unittest.TestCase):
    def test_registry_assignment_raises(self):
        with self.assertRaises(TypeError):
            envconf.REGISTRY['DAECORE_HACK'] = None  # type: ignore[index]

    def test_registry_deletion_raises(self):
        with self.assertRaises(TypeError):
            del envconf.REGISTRY['DAECORE_HOME']  # type: ignore[attr-defined]


# === DeprecationWarning on deprecated-in-use ===


class DeprecationWarningTests(unittest.TestCase):
    def test_get_warns_when_deprecated_var_set_in_env(self):
        deprecated = [n for n, s in envconf.REGISTRY.items() if s.deprecated]
        if not deprecated:
            self.skipTest('no deprecated entries in current registry')
        name = deprecated[0]
        with mock.patch.dict(os.environ, {name: 'x'}, clear=False):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                envconf.get(name)
            depr = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertTrue(depr, f'expected DeprecationWarning for {name}, got {[w.category for w in caught]}')

    def test_get_does_not_warn_for_active_var(self):
        with mock.patch.dict(os.environ, {'DAECORE_USE_GPU': '1'}, clear=False):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                envconf.get('DAECORE_USE_GPU')
            depr = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertFalse(depr, f'unexpected DeprecationWarning: {[str(w.message) for w in depr]}')


# === List coercion (comma-split) ===


class ListCoercionTests(unittest.TestCase):
    def test_list_basic(self):
        self.assertEqual(envconf._coerce('a,b,c', list), ['a', 'b', 'c'])

    def test_list_strips_whitespace(self):
        self.assertEqual(envconf._coerce(' a , b , c ', list), ['a', 'b', 'c'])

    def test_list_empty_input(self):
        self.assertEqual(envconf._coerce('', list), [])


if __name__ == '__main__':
    unittest.main()
