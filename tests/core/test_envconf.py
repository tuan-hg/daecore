"""Tests for :mod:`daecore.envconf` — registry, coercion and defaults."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import envconf  # noqa: E402
from daecore.envconf import EnvCategory, EnvVar, OwnerCategory  # noqa: E402


class EntryStubVarsTests(unittest.TestCase):
    def test_entry_stub_process_vars_are_registered(self):
        # Active plumbing stays registered; the retired re-exec bypass is
        # ignored by the stub and reported as an unknown environment variable.
        with mock.patch.dict(os.environ, {
            'DAECORE_REEXEC': '1',
            'DAECORE_SEED_VENV': 'C:/pipx/venvs/daecore',
            'DAECORE_INSTALL_TRANSACTION_ID': 'completed-uninstall-id',
        }, clear=False):
            unknown = envconf.unknown_env_vars()
        self.assertIn('DAECORE_REEXEC', unknown)
        self.assertNotIn('DAECORE_SEED_VENV', unknown)
        self.assertNotIn('DAECORE_INSTALL_TRANSACTION_ID', unknown)

    def test_internal_relay_process_vars_are_owned_but_not_documented(self):
        spec = envconf.REGISTRY['DAECORE_WMI_SPAWN_COMMAND']
        self.assertIs(spec.owner, OwnerCategory.DAEMON)
        self.assertIs(spec.category, EnvCategory.INTERNAL)


class GetTests(unittest.TestCase):
    def test_returns_default_when_env_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(envconf.get('DAECORE_DAEMON_PORT'), 7424)

    def test_int_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '9999'}, clear=False):
            self.assertEqual(envconf.get('DAECORE_DAEMON_PORT'), 9999)

    def test_bool_coercion_truthy(self):
        for raw in ('1', 'true', 'TRUE', ' True '):
            with mock.patch.dict(os.environ, {'DAECORE_MODELS_READ_ONLY': raw}, clear=False):
                self.assertTrue(envconf.get('DAECORE_MODELS_READ_ONLY'), f'expected truthy for {raw!r}')

    def test_bool_coercion_falsy(self):
        for raw in ('0', 'false', 'FALSE', ' False '):
            with mock.patch.dict(os.environ, {'DAECORE_MODELS_READ_ONLY': raw}, clear=False):
                self.assertFalse(envconf.get('DAECORE_MODELS_READ_ONLY'), f'expected falsy for {raw!r}')

    def test_invalid_booleans_never_choose_a_default(self):
        for name in ('DAECORE_MODELS_READ_ONLY', 'DAECORE_SEARCH_PRELOAD'):
            for raw in ('', ' ', 'yes', 'no', 'on', 'off', 'tru', '2', 'private\nvalue'):
                with self.subTest(name=name, raw=raw), mock.patch.dict(os.environ, {name: raw}):
                    with self.assertRaises(envconf.EnvironmentValueError) as raised:
                        envconf.get(name, default=True)
                    self.assertEqual(str(raised.exception),
                                     f'{name} must be 1, 0, true or false; unset it to use the default')

    def test_all_boolean_defaults_apply_only_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            for name, spec in envconf.REGISTRY.items():
                if spec.type_ is bool:
                    self.assertIs(envconf.get(name), spec.default)

    def test_path_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_HOME': '/tmp/dae'}, clear=False):
            self.assertEqual(envconf.get('DAECORE_HOME'), Path('/tmp/dae'))

    def test_float_coercion(self):
        with mock.patch.dict(os.environ, {'DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC': '0.7'}, clear=False):
            self.assertAlmostEqual(envconf.get('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC'), 0.7)

    def test_empty_string_falls_through_to_default(self):
        with mock.patch.dict(os.environ, {'DAECORE_RERANK_MODE': ''}, clear=False):
            self.assertEqual(envconf.get('DAECORE_RERANK_MODE'), 'replace')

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
    def test_retired_lifetime_and_warmup_vars_are_unregistered(self):
        self.assertNotIn('DAECORE_IDLE_TIMEOUT_SEC', envconf.REGISTRY)
        self.assertNotIn('DAECORE_EAGER_LOAD', envconf.REGISTRY)

    def test_spawn_timeout_default_is_60(self):
        # ONNX cold start can take 30-60s; 15s was insufficient on Windows+OneDrive.
        self.assertEqual(envconf.REGISTRY['DAECORE_SPAWN_TIMEOUT'].default, 60)

    def test_daemon_port_default_is_7424(self):
        self.assertEqual(envconf.REGISTRY['DAECORE_DAEMON_PORT'].default, 7424)

    def test_timeout_hard_exit_default_is_five_seconds(self):
        spec = envconf.REGISTRY['DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC']
        self.assertEqual(spec.default, 5.0)
        self.assertIs(spec.category, EnvCategory.TROUBLESHOOTING)

    def test_retired_cli_environment_switches_are_reported_as_unknown(self):
        retired = {'DAECORE_DEBUG': '1', 'DAECORE_SHOW_DEV': '1'}
        with mock.patch.dict(os.environ, retired, clear=True):
            self.assertEqual(envconf.unknown_env_vars(), sorted(retired))


class RegistryShapeTests(unittest.TestCase):
    def test_at_least_30_entries(self):
        self.assertGreaterEqual(len(envconf.REGISTRY), 30)

    def test_every_entry_has_description(self):
        for name, spec in envconf.REGISTRY.items():
            self.assertTrue(spec.description, f'{name} has empty description')

    def test_every_entry_category_is_enum(self):
        for name, spec in envconf.REGISTRY.items():
            self.assertIsInstance(spec.category, EnvCategory, f'{name} has non-enum category')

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


if __name__ == '__main__':
    unittest.main()
