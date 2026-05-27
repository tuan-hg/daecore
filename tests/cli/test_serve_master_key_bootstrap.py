"""Tests for bootstrap_master_key and derive_project_key.

Tests directly exercise the cmd_serve helpers without spinning up the
daemon: monkeypatch resolve_key, drive the bootstrap helper, assert the
in-process key cache populates and is lazy/deterministic.
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _config_with(encrypt: bool):
    """Build a minimal config namespace exposing security.encrypt_at_rest."""
    return types.SimpleNamespace(
        security=types.SimpleNamespace(encrypt_at_rest=encrypt),
    )


class BootstrapMasterKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        # Every test uses its own tempdir so DAECORE_HOME is isolated
        # from the operator's live ~/.daecore.
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        # Reset the module-level project key cache so a previous test
        # cannot poison this one.
        from daecore.cli.daemon_commands import _PROJECT_KEY_CACHE
        _PROJECT_KEY_CACHE.clear()

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)
        from daecore.cli.daemon_commands import _PROJECT_KEY_CACHE
        _PROJECT_KEY_CACHE.clear()

    def test_bootstrap_fetches_key_from_keystore(self) -> None:
        from daecore.cli import daemon_commands
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )
        sentinel_key = bytes(range(32))

        def fake_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_key,
            )

        # Monkeypatch the module-level resolve_key import inside the
        # bootstrap helper.
        from daecore.security import sqlcipher_keystore
        original = sqlcipher_keystore.resolve_key
        sqlcipher_keystore.resolve_key = fake_resolve
        try:
            key = daemon_commands.bootstrap_master_key(_config_with(True))
            self.assertEqual(key, sentinel_key)
        finally:
            sqlcipher_keystore.resolve_key = original

    def test_bootstrap_refuses_on_keystore_unavailable(self) -> None:
        from daecore.cli import daemon_commands
        from daecore.security import sqlcipher_keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreUnavailableError,
        )

        def fake_resolve(**kwargs):
            raise KeystoreUnavailableError(
                'F-encstore-machine-derived-tier-refused: synthetic test'
            )

        original = sqlcipher_keystore.resolve_key
        sqlcipher_keystore.resolve_key = fake_resolve
        try:
            with self.assertRaises(KeystoreUnavailableError):
                daemon_commands.bootstrap_master_key(_config_with(True))
        finally:
            sqlcipher_keystore.resolve_key = original

    def test_bootstrap_no_op_when_encryption_disabled(self) -> None:
        # Sanity: when [security].encrypt_at_rest is False the bootstrap
        # returns None without invoking resolve_key. This is the path
        # that keeps the 2226-test baseline green during the cluster α
        # landing window.
        from daecore.cli import daemon_commands
        sentinel: dict[str, int] = {'calls': 0}

        from daecore.security import sqlcipher_keystore

        def fake_resolve(**kwargs):
            sentinel['calls'] += 1
            from daecore.security.sqlcipher_keystore import (
                KeystoreBackend,
                KeystoreVerdict,
            )
            return KeystoreVerdict(
                backend=KeystoreBackend.MACHINE_DERIVED,
                key=b'x' * 32,
            )

        original = sqlcipher_keystore.resolve_key
        sqlcipher_keystore.resolve_key = fake_resolve
        try:
            key = daemon_commands.bootstrap_master_key(_config_with(False))
        finally:
            sqlcipher_keystore.resolve_key = original
        self.assertIsNone(key)
        self.assertEqual(sentinel['calls'], 0)

    def test_lazy_project_key_derivation(self) -> None:
        from daecore.cli.daemon_commands import _PROJECT_KEY_CACHE
        master = bytes(range(32))
        _PROJECT_KEY_CACHE.set_master(master)
        first = _PROJECT_KEY_CACHE.get_project_key('demo-project')
        second = _PROJECT_KEY_CACHE.get_project_key('demo-project')
        self.assertEqual(first, second)
        self.assertEqual(len(first), 32)
        # Different project id → different derived key (salt is the id).
        other = _PROJECT_KEY_CACHE.get_project_key('other-project')
        self.assertNotEqual(first, other)

    def test_project_key_derivation_deterministic(self) -> None:
        from daecore.cli.daemon_commands import (
            _PROJECT_KEY_CACHE,
            derive_project_key,
        )
        master = bytes([7] * 32)
        # Same (master, project_id) → same 32-byte derivation, every
        # call, every process, every restart. The daemon restart story
        # depends on this — no persisted intermediary.
        direct = derive_project_key(master, 'p1')
        _PROJECT_KEY_CACHE.set_master(master)
        cached_first = _PROJECT_KEY_CACHE.get_project_key('p1')
        # Round-trip via a fresh cache must produce the same bytes.
        _PROJECT_KEY_CACHE.clear()
        _PROJECT_KEY_CACHE.set_master(master)
        cached_second = _PROJECT_KEY_CACHE.get_project_key('p1')
        self.assertEqual(direct, cached_first)
        self.assertEqual(cached_first, cached_second)
        self.assertEqual(len(direct), 32)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
