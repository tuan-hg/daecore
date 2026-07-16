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
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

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
        home_patch = mock.patch('daecore.paths.home', return_value=self._tmp)
        home_patch.start()
        self.addCleanup(home_patch.stop)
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
        captured = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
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
            self.assertIs(captured.get('create'), True)
            self.assertIs(captured.get('existing_store'), False)
        finally:
            sqlcipher_keystore.resolve_key = original

    def test_existing_encrypted_store_refuses_to_mint_replacement_key(self) -> None:
        from daecore.cli import daemon_commands
        from daecore.security import sqlcipher_keystore
        from daecore.security.home_identity import home_id_path
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError

        store = self._tmp / 'projects' / 'p' / 'store.enc'
        store.parent.mkdir(parents=True)
        store.write_bytes(b'encrypted-store-placeholder')
        set_calls = []
        fake_keyring = types.SimpleNamespace(
            get_password=lambda _service, _account: None,
            set_password=lambda *args: set_calls.append(args),
        )

        with mock.patch.dict(sys.modules, {'keyring': fake_keyring}), mock.patch.object(
            sqlcipher_keystore, '_try_tpm_backend', return_value=None,
        ):
            with self.assertRaisesRegex(
                KeystoreUnavailableError,
                'existing encrypted store was found',
            ):
                daemon_commands.bootstrap_master_key(_config_with(True))

        self.assertEqual(set_calls, [])
        self.assertFalse(home_id_path().exists())
        self.assertFalse(any(self._tmp.glob('.keystore/*.sealed')))

    def test_relocated_store_blocks_mint_even_when_system_home_is_empty(self) -> None:
        # Regression test: the artifact probe used to check only
        # paths.home() (the system home). A store relocated via
        # DAECORE_MEMORY_HOME / config.memory_root lives under
        # effective_home(config) instead, which can be a different
        # directory. Checking only the system home made a relocated
        # store invisible, so bootstrap saw "no artifacts", passed
        # create=True, and would mint a fresh key over the relocated
        # store -- making it permanently unreadable. Here self._tmp (the
        # patched system home) stays completely empty; the store exists
        # only under a separate directory reachable through
        # config.memory_root.
        from daecore.cli import daemon_commands
        from daecore.security import sqlcipher_keystore
        from daecore.security.home_identity import home_id_path
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError

        with tempfile.TemporaryDirectory(prefix='daecore-ecs-relocated-') as relocated_dir:
            relocated = Path(relocated_dir)
            store = relocated / 'projects' / 'p' / 'store.enc'
            store.parent.mkdir(parents=True)
            store.write_bytes(b'encrypted-store-placeholder')

            config = types.SimpleNamespace(
                security=types.SimpleNamespace(encrypt_at_rest=True),
                # Mirrors the loader's own convention (memory_root =
                # <home>/memory), so effective_home(config) resolves back
                # to `relocated` -- the directory that actually holds
                # `projects/p/store.enc`.
                memory_root=relocated / 'memory',
            )
            set_calls = []
            fake_keyring = types.SimpleNamespace(
                get_password=lambda _service, _account: None,
                set_password=lambda *args: set_calls.append(args),
            )

            with mock.patch.dict(sys.modules, {'keyring': fake_keyring}), mock.patch.object(
                sqlcipher_keystore, '_try_tpm_backend', return_value=None,
            ):
                with self.assertRaisesRegex(
                    KeystoreUnavailableError,
                    'existing encrypted store was found',
                ):
                    daemon_commands.bootstrap_master_key(config)

            # No mint side effect anywhere -- the relocated store's
            # presence must block minting, not just be logged.
            self.assertEqual(set_calls, [])
            self.assertFalse(home_id_path().exists())
            self.assertFalse(any(self._tmp.glob('.keystore/*.sealed')))

    def test_encrypted_artifacts_present_fails_closed_on_enumeration_error(self) -> None:
        # An OSError while globbing a probe root (permissions, transient
        # I/O, a path segment that is a file instead of a directory, ...)
        # must be treated as "artifacts present", never as "continue to
        # the next probe" -- refusing to mint over a store this function
        # could not positively rule out is the safe default.
        from daecore.security.keys import encrypted_artifacts_present

        class _ExplodingHome:
            """Path-like stand-in whose glob() always raises, regardless
            of which probe root/pattern combination is tried."""

            def __truediv__(self, _other):
                return self

            def exists(self):
                return False

            def glob(self, _pattern):
                raise OSError('simulated enumeration failure')

        self.assertTrue(encrypted_artifacts_present(_ExplodingHome()))

    def test_fresh_encrypted_home_mints_key_and_identity(self) -> None:
        from daecore.cli import daemon_commands
        from daecore.security import sqlcipher_keystore
        from daecore.security.home_identity import home_id_path

        values = {}
        set_calls = []

        def get_password(service, account):
            return values.get((service, account))

        def set_password(service, account, password):
            set_calls.append((service, account, password))
            values[(service, account)] = password

        fake_keyring = types.SimpleNamespace(
            get_password=get_password,
            set_password=set_password,
        )

        with mock.patch.dict(sys.modules, {'keyring': fake_keyring}), mock.patch.object(
            sqlcipher_keystore, '_try_tpm_backend', return_value=None,
        ):
            key = daemon_commands.bootstrap_master_key(_config_with(True))

        self.assertIsNotNone(key)
        self.assertEqual(len(key), 32)
        self.assertEqual(len(set_calls), 1)
        self.assertTrue(home_id_path().exists())

    def test_fresh_home_mints_when_relocated_memory_root_is_also_empty(self) -> None:
        # Complement to test_relocated_store_blocks_mint_even_when_system_
        # home_is_empty: the system home (self._tmp) and the relocated
        # effective home are two genuinely DIFFERENT directories, both
        # empty. The dual-home probe must OR two absences into an
        # absence, not a false "existing store" positive -- a normal
        # fresh install pointed at a relocated memory root must still be
        # able to mint its first key.
        from daecore.cli import daemon_commands
        from daecore.security import sqlcipher_keystore
        from daecore.security.home_identity import home_id_path

        with tempfile.TemporaryDirectory(prefix='daecore-ecs-fresh-relocated-') as relocated_dir:
            relocated = Path(relocated_dir)
            config = types.SimpleNamespace(
                security=types.SimpleNamespace(encrypt_at_rest=True),
                memory_root=relocated / 'memory',
            )
            values = {}
            set_calls = []

            def get_password(service, account):
                return values.get((service, account))

            def set_password(service, account, password):
                set_calls.append((service, account, password))
                values[(service, account)] = password

            fake_keyring = types.SimpleNamespace(
                get_password=get_password,
                set_password=set_password,
            )

            with mock.patch.dict(sys.modules, {'keyring': fake_keyring}), mock.patch.object(
                sqlcipher_keystore, '_try_tpm_backend', return_value=None,
            ):
                key = daemon_commands.bootstrap_master_key(config)

            self.assertIsNotNone(key)
            self.assertEqual(len(key), 32)
            self.assertEqual(len(set_calls), 1)
            self.assertTrue(home_id_path().exists())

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

    def test_existing_store_rejects_wrong_resolved_master_key(self) -> None:
        from daecore.security.keys import (
            derive_project_key,
            validate_master_key_against_existing_artifacts,
        )
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        from daecore.storage.encrypted import open_encrypted_db

        project_dir = self._tmp / 'projects' / 'p1'
        store_path = project_dir / 'store.enc'
        correct_master = bytes(range(32))
        conn = open_encrypted_db(
            store_path,
            derive_project_key(correct_master, 'p1'),
            durability='full',
        )
        try:
            conn.execute('CREATE TABLE proof (value TEXT)')
            conn.execute("INSERT INTO proof VALUES ('ok')")
            conn.commit()
        finally:
            conn.close()

        config = types.SimpleNamespace(
            memory_root=self._tmp / 'memory',
            index_path=self._tmp / 'index.db',
        )
        with self.assertRaisesRegex(
            KeystoreUnavailableError,
            'rejected the resolved master key',
        ):
            validate_master_key_against_existing_artifacts(
                config,
                b'x' * 32,
            )

        validate_master_key_against_existing_artifacts(config, correct_master)

    def test_existing_encrypted_index_rejects_wrong_resolved_master_key(self) -> None:
        from daecore.security.keys import (
            derive_index_key,
            validate_master_key_against_existing_artifacts,
        )
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.index_key import mark_index_encrypted

        index_path = self._tmp / 'index.db'
        correct_master = bytes(reversed(range(32)))
        conn = open_encrypted_db(
            index_path,
            derive_index_key(correct_master),
            durability='full',
        )
        try:
            conn.execute('CREATE TABLE proof (value TEXT)')
            conn.execute("INSERT INTO proof VALUES ('ok')")
            conn.commit()
        finally:
            conn.close()
        mark_index_encrypted(index_path)

        config = types.SimpleNamespace(
            memory_root=self._tmp / 'memory',
            index_path=index_path,
        )
        with self.assertRaisesRegex(
            KeystoreUnavailableError,
            'rejected the resolved master key',
        ):
            validate_master_key_against_existing_artifacts(
                config,
                b'y' * 32,
            )

        validate_master_key_against_existing_artifacts(config, correct_master)

    def test_serve_keeps_diagnostic_plane_for_relocated_store_with_missing_key(
        self,
    ) -> None:
        from daecore.cli import daemon_commands
        from daecore.security import lock_state
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError

        relocated = self._tmp / 'relocated'
        relocated_store = relocated / 'projects' / 'default' / 'store.enc'
        relocated_store.parent.mkdir(parents=True)
        relocated_store.write_bytes(b'encrypted-store-placeholder')
        config = types.SimpleNamespace(
            index_path=self._tmp / 'index.db',
            memory_root=relocated / 'memory',
            security=types.SimpleNamespace(encrypt_at_rest=True),
        )
        args = types.SimpleNamespace(
            host='127.0.0.1',
            port=0,
            idle_timeout_sec=0,
            pidfile=str(self._tmp / 'daemon.pid'),
            allow_remote=False,
            config=None,
        )
        lease = mock.MagicMock()
        missing = KeystoreUnavailableError('test key unavailable')
        lock_state.clear_locked()
        try:
            with mock.patch.object(
                daemon_commands, '_check_singleton', return_value=None,
            ), mock.patch.object(
                daemon_commands, '_load_daemon_config', return_value=config,
            ), mock.patch.object(
                daemon_commands, '_ensure_daemon_store_filesystems', return_value=None,
            ), mock.patch.object(
                daemon_commands, 'bootstrap_master_key', side_effect=missing,
            ), mock.patch(
                'daecore.daemon.lock.acquire_exclusive',
                side_effect=lambda _path: nullcontext(),
            ), mock.patch.object(
                daemon_commands, '_start_heartbeat', return_value=None,
            ), mock.patch.object(
                daemon_commands, '_start_scheduler',
            ) as scheduler, mock.patch.object(
                daemon_commands, '_start_reconciler_loop',
            ) as reconciler, mock.patch.object(
                daemon_commands, '_start_convergence_executor',
            ) as convergence, mock.patch(
                'threading.Thread',
            ) as thread, mock.patch(
                'daecore.server.run_http', return_value=None,
            ) as run_http:
                rc = daemon_commands._cmd_serve_with_lifecycle_lease(
                    args,
                    startup_lease=lease,
                )

            self.assertIsNone(rc)
            self.assertTrue(lock_state.snapshot().locked)
            run_http.assert_called_once_with(host='127.0.0.1', port=0)
            scheduler.assert_not_called()
            reconciler.assert_not_called()
            convergence.assert_not_called()
            # Only the pidfile publisher is constructed. Model warmup is not.
            self.assertEqual(thread.call_count, 1)
        finally:
            lock_state.clear_locked()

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
