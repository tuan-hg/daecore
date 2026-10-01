"""Tests for the daemon-global encrypted meta-store (``meta.enc``)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytestmark = [pytest.mark.usefixtures('canonical_store_authority'), pytest.mark.ci]


class MetaStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xaa' * 32

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # Key derivation + schema
    # ------------------------------------------------------------------

    def test_derive_meta_key_deterministic(self) -> None:
        """Same master must always yield the same meta key."""
        from daecore.security.key_material import derive_meta_key
        k1 = derive_meta_key(self._master)
        k2 = derive_meta_key(self._master)
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 32)

    def test_existing_v1_meta_store_uses_immutable_key_derivation(self) -> None:
        """A vocabulary rename must not change the persisted v1 key."""
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        from daecore.storage.database.encrypted import open_encrypted_db
        from daecore.storage.encrypted_meta_schema import init_encrypted_meta_schema
        from daecore.storage.meta_store import open_meta_store

        original_v1_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b'meta-store',
            info=b'daecore-archon-meta-key-v1',
        ).derive(self._master)
        conn = open_encrypted_db(self._tmp / 'meta.enc', original_v1_key)
        try:
            init_encrypted_meta_schema(conn)
        finally:
            conn.close()

        store = open_meta_store(self._tmp, self._master)
        try:
            self.assertEqual(store.assurance_ledger().events(), ())
        finally:
            store.close()

    def test_derive_meta_key_differs_from_project_key(self) -> None:
        """Meta key and project key must NOT collide for the same master.

        Distinct HKDF salts (``meta-store`` vs project dir name) +
        distinct info strings guarantee non-collision; the test pins
        the invariant against an accidental future refactor that
        unifies the two derivations.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.security.key_material import derive_meta_key
        meta_key = derive_meta_key(self._master)
        # Project id 'meta-store' is deliberately chosen to maximize
        # collision risk in case a future refactor reused the salt.
        project_key = derive_project_key(self._master, 'meta-store')
        self.assertNotEqual(meta_key, project_key)

    def test_open_meta_store_creates_meta_enc(self) -> None:
        """``open_meta_store`` materializes ``meta.enc`` on first access."""
        from daecore.storage.meta_store import META_STORE_FILENAME, open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            # Force connection open + schema init.
            store.assurance_ledger().head()
            self.assertEqual(store._connection().execute('PRAGMA synchronous').fetchone()[0], 2)
            store_path = self._tmp / META_STORE_FILENAME
            self.assertTrue(
                store_path.exists(),
                f'expected {store_path} to exist after first read',
            )
        finally:
            store.close()

    def test_strict_open_does_not_provision_a_missing_meta_store(self) -> None:
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(
            self._tmp,
            self._master,
            allow_provision=False,
        )
        try:
            with self.assertRaises(FileNotFoundError):
                store.assurance_ledger().head()
            self.assertFalse((self._tmp / "meta.enc").exists())
        finally:
            store.close()

    def test_interrupted_first_provisioning_retries_only_an_empty_store(self) -> None:
        from daecore.security.key_material import derive_meta_key
        from daecore.storage.database.encrypted import open_encrypted_db
        from daecore.storage.meta_store import open_meta_store

        interrupted = open_encrypted_db(
            self._tmp / "meta.enc",
            derive_meta_key(self._master),
        )
        interrupted.close()

        store = open_meta_store(self._tmp, self._master)
        try:
            self.assertEqual(store.assurance_ledger().events(), ())
        finally:
            store.close()

    def test_existing_schema_version_is_validated_without_self_heal(self) -> None:
        from daecore.security.key_material import derive_meta_key
        from daecore.storage.database.encrypted import open_encrypted_db
        from daecore.storage.encrypted_meta_schema import (
            EncryptedMetaSchemaMismatchError,
        )
        from daecore.storage.meta_store import (
            open_meta_store,
        )

        store = open_meta_store(self._tmp, self._master)
        store.assurance_ledger().head()
        store.close()

        conn = open_encrypted_db(
            self._tmp / 'meta.enc',
            derive_meta_key(self._master),
        )
        try:
            conn.execute(
                "UPDATE daecore_meta SET value = '99' "
                "WHERE key = 'encrypted_meta_schema_version'"
            )
            conn.commit()
        finally:
            conn.close()

        drifted = open_meta_store(self._tmp, self._master)
        try:
            with self.assertRaises(EncryptedMetaSchemaMismatchError):
                drifted.assurance_ledger().head()
        finally:
            drifted.close()

        verify = open_encrypted_db(
            self._tmp / 'meta.enc',
            derive_meta_key(self._master),
            mode='recovery-ro',
        )
        try:
            row = verify.execute(
                "SELECT value FROM daecore_meta "
                "WHERE key = 'encrypted_meta_schema_version'"
            ).fetchone()
            self.assertEqual(str(row[0]), '99')
        finally:
            verify.close()

    def test_fs_refusal_stays_typed_and_does_not_create_meta_home(self) -> None:
        from daecore.storage import meta_store
        from daecore.storage.database.fs_safety import StoreFsUnsafeError

        unsafe_home = self._tmp / 'unsafe-meta-home'
        with patch.object(
            meta_store,
            'open_encrypted_db',
            side_effect=StoreFsUnsafeError('rule=drive-remote'),
        ):
            store = meta_store.MetaStore(unsafe_home, b'k' * 32)
            with self.assertRaisesRegex(
                StoreFsUnsafeError,
                'meta-store.*rule=drive-remote',
            ):
                store.assurance_ledger().head()

        self.assertFalse(unsafe_home.exists())

    def test_signed_checkpoint_and_merkle_boundary_round_trip(self) -> None:
        from daecore.assurance.events import AssuranceEventType
        from daecore.assurance.integrity.transparency import (
            derive_signing_seed,
            write_signed_checkpoint,
        )
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            ledger = store.assurance_ledger()
            ledger.append(
                AssuranceEventType.DECISION_COMMITTED,
                {'decision_kind': 'checkpoint-test', 'outcome': 'accepted'},
                correlation_id='checkpoint-test',
            )
            checkpoint = write_signed_checkpoint(
                meta_store=store,
                ledger=ledger,
                signing_seed=derive_signing_seed(self._master),
                checkpoint_id='ckpt-001',
            )

            self.assertEqual(store.latest_checkpoint(), checkpoint)
            root = store.read_merkle_root('assurance_ledger')
            self.assertIsNotNone(root)
            self.assertEqual(root['row_count'], 1)
            self.assertEqual(
                root['merkle_root'],
                checkpoint['segment_hashes']['assurance_ledger'],
            )
        finally:
            store.close()

    def test_checkpoint_seal_holds_the_shared_connection_lock(self) -> None:
        from daecore.storage.meta_store import MetaStore

        store = MetaStore(self._tmp, b"k" * 32)
        lock_owned: list[bool] = []

        class Connection:
            def execute(self, _sql, _params=()):
                lock_owned.append(store._conn_lock._is_owned())
                return self

            def commit(self):
                lock_owned.append(store._conn_lock._is_owned())

            def rollback(self):
                lock_owned.append(store._conn_lock._is_owned())

        store._conn = Connection()
        store.seal_assurance_checkpoint(
            checkpoint={
                "checkpoint_id": "ckpt-lock-test",
                "timestamp": "2026-08-30T00:00:00Z",
                "segment_hashes": {"assurance_ledger": "a" * 64},
                "signature": "ed25519:test",
                "previous_checkpoint_hash": None,
            },
            row_count=1,
            merkle_root="a" * 64,
        )

        self.assertTrue(lock_owned)
        self.assertTrue(all(lock_owned))
        store._conn = None

    # ------------------------------------------------------------------
    # Key isolation (meta key ≠ project key)
    # ------------------------------------------------------------------

    def test_project_key_cannot_open_meta_store(self) -> None:
        """A project key must NOT decrypt the meta-store file.

        Confirms the HKDF salt/info separation produces non-interchange-
        able keys — the meta-store key envelope is independent of every
        project key envelope.
        """
        # Open + populate with the legitimate meta key.
        from daecore.assurance.events import AssuranceEventType
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.storage.database.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        from daecore.storage.meta_store import (
            META_STORE_FILENAME,
            open_meta_store,
        )

        store = open_meta_store(self._tmp, self._master)
        store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED,
            {'decision_kind': 'key_isolation', 'outcome': 'accepted'},
            correlation_id='key-isolation',
        )
        store.close()

        # Now try to open with a project key derived from the SAME master.
        wrong_key = derive_project_key(self._master, 'isolation-test')
        meta_path = self._tmp / META_STORE_FILENAME
        self.assertTrue(meta_path.exists())
        with self.assertRaises(EncryptedDbUnavailable):
            open_encrypted_db(meta_path, wrong_key)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
