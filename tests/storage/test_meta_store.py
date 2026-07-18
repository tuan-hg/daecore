"""Tests for the daemon-global encrypted meta-store (``meta.enc``).

Covers the Archon-layer storage substrate: HKDF-derived
meta key, schema initialization, four-table round-trip, key isolation
against project keys, and the ``open_meta_store`` factory.
"""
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

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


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
        from daecore.storage.meta_store import derive_meta_key
        k1 = derive_meta_key(self._master)
        k2 = derive_meta_key(self._master)
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 32)

    def test_derive_meta_key_differs_from_project_key(self) -> None:
        """Meta key and project key must NOT collide for the same master.

        Distinct HKDF salts (``meta-store`` vs project dir name) +
        distinct info strings guarantee non-collision; the test pins
        the invariant against an accidental future refactor that
        unifies the two derivations.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.storage.meta_store import derive_meta_key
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
            store.read_archon_global()
            store_path = self._tmp / META_STORE_FILENAME
            self.assertTrue(
                store_path.exists(),
                f'expected {store_path} to exist after first read',
            )
        finally:
            store.close()

    def test_existing_schema_version_is_validated_without_self_heal(self) -> None:
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_meta_schema import (
            EncryptedMetaSchemaMismatchError,
        )
        from daecore.storage.meta_store import (
            derive_meta_key,
            open_meta_store,
        )

        store = open_meta_store(self._tmp, self._master)
        store.read_archon_global()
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
                drifted.read_archon_global()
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
        from daecore.storage.fs_safety import StoreFsUnsafeError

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
                store.read_archon_global()

        self.assertFalse(unsafe_home.exists())

    # ------------------------------------------------------------------
    # archon_global round-trip
    # ------------------------------------------------------------------

    def test_archon_global_round_trip(self) -> None:
        from daecore.storage.meta_store import open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_archon_global(
                decision_id='AD-test-0001',
                kind='archon.decision.committed',
                severity='info',
                payload={'action': 'repair_layer', 'target': 'conv_specialist'},
                correlation_id='corr-001',
                trigger_event_ids=['evt-001', 'evt-002'],
            )
            rows = store.read_archon_global()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row['decision_id'], 'AD-test-0001')
            self.assertEqual(row['kind'], 'archon.decision.committed')
            self.assertEqual(row['severity'], 'info')
            self.assertEqual(row['payload']['action'], 'repair_layer')
            self.assertEqual(row['correlation_id'], 'corr-001')
            self.assertEqual(row['trigger_event_ids'], ['evt-001', 'evt-002'])
            # Filter by kind
            filtered = store.read_archon_global(kind='archon.decision.committed')
            self.assertEqual(len(filtered), 1)
            # Filter on non-matching kind returns empty
            empty = store.read_archon_global(kind='nonexistent')
            self.assertEqual(empty, [])
        finally:
            store.close()

    def test_archon_global_decision_id_unique(self) -> None:
        """Duplicate decision_id must raise IntegrityError."""
        from daecore.storage.meta_store import open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_archon_global(
                decision_id='AD-dup',
                kind='archon.repair.started',
                severity='warn',
                payload={'layer': 'curator'},
            )
            with self.assertRaises(Exception) as ctx:
                store.append_archon_global(
                    decision_id='AD-dup',
                    kind='archon.repair.started',
                    severity='warn',
                    payload={'layer': 'curator'},
                )
            self.assertIn('UNIQUE', str(ctx.exception).upper())
        finally:
            store.close()

    # ------------------------------------------------------------------
    # chain_anchors + checkpoints + merkle_roots round-trips
    # ------------------------------------------------------------------

    def test_chain_anchors_round_trip(self) -> None:
        from daecore.storage.meta_store import open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_chain_anchor(
                anchor_id='anchor-001',
                reason='post-forget-all-recovery',
                new_segment_id='seg-002',
                prev_segment_id='seg-001',
                operator_note='operator-initiated full forget then recover',
            )
            anchors = store.read_chain_anchors()
            self.assertEqual(len(anchors), 1)
            self.assertEqual(anchors[0]['anchor_id'], 'anchor-001')
            self.assertEqual(anchors[0]['reason'], 'post-forget-all-recovery')
            self.assertEqual(anchors[0]['new_segment_id'], 'seg-002')
            self.assertEqual(anchors[0]['prev_segment_id'], 'seg-001')
        finally:
            store.close()

    def test_checkpoints_round_trip_and_latest(self) -> None:
        from daecore.storage.meta_store import open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_checkpoint(
                checkpoint_id='ckpt-001',
                segment_hashes={'records.seg-001': 'a' * 64, 'events.seg-001': 'b' * 64},
                signature='ed25519:sig-001',
                previous_checkpoint_hash=None,
            )
            store.append_checkpoint(
                checkpoint_id='ckpt-002',
                segment_hashes={'records.seg-002': 'c' * 64},
                signature='ed25519:sig-002',
                previous_checkpoint_hash='ckpt-001-hash',
            )
            all_ckpts = store.read_checkpoints()
            self.assertEqual(len(all_ckpts), 2)
            latest = store.latest_checkpoint()
            self.assertIsNotNone(latest)
            self.assertEqual(latest['checkpoint_id'], 'ckpt-002')
            self.assertEqual(latest['previous_checkpoint_hash'], 'ckpt-001-hash')
            # Limit
            limited = store.read_checkpoints(limit=1)
            self.assertEqual(len(limited), 1)
            self.assertEqual(limited[0]['checkpoint_id'], 'ckpt-001')
        finally:
            store.close()

    def test_merkle_roots_round_trip_and_filters(self) -> None:
        from daecore.storage.meta_store import open_meta_store
        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_merkle_root(
                segment_id='archon_per_project.proj-a.seg-001',
                source_table='archon_per_project',
                project_id='proj-a',
                row_count=100,
                merkle_root='aa' * 32,
            )
            store.append_merkle_root(
                segment_id='archon_per_project.proj-b.seg-001',
                source_table='archon_per_project',
                project_id='proj-b',
                row_count=42,
                merkle_root='bb' * 32,
            )
            store.append_merkle_root(
                segment_id='records.proj-a.seg-001',
                source_table='records',
                project_id='proj-a',
                row_count=500,
                merkle_root='cc' * 32,
            )
            specific = store.read_merkle_root('archon_per_project.proj-a.seg-001')
            self.assertIsNotNone(specific)
            self.assertEqual(specific['row_count'], 100)
            self.assertEqual(specific['merkle_root'], 'aa' * 32)
            # Missing segment returns None
            self.assertIsNone(store.read_merkle_root('does-not-exist'))
            # Filter by source table
            archon_only = store.list_merkle_roots(source_table='archon_per_project')
            self.assertEqual(len(archon_only), 2)
            # Filter by project
            proj_a = store.list_merkle_roots(project_id='proj-a')
            self.assertEqual(len(proj_a), 2)
            # Filter combined
            archon_proj_a = store.list_merkle_roots(
                source_table='archon_per_project', project_id='proj-a',
            )
            self.assertEqual(len(archon_proj_a), 1)
        finally:
            store.close()

    # ------------------------------------------------------------------
    # Key isolation (meta key ≠ project key)
    # ------------------------------------------------------------------

    def test_project_key_cannot_open_meta_store(self) -> None:
        """A project key must NOT decrypt the meta-store file.

        Confirms the HKDF salt/info separation produces non-interchange-
        able keys — the meta-store key envelope is independent of every
        project key envelope.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        from daecore.storage.meta_store import (
            META_STORE_FILENAME,
            open_meta_store,
        )

        # Open + populate with the legitimate meta key.
        store = open_meta_store(self._tmp, self._master)
        store.append_archon_global(
            decision_id='AD-isolation',
            kind='archon.decision.committed',
            severity='info',
            payload={'check': 'isolation'},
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
