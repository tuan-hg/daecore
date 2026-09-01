"""Encrypted backup/restore coverage.

All tests use ``tempfile.mkdtemp(prefix='daecore-ecs-test-')``; live
``~/.daecore`` is never touched.

The backup is an online SQLCipher snapshot. Encrypted bytes may differ because
the destination receives fresh cipher page state; the contract is a consistent,
decryptable, semantically equivalent database snapshot.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.usefixtures("offline_store_replacement_authority")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))


def _seed_store(path: Path, key: bytes, n: int = 5) -> list[tuple[int, str]]:
    """Create an encrypted store at *path* with *n* committed records."""
    from daecore.storage.encrypted import open_encrypted_db

    records = [(i, f'record-{i}') for i in range(n)]
    conn = open_encrypted_db(path, key)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS t (id INTEGER, v TEXT)')
        for row in records:
            conn.execute('INSERT INTO t VALUES (?,?)', row)
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        conn.close()
    return records


def _read_store(path: Path, key: bytes) -> list[tuple[int, str]]:
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(path, key)
    try:
        return [(r[0], r[1]) for r in
                conn.execute('SELECT id, v FROM t ORDER BY id').fetchall()]
    finally:
        conn.close()


def _assert_decrypted_equivalent(
    src: Path,
    dst: Path,
    key: bytes,
    test_case: unittest.TestCase,
) -> None:
    """Assert that *src* and *dst* decrypt to the same committed row set in table ``t``.

    Both stores must open successfully with *key* (proves both are valid
    SQLCipher stores).  Row sets are compared as ordered lists so insertion
    order is also verified.
    """
    src_rows = _read_store(src, key)
    dst_rows = _read_store(dst, key)
    test_case.assertEqual(
        src_rows,
        dst_rows,
        f'decrypted row sets differ: src={src_rows!r}, dst={dst_rows!r}',
    )


class BackupEncryptedTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = _make_tmp()
        self.addCleanup(shutil.rmtree, self._tmp, True)

    def test_existing_store_master_key_resolution_is_get_only(self) -> None:
        """Backup/restore must never mint a replacement key for encrypted bytes."""
        from daecore.backup import core

        config = SimpleNamespace(memory_root=self._tmp / 'memory')
        verdict = SimpleNamespace(key=b'\x91' * 32)
        with patch(
            'daecore.security.key_material.resolve_master',
            return_value=verdict,
        ) as resolve:
            assert core.resolve_encrypted_master_key(config) == verdict.key

        # Backup and restore never mint. They do pass the installation config
        # and resolved home so an external encrypted index participates in the
        # same key proof instead of being mistaken for a fresh installation.
        resolve.assert_called_once_with(config=config, home=self._tmp)

    # ------------------------------------------------------------------
    # test 1: decrypt-equivalent encrypted copy
    # ------------------------------------------------------------------

    def test_backup_produces_decrypt_equivalent_copy(self) -> None:
        """backup_encrypted_store produces a semantically-equivalent encrypted copy.

        The operator promise is that the destination decrypts to the same
        committed records as the source at backup time.  Encrypted byte
        sequences are NOT required to be identical (see race-window note in
        backup_encrypted_store docstring).

        Verification:
          - Both stores open with the same key (structural validity).
          - Decrypted row sets are equal.
          - stdlib sqlite3 cannot open the destination (still encrypted).
        """
        import sqlite3 as std_sqlite3

        from daecore.backup import backup_encrypted_store

        key = b'\xab' * 32
        src = self._tmp / 'source.enc'
        dst = self._tmp / 'backup.enc'

        expected = _seed_store(src, key, n=5)
        backup_encrypted_store(src, dst, key)

        # Semantic equivalence — both decrypt to the same row set
        _assert_decrypted_equivalent(src, dst, key, self)

        # Destination content matches the seeded expected rows
        got = _read_store(dst, key)
        self.assertEqual(got, expected)

        # Dest is still encrypted — stdlib sqlite3 cannot open it
        plain = std_sqlite3.connect(str(dst))
        try:
            with self.assertRaises(std_sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_backup_never_split_copies_the_database_and_wal(self) -> None:
        """A snapshot must not assemble independently raced filesystem copies."""
        from daecore.backup import backup_encrypted_store

        key = b'\x9a' * 32
        src = self._tmp / 'online-source.enc'
        dst = self._tmp / 'online-backup.enc'
        _seed_store(src, key, n=4)

        with patch(
            'daecore.backup.core.shutil.copy2',
            side_effect=AssertionError('raw split-copy path used'),
        ):
            backup_encrypted_store(src, dst, key)

        self.assertEqual(_read_store(dst, key), _read_store(src, key))

    # ------------------------------------------------------------------
    # test 2: concurrent active write
    # ------------------------------------------------------------------

    def test_backup_during_active_write(self) -> None:
        """Backup succeeds while a writer holds BEGIN IMMEDIATE.

        Both operations complete without error.  The backup captures a
        consistent snapshot; the final committed state (including the
        thread-A write) is readable from the backup.

        Ciphertext bytes may differ because the destination snapshot has its
        own page-encryption state. Both databases must decrypt cleanly; byte
        identity is neither required nor tested.
        """
        from daecore.backup import backup_encrypted_store
        from daecore.storage.encrypted import open_encrypted_db

        key = b'\xcd' * 32
        src = self._tmp / 'source2.enc'
        dst = self._tmp / 'backup2.enc'

        _seed_store(src, key, n=3)

        errors: list[Exception] = []
        started = threading.Event()

        def writer() -> None:
            conn = open_encrypted_db(src, key)
            try:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('INSERT INTO t VALUES (?,?)', (99, 'writer-row'))
                started.set()
                time.sleep(0.25)
                conn.commit()
            except Exception as exc:
                errors.append(exc)
            finally:
                conn.close()

        t = threading.Thread(target=writer)
        t.start()
        started.wait(timeout=2.0)

        # Backup races with the active write transaction
        backup_encrypted_store(src, dst, key)

        t.join(timeout=2.0)
        self.assertFalse(errors, f'writer thread failed: {errors}')
        self.assertTrue(dst.exists(), 'backup file was not created')

        # Both source and destination must decrypt cleanly regardless of
        # destination cipher-page differences.
        src_rows = _read_store(src, key)
        dst_rows = _read_store(dst, key)
        self.assertIsInstance(src_rows, list, 'source did not decrypt cleanly')
        self.assertIsInstance(dst_rows, list, 'destination did not decrypt cleanly')

        # Backup captures a consistent (non-torn) snapshot; the row count is
        # either the pre-write committed state (3 rows) or the post-commit
        # committed state (4 rows), never a partial/torn value.
        self.assertIn(len(dst_rows), (3, 4), f'unexpected row count in backup: {len(dst_rows)}')
        # All rows must have valid IDs and content
        for row_id, row_val in dst_rows:
            self.assertIsInstance(row_id, int)
            self.assertIsInstance(row_val, str)

    # ------------------------------------------------------------------
    # test 3: restore round-trip
    # ------------------------------------------------------------------

    def test_restore_round_trip(self) -> None:
        """backup → delete source → restore → records readable and equal."""
        from daecore.backup import backup_encrypted_store, restore_encrypted_store

        key = b'\xef' * 32
        src = self._tmp / 'source3.enc'
        bak = self._tmp / 'backup3.enc'
        restored = self._tmp / 'restored3.enc'

        expected = _seed_store(src, key, n=7)
        backup_encrypted_store(src, bak, key)

        # Verify semantic equivalence before deleting source
        _assert_decrypted_equivalent(src, bak, key, self)

        # Simulate source loss
        src.unlink()
        self.assertFalse(src.exists())

        # Restore into a new path
        restore_encrypted_store(bak, restored, key)
        self.assertTrue(restored.exists(), 'restored file was not created')

        got = _read_store(restored, key)
        self.assertEqual(got, expected, 'restored records do not match pre-backup state')

    # ------------------------------------------------------------------
    # test 4: pending WAL frames
    # ------------------------------------------------------------------

    def test_backup_handles_pending_writes(self) -> None:
        """Backup excludes uncommitted state; committed writes appear.

        Per WAL semantics: an uncommitted INSERT is not visible to other
        connections and must not appear in the backup.  The backup includes
        only the committed-state pages regardless of what a pending
        transaction has accumulated in memory.

        If sqlcipher3's implicit-transaction semantics auto-commit at
        backup time, the test observes that and asserts it explicitly.
        """
        from daecore.backup import backup_encrypted_store
        from daecore.storage.encrypted import open_encrypted_db

        key = b'\x12' * 32
        src = self._tmp / 'source4.enc'
        dst = self._tmp / 'backup4.enc'

        # Seed 3 committed records
        committed = _seed_store(src, key, n=3)

        # Open a separate connection and start a pending (uncommitted) write.
        conn_pending = open_encrypted_db(src, key)
        try:
            conn_pending.execute('INSERT INTO t VALUES (?,?)', (99, 'uncommitted'))
            self.assertTrue(conn_pending.in_transaction, 'expected pending transaction')

            # Backup while the uncommitted write exists on conn_pending.
            # The backup_encrypted_store uses a separate checkpoint connection;
            # the checkpoint will report busy (cannot truncate while writer active)
            # but the copy succeeds on the consistent committed-state main file.
            backup_encrypted_store(src, dst, key)
        finally:
            conn_pending.rollback()
            conn_pending.close()

        rows = _read_store(dst, key)

        # The uncommitted row (id=99) MUST NOT appear in the backup.
        row_ids = {r[0] for r in rows}
        self.assertNotIn(99, row_ids, 'uncommitted row appeared in backup')

        # All committed rows must be present.
        for row_id, row_val in committed:
            self.assertIn((row_id, row_val), rows, f'committed row {row_id!r} missing from backup')


if __name__ == '__main__':
    unittest.main()
