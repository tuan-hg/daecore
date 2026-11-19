"""Encrypted backup/restore coverage.

All tests use pytest's temporary directories; live ``~/.daecore`` is never
touched.

The backup is an online SQLCipher snapshot. Encrypted bytes may differ because
the destination receives fresh cipher page state; the contract is a consistent,
decryptable, semantically equivalent database snapshot.
"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.usefixtures("offline_store_replacement_authority")


def _seed_store(path: Path, key: bytes, n: int = 5) -> list[tuple[int, str]]:
    """Create an encrypted store at *path* with *n* committed records."""
    from daecore.storage.database import open_encrypted_db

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
    from daecore.storage.database import open_encrypted_db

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
) -> None:
    """Assert that *src* and *dst* decrypt to the same committed row set in table ``t``.

    Both stores must open successfully with *key* (proves both are valid
    SQLCipher stores).  Row sets are compared as ordered lists so insertion
    order is also verified.
    """
    src_rows = _read_store(src, key)
    dst_rows = _read_store(dst, key)
    assert src_rows == dst_rows, f'decrypted row sets differ: src={src_rows!r}, dst={dst_rows!r}'


def test_snapshot_reports_bytes_copied_from_the_pinned_database(tmp_path):
    from contextlib import closing

    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    source, saved = tmp_path / 'source.enc', tmp_path / 'saved.enc'
    key = bytes(range(32))
    with closing(open_encrypted_db(source, key)) as database, database:
        database.execute('CREATE TABLE sample (value BLOB)')
        database.execute('INSERT INTO sample VALUES (zeroblob(3145728))')
    updates = []
    backup_encrypted_store(source, saved, key, on_copy=lambda done, total: updates.append((done, total)))
    size = saved.stat().st_size
    assert size == source.stat().st_size
    assert updates[0] == (0, size) and updates[-1] == (size, size)
    assert all(total == size for _, total in updates)
    assert updates == sorted(updates) and any(0 < done < size for done, _ in updates)


class BackupEncryptedTests:
    def test_existing_store_master_key_resolution_is_get_only(self, tmp_path) -> None:
        """Backup/restore must never mint a replacement key for encrypted bytes."""
        from daecore.backup import core

        config = SimpleNamespace(memory_root=tmp_path / 'memory')
        verdict = SimpleNamespace(key=b'\x91' * 32)
        with patch(
            'daecore.security.key_material.resolve_master',
            return_value=verdict,
        ) as resolve:
            assert core.resolve_encrypted_master_key(config) == verdict.key

        # Backup and restore never mint. They do pass the installation config
        # and resolved home so an external encrypted index participates in the
        # same key proof instead of being mistaken for a fresh installation.
        resolve.assert_called_once_with(config=config, home=tmp_path)

    # ------------------------------------------------------------------
    # test 1: decrypt-equivalent encrypted copy
    # ------------------------------------------------------------------

    def test_backup_produces_decrypt_equivalent_copy(self, tmp_path) -> None:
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

        from daecore.storage.encrypted_snapshot import backup_encrypted_store

        key = b'\xab' * 32
        src = tmp_path / 'source.enc'
        dst = tmp_path / 'backup.enc'

        expected = _seed_store(src, key, n=5)
        backup_encrypted_store(src, dst, key)

        # Semantic equivalence — both decrypt to the same row set
        _assert_decrypted_equivalent(src, dst, key)

        # Destination content matches the seeded expected rows
        got = _read_store(dst, key)
        assert got == expected

        # Dest is still encrypted — stdlib sqlite3 cannot open it
        plain = std_sqlite3.connect(str(dst))
        try:
            with pytest.raises(std_sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_backup_never_split_copies_the_database_and_wal(self, tmp_path) -> None:
        """A snapshot must not assemble independently raced filesystem copies."""
        from daecore.storage.encrypted_snapshot import backup_encrypted_store

        key = b'\x9a' * 32
        src = tmp_path / 'online-source.enc'
        dst = tmp_path / 'online-backup.enc'
        _seed_store(src, key, n=4)

        with patch(
            'shutil.copy2',
            side_effect=AssertionError('raw split-copy path used'),
        ):
            backup_encrypted_store(src, dst, key)

        assert _read_store(dst, key) == _read_store(src, key)

    # ------------------------------------------------------------------
    # test 2: concurrent active write
    # ------------------------------------------------------------------

    def test_backup_during_active_write(self, tmp_path) -> None:
        """Backup succeeds while a writer holds BEGIN IMMEDIATE.

        The writer keeps its transaction open until the backup returns, then
        commits. Both complete without error; the backup holds exactly the
        committed rows, never the open transaction's write.

        Ciphertext bytes may differ because the destination snapshot has its
        own page-encryption state. Both databases must decrypt cleanly; byte
        identity is neither required nor tested.
        """
        from daecore.storage.database import open_encrypted_db
        from daecore.storage.encrypted_snapshot import backup_encrypted_store

        key = b'\xcd' * 32
        src = tmp_path / 'source2.enc'
        dst = tmp_path / 'backup2.enc'

        _seed_store(src, key, n=3)

        errors: list[Exception] = []
        started = threading.Event()
        backed_up = threading.Event()

        def writer() -> None:
            conn = open_encrypted_db(src, key)
            try:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('INSERT INTO t VALUES (?,?)', (99, 'writer-row'))
                started.set()
                if not backed_up.wait(timeout=10.0):
                    raise TimeoutError('the backup did not return')
                conn.commit()
            except Exception as exc:  # noqa: BLE001 - the thread hands its failure to the test, which asserts none
                errors.append(exc)
            finally:
                conn.close()

        t = threading.Thread(target=writer)
        t.start()
        try:
            assert started.wait(timeout=10.0), 'the writer never opened its transaction'
            # The backup runs while the write transaction is open.
            backup_encrypted_store(src, dst, key)
        finally:
            backed_up.set()
            t.join(timeout=10.0)
        assert not t.is_alive(), 'the writer did not finish'
        assert not errors, f'writer thread failed: {errors}'
        assert dst.exists(), 'backup file was not created'

        # Both source and destination must decrypt cleanly regardless of
        # destination cipher-page differences.
        src_rows = _read_store(src, key)
        dst_rows = _read_store(dst, key)
        assert isinstance(src_rows, list), 'source did not decrypt cleanly'
        assert isinstance(dst_rows, list), 'destination did not decrypt cleanly'

        # The backup is the committed snapshot; the writer's row lands after it.
        assert dst_rows == [(i, f'record-{i}') for i in range(3)], dst_rows
        assert src_rows == [*dst_rows, (99, 'writer-row')], src_rows


    # ------------------------------------------------------------------
    # test 4: pending WAL frames
    # ------------------------------------------------------------------

    def test_backup_handles_pending_writes(self, tmp_path) -> None:
        """Backup excludes uncommitted state; committed writes appear.

        Per WAL semantics: an uncommitted INSERT is not visible to other
        connections and must not appear in the backup.  The backup includes
        only the committed-state pages regardless of what a pending
        transaction has accumulated in memory.

        If sqlcipher3's implicit-transaction semantics auto-commit at
        backup time, the test observes that and asserts it explicitly.
        """
        from daecore.storage.database import open_encrypted_db
        from daecore.storage.encrypted_snapshot import backup_encrypted_store

        key = b'\x12' * 32
        src = tmp_path / 'source4.enc'
        dst = tmp_path / 'backup4.enc'

        # Seed 3 committed records
        committed = _seed_store(src, key, n=3)

        # Open a separate connection and start a pending (uncommitted) write.
        conn_pending = open_encrypted_db(src, key)
        try:
            conn_pending.execute('INSERT INTO t VALUES (?,?)', (99, 'uncommitted'))
            assert conn_pending.in_transaction, 'expected pending transaction'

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
        assert 99 not in row_ids, 'uncommitted row appeared in backup'

        # All committed rows must be present.
        for row_id, row_val in committed:
            assert (row_id, row_val) in rows, f'committed row {row_id!r} missing from backup'
