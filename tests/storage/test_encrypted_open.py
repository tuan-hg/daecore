"""Encrypted-storage coverage for open_encrypted_db / verify_page_integrity / rekey.

All tests use ``tempfile.mkdtemp(prefix='daecore-ecs-test-')``; live
``~/.daecore`` is never touched.
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class OpenEncryptedDbTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_open_with_key_creates_encrypted_db(self) -> None:
        from daecore.storage.encrypted import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'first.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x)')
            conn.execute('INSERT INTO t VALUES (?)', (1,))
            conn.commit()
        finally:
            conn.close()
        # Plain sqlite3 must NOT be able to read the encrypted file —
        # SQLCipher writes encrypted pages even on the very first INSERT,
        # so opening without a key raises DatabaseError on the first query.
        plain = sqlite3.connect(str(path))
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_open_without_key_fails(self) -> None:
        # An encrypted db opened by sqlite3 (no key applied) raises on
        # the first real query — matches the canonical "file is not a
        # database" verdict SQLCipher emits.
        from daecore.storage.encrypted import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'noopen.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x INTEGER)')
            conn.commit()
        finally:
            conn.close()
        plain = sqlite3.connect(str(path))
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_open_wrong_key_fails(self) -> None:
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        good = b'g' * 32
        bad = b'b' * 32
        path = self._tmp / 'wrong.enc'
        conn = open_encrypted_db(path, good)
        try:
            conn.execute('CREATE TABLE t(x)')
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(EncryptedDbUnavailable):
            open_encrypted_db(path, bad)

    def test_pragma_chain_applied(self) -> None:
        from daecore.storage.encrypted import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'pragma.enc'
        conn = open_encrypted_db(path, key)
        try:
            jmode = conn.execute('PRAGMA journal_mode').fetchone()[0]
            self.assertEqual(jmode.lower(), 'wal')
            sync = conn.execute('PRAGMA synchronous').fetchone()[0]
            # synchronous=NORMAL is integer code 1 per SQLite docs.
            self.assertEqual(int(sync), 1)
            checkpoint = conn.execute(
                'PRAGMA wal_autocheckpoint'
            ).fetchone()[0]
            self.assertEqual(int(checkpoint), 1000)
        finally:
            conn.close()

    def test_page_integrity_check_passes_on_clean(self) -> None:
        from daecore.storage.encrypted import (
            open_encrypted_db,
            verify_page_integrity,
        )
        key = b'k' * 32
        path = self._tmp / 'clean.enc'
        conn = open_encrypted_db(path, key)
        try:
            # Write a few pages so integrity_check has data to check.
            conn.execute('CREATE TABLE t(x BLOB)')
            for _i in range(20):
                conn.execute('INSERT INTO t VALUES (?)', (b'X' * 256,))
            conn.commit()
            self.assertTrue(verify_page_integrity(conn))
        finally:
            conn.close()

    def test_page_integrity_check_fails_on_corruption(self) -> None:
        from daecore.storage.encrypted import (
            open_encrypted_db,
            verify_page_integrity,
        )
        key = b'k' * 32
        path = self._tmp / 'corrupt.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x BLOB)')
            # Pad with enough rows to span multiple pages.
            for _i in range(200):
                conn.execute('INSERT INTO t VALUES (?)', (b'Y' * 512,))
            conn.commit()
        finally:
            conn.close()
        # Flip the last KB of the file — that lands in a data page, not
        # the SQLCipher header (the header is page-aligned at the start).
        size = path.stat().st_size
        flip_pos = max(size - 1024, 1024)
        with path.open('r+b') as fh:
            fh.seek(flip_pos)
            chunk = fh.read(64)
            fh.seek(flip_pos)
            # Bitwise-NOT each byte to guarantee a real flip.
            fh.write(bytes(b ^ 0xFF for b in chunk))
        # Re-open and run integrity check; expect either False (mismatch
        # detected) or the cipher_integrity_check raising — both count
        # as "corruption surfaced", not silently passed.
        from daecore.storage.encrypted import EncryptedDbUnavailable
        try:
            conn = open_encrypted_db(path, key)
            try:
                result = verify_page_integrity(conn)
            finally:
                conn.close()
            self.assertFalse(result)
        except EncryptedDbUnavailable:
            # Acceptable — corruption was severe enough that the key
            # verification SELECT failed at open time.
            pass


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
