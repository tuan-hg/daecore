"""Property tests for the encrypted storage layer.

Defect class 1 — ENCRYPTION ROUND-TRIP:
  * Data written through the encrypted store reads back byte-identical
    under the same key (property: holds for any 32-byte key + any payload).
  * A wrong key (even one byte different) must NOT silently succeed —
    open_encrypted_db raises EncryptedDbUnavailable on key verification,
    not a silent empty-read path.

Covers open_encrypted_db / open_db (encrypted path) via the production
API. Tests never touch ~/.daecore — all paths are under tempfile.mkdtemp.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PROFILE = settings(max_examples=40, deadline=2000)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _fresh_tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix='daecore-prop-enc-'))


# ---------------------------------------------------------------------------
# Property: data round-trips byte-identical under the same key
# ---------------------------------------------------------------------------

@pytest.mark.property
class EncryptionRoundTripTests(unittest.TestCase):
    """Any payload written under key K reads back identically under key K."""

    @_PROFILE
    @given(
        key=st.binary(min_size=32, max_size=32),
        text_value=st.text(min_size=0, max_size=200),
    )
    def test_text_payload_round_trips(self, key: bytes, text_value: str) -> None:
        """Arbitrary text stored in a k/v cell survives a close+reopen cycle."""
        from daecore.storage.database.encrypted import open_encrypted_db

        tmp = _fresh_tmp()
        path = tmp / 'rt.enc'
        try:
            # Write
            conn = open_encrypted_db(path, key)
            try:
                conn.execute(
                    'CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)'
                )
                conn.execute(
                    'INSERT OR REPLACE INTO kv(k,v) VALUES (?,?)',
                    ('test_key', text_value),
                )
                conn.commit()
            finally:
                conn.close()

            # Read back under the SAME key
            conn2 = open_encrypted_db(path, key)
            try:
                row = conn2.execute('SELECT v FROM kv WHERE k=?', ('test_key',)).fetchone()
                self.assertIsNotNone(row, 'row disappeared after reopen')
                self.assertEqual(row[0], text_value)
            finally:
                conn2.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @_PROFILE
    @given(
        key=st.binary(min_size=32, max_size=32),
        blob=st.binary(min_size=0, max_size=256),
    )
    def test_binary_payload_round_trips(self, key: bytes, blob: bytes) -> None:
        """Binary BLOB payload survives a close+reopen cycle byte-for-byte."""
        from daecore.storage.database.encrypted import open_encrypted_db

        tmp = _fresh_tmp()
        path = tmp / 'blob.enc'
        try:
            conn = open_encrypted_db(path, key)
            try:
                conn.execute('CREATE TABLE IF NOT EXISTS blobs (data BLOB)')
                conn.execute('INSERT INTO blobs(data) VALUES (?)', (blob,))
                conn.commit()
            finally:
                conn.close()

            conn2 = open_encrypted_db(path, key)
            try:
                row = conn2.execute('SELECT data FROM blobs').fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(bytes(row[0]), blob)
            finally:
                conn2.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Property: a wrong key never silently succeeds
# ---------------------------------------------------------------------------

@pytest.mark.property
class WrongKeyNeverSilentTests(unittest.TestCase):
    """A one-byte-flipped key must raise EncryptedDbUnavailable, not return
    garbage data or an empty result set — that would be the 'silent garbage'
    defect the task spec explicitly targets."""

    @_PROFILE
    @given(key=st.binary(min_size=32, max_size=32))
    def test_wrong_key_raises_not_silent_empty(self, key: bytes) -> None:
        """After writing with key K, opening with key K^flip raises, never silently opens."""
        from daecore.storage.database.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )

        tmp = _fresh_tmp()
        path = tmp / 'wrongkey.enc'
        try:
            # Write a non-trivial record so the DB file has real pages.
            conn = open_encrypted_db(path, key)
            try:
                conn.execute('CREATE TABLE t (x TEXT)')
                conn.execute('INSERT INTO t VALUES (?)', ('sentinel_value',))
                conn.commit()
            finally:
                conn.close()

            # Derive a wrong key by flipping the last byte.
            wrong_key = key[:-1] + bytes([key[-1] ^ 0xFF])
            # The last byte flip may by chance produce the same byte if the
            # original was 0xFF ^ 0xFF == 0.  In that case, flip the first byte
            # instead so the key is guaranteed to differ.
            if wrong_key == key:
                wrong_key = bytes([key[0] ^ 0x01]) + key[1:]

            with self.assertRaises(EncryptedDbUnavailable):
                open_encrypted_db(path, wrong_key)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_all_zeros_key_rejected_when_written_with_other_key(self) -> None:
        """A concrete wrong-key scenario: zeros cannot open a non-zeros-keyed DB."""
        from daecore.storage.database.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )

        tmp = _fresh_tmp()
        path = tmp / 'zerowrong.enc'
        good = os.urandom(32)
        bad = b'\x00' * 32
        # Ensure they are actually different (astronomically unlikely, but guard)
        if good == bad:
            good = b'\xff' * 32
        try:
            conn = open_encrypted_db(path, good)
            try:
                conn.execute('CREATE TABLE t (x TEXT)')
                conn.commit()
            finally:
                conn.close()

            with self.assertRaises(EncryptedDbUnavailable):
                open_encrypted_db(path, bad)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
