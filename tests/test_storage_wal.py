"""Item 1 — open_db() enables WAL journal mode."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda values: values
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()


class WalModeTests:
    def test_open_db_sets_wal_journal_mode(self, tmp_path):
        from daecore import storage
        db_path = tmp_path / 'test.db'
        conn = storage.open_db(db_path)
        try:
            row = conn.execute('PRAGMA journal_mode').fetchone()
            assert row[0] == 'wal', f"expected 'wal', got {row[0]!r}"
        finally:
            conn.close()

    def test_open_db_wal_mode_persists_on_reopen(self, tmp_path):
        from daecore import storage
        db_path = tmp_path / 'persist.db'
        conn = storage.open_db(db_path)
        conn.close()
        # WAL is a database-level setting; a second open without pragmas
        # should still report 'wal'.
        conn2 = storage.open_db(db_path)
        try:
            row = conn2.execute('PRAGMA journal_mode').fetchone()
            assert row[0] == 'wal'
        finally:
            conn2.close()
