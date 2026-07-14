"""Read-only SQLite probes must not change the index during planning."""

from __future__ import annotations

import sqlite3

import pytest


def test_open_db_readonly_preserves_bytes_mtime_mode_and_sidecars(
    tmp_path, monkeypatch,
):
    from daecore import storage

    db_path = tmp_path / 'index.db'
    conn = sqlite3.connect(db_path)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('CREATE TABLE evidence (value TEXT NOT NULL)')
    conn.execute('INSERT INTO evidence VALUES (?)', ('settled',))
    conn.commit()
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    conn.close()

    monkeypatch.setattr(storage.sqlite_vec, 'load', lambda _conn: None)
    before_bytes = db_path.read_bytes()
    before_mtime = db_path.stat().st_mtime_ns
    before_names = sorted(path.name for path in tmp_path.iterdir())

    probe = storage.open_db_readonly(db_path)
    try:
        assert probe.execute('SELECT value FROM evidence').fetchone()['value'] == 'settled'
        assert probe.execute('PRAGMA journal_mode').fetchone()[0] == 'delete'
        with pytest.raises(sqlite3.OperationalError):
            probe.execute('INSERT INTO evidence VALUES (?)', ('mutation',))
    finally:
        probe.close()

    assert db_path.read_bytes() == before_bytes
    assert db_path.stat().st_mtime_ns == before_mtime
    assert sorted(path.name for path in tmp_path.iterdir()) == before_names
    assert not db_path.with_name('index.db-wal').exists()
    assert not db_path.with_name('index.db-shm').exists()


def test_open_db_readonly_refuses_uncheckpointed_wal(tmp_path):
    from daecore import storage

    db_path = tmp_path / 'index.db'
    db_path.write_bytes(b'not opened because WAL evidence is unsettled')
    db_path.with_name('index.db-wal').write_bytes(b'pending')

    with pytest.raises(sqlite3.OperationalError, match='uncheckpointed WAL'):
        storage.open_db_readonly(db_path)

    assert not db_path.with_name('index.db-shm').exists()


def test_open_db_readonly_never_creates_a_missing_parent(tmp_path):
    from daecore import storage

    missing = tmp_path / 'missing' / 'index.db'

    with pytest.raises(sqlite3.OperationalError):
        storage.open_db_readonly(missing)

    assert not missing.parent.exists()
