"""Read-only SQLite probes must not change the index during planning."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from daecore_core import sqlcipher


def _install_key(monkeypatch, home) -> None:
    from daecore.storage.index import key as index_key

    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: SimpleNamespace(
            key=b'r' * 32,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: SimpleNamespace(
            key=b'r' * 32,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    index_key.clear_index_key_cache()


def test_open_db_readonly_preserves_bytes_mtime_mode_and_sidecars(
    tmp_path, monkeypatch,
):
    from daecore.storage.index import connections

    _install_key(monkeypatch, tmp_path / 'home')
    db_path = tmp_path / 'index.db'
    conn = connections.open_db(db_path)
    conn.execute('CREATE TABLE evidence (value TEXT NOT NULL)')
    conn.execute('INSERT INTO evidence VALUES (?)', ('settled',))
    conn.commit()
    # Flip out of the persistent WAL mode open_db installs so a -wal after
    # the probe is unambiguous writer evidence.
    conn.execute('PRAGMA journal_mode=DELETE')
    conn.close()

    before_bytes = db_path.read_bytes()
    before_mtime = db_path.stat().st_mtime_ns
    before_names = sorted(path.name for path in tmp_path.iterdir())

    probe = connections.open_db_readonly(db_path)
    try:
        assert probe.execute('SELECT value FROM evidence').fetchone()[0] == 'settled'
        assert probe.execute('PRAGMA journal_mode').fetchone()[0] == 'delete'
        with pytest.raises(sqlcipher.OperationalError):
            probe.execute('INSERT INTO evidence VALUES (?)', ('mutation',))
    finally:
        probe.close()

    assert db_path.read_bytes() == before_bytes
    assert db_path.stat().st_mtime_ns == before_mtime
    assert sorted(path.name for path in tmp_path.iterdir()) == before_names
    assert not db_path.with_name('index.db-wal').exists()
    assert not db_path.with_name('index.db-shm').exists()


def test_open_db_readonly_refuses_uncheckpointed_wal(tmp_path):
    from daecore.storage.index import connections

    db_path = tmp_path / 'index.db'
    db_path.write_bytes(b'not opened because WAL evidence is unsettled')
    db_path.with_name('index.db-wal').write_bytes(b'pending')

    with pytest.raises(sqlite3.OperationalError, match='uncheckpointed WAL'):
        connections.open_db_readonly(db_path)

    assert not db_path.with_name('index.db-shm').exists()


def test_open_db_readonly_can_include_committed_wal_for_live_telemetry(
    tmp_path, monkeypatch,
):
    """Operational telemetry needs the same committed snapshot the daemon sees."""
    from daecore.storage.index import connections

    _install_key(monkeypatch, tmp_path / 'home')
    db_path = tmp_path / 'index.db'
    writer = connections.open_db(db_path)
    writer.execute('PRAGMA wal_autocheckpoint=0')
    writer.execute('CREATE TABLE evidence (value TEXT NOT NULL)')
    writer.execute('INSERT INTO evidence VALUES (?)', ('committed-in-wal',))
    writer.commit()
    wal_path = db_path.with_name('index.db-wal')
    assert wal_path.exists() and wal_path.stat().st_size > 0

    probe = connections.open_db_readonly(db_path, allow_wal=True)
    try:
        assert probe.execute('SELECT value FROM evidence').fetchone()[0] == (
            'committed-in-wal'
        )
        with pytest.raises(sqlcipher.OperationalError):
            probe.execute('INSERT INTO evidence VALUES (?)', ('mutation',))
    finally:
        probe.close()
        writer.close()


def test_open_db_readonly_never_creates_a_missing_parent(tmp_path, monkeypatch):
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index import connections

    _install_key(monkeypatch, tmp_path / 'home')
    missing = tmp_path / 'missing' / 'index.db'

    with pytest.raises(EncryptedDbUnavailable):
        connections.open_db_readonly(missing)

    assert not missing.parent.exists()


@pytest.mark.parametrize('interruption', [KeyboardInterrupt, SystemExit])
def test_readonly_setup_interruption_closes_the_open_connection(tmp_path, monkeypatch, interruption):
    from daecore.storage.index import connections, lexical

    path = tmp_path / 'index.db'
    key = b'i' * 32
    connections.open_db(path, encryption_key=key).close()
    factory = lexical.connection_factory
    opened = []
    failure = interruption('read setup interrupted')

    def interrupting_factory(connection, cursor):
        class InterruptedConnection(factory(connection, cursor)):
            def execute(self, sql, *args, **kwargs):
                if sql == 'PRAGMA busy_timeout=5000':
                    opened.append(self)
                    raise failure
                return super().execute(sql, *args, **kwargs)
        return InterruptedConnection

    monkeypatch.setattr(lexical, 'connection_factory', interrupting_factory)
    try:
        with pytest.raises(interruption) as caught:
            connections.open_db_readonly(path, encryption_key=key)
        assert caught.value is failure
        assert len(opened) == 1
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            opened[0].execute('SELECT 1')
    finally:
        for conn in opened:
            conn.close()
