"""Every acquired snapshot resource is released when another cleanup fails."""
from contextlib import ExitStack

import pytest
from daecore_core import sqlcipher

from daecore.storage import database
from daecore.storage.index import connections
from daecore.storage.index import key as index_key


@pytest.mark.parametrize('failure_site', ['rollback', 'ownership'])
def test_snapshot_cleanup_releases_other_resources(tmp_path, monkeypatch, failure_site):
    source, target = tmp_path / 'source.db', tmp_path / 'snapshot.db'
    key = b's' * 32
    with database.open_encrypted_db(source, key) as conn:
        conn.execute('CREATE TABLE proof(value TEXT)')
    conn.close()
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: key)
    opener = database.open_encrypted_db
    acquired = []
    released = []
    failure = OSError('cleanup interrupted')

    def factory(connection, cursor):
        class Connection(connection):
            def rollback(self):
                released.append('rollback')
                if failure_site == 'rollback':
                    raise failure
                return super().rollback()

            def close(self):
                released.append('connection')
                return super().close()
        return Connection

    def open_source(path, key, **kwargs):
        if path == source:
            kwargs['connection_factory_builder'] = factory
        opened = opener(path, key, **kwargs)
        if path == source:
            acquired.append(opened)
        return opened

    class Ownership(ExitStack):
        def close(self):
            released.append('ownership')
            super().close()
            if failure_site == 'ownership':
                raise failure

    monkeypatch.setattr(database, 'open_encrypted_db', open_source)
    monkeypatch.setattr(connections, 'ExitStack', Ownership)
    try:
        with pytest.raises(OSError) as caught:
            connections.snapshot_index_copy(source, target)
        assert caught.value is failure
        assert released == ['rollback', 'ownership', 'connection']
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            acquired[0].execute('SELECT 1')
    finally:
        for opened in acquired:
            opened.close()
