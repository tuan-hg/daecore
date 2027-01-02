"""Every resource that a copy acquired is released when another release fails."""
from contextlib import closing

import pytest
from daecore_core import sqlcipher

from daecore.storage import database
from daecore.storage.index import index_copy
from daecore.storage.index import key as index_key
from daecore.storage.index.payloads import IndexPayloads


@pytest.mark.parametrize('failure_site', ['rollback', 'ownership'])
def test_a_failed_release_keeps_no_other_resource(tmp_path, monkeypatch, failure_site):
    source, target = tmp_path / 'source.db', tmp_path / 'copy.db'
    key = b's' * 32
    with closing(database.open_encrypted_db(source, key)) as conn:
        with IndexPayloads(conn, source, key, initialize=True):
            conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: key)
    opener, release = database.open_encrypted_db, IndexPayloads.close
    acquired, released = [], []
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

    def release_ownership(self):
        released.append('ownership')
        release(self)
        if failure_site == 'ownership':
            raise failure

    monkeypatch.setattr(database, 'open_encrypted_db', open_source)
    monkeypatch.setattr(IndexPayloads, 'close', release_ownership)
    try:
        with pytest.raises(OSError) as caught:
            index_copy.copy_index(source, target)
        assert caught.value is failure
        assert released == ['ownership', 'rollback', 'connection']
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            acquired[0].execute('SELECT 1')
    finally:
        for opened in acquired:
            opened.close()
