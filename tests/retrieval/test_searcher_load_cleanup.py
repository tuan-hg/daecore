"""A rejected reader generation cannot retain handles or admit queries."""
from unittest.mock import Mock

import pytest
from daecore_core import sqlcipher

from daecore.retrieval import searcher
from daecore.storage.index import lexical
from daecore.storage.index.payloads import IndexPayloads
from tests._helpers.serving_index import create_index


@pytest.mark.parametrize('reload', [False, True])
@pytest.mark.parametrize('stage', ['cache', 'compatibility', 'drift', 'pause'])
def test_failed_load_releases_readers_and_refuses_queries(tmp_path, monkeypatch, reload, stage):
    path = tmp_path / 'index.db'
    create_index(path)
    borrowed = Mock()
    reader = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
    if reload:
        reader.__init__(path, reranker=borrowed, announce_drift=False)
    failure = KeyboardInterrupt('load interrupted')
    acquired = []
    owners = []
    pools = []
    factory = lexical.connection_factory

    def fail(*args, **kwargs):
        owners.append(reader._dense_cache_owner)
        pools.append(reader._query_readers)
        raise failure

    def tracked_factory(connection, cursor):
        class Connection(factory(connection, cursor)):
            def execute(self, sql, *args, **kwargs):
                if sql.startswith('PRAGMA cache_size='):
                    acquired.append(self)
                    if stage == 'cache':
                        fail()
                return super().execute(sql, *args, **kwargs)
        return Connection

    monkeypatch.setattr(lexical, 'connection_factory', tracked_factory)
    if stage == 'compatibility':
        monkeypatch.setattr(searcher, 'embedding_compatibility_evidence', fail)
    elif stage == 'drift':
        monkeypatch.setattr(searcher.profiles, 'check_version_drift', fail)
    elif stage == 'pause':
        monkeypatch.setattr(IndexPayloads, 'pause', fail)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            if reload:
                reader.reload()
            else:
                reader.__init__(path, reranker=borrowed, announce_drift=False)
        assert caught.value is failure
        assert reader.conn is None
        assert reader.drift_report is None
        assert reader.index_config_hash is None
        assert owners[0].retired
        from daecore.storage.database import ReadPoolUnavailable

        with pytest.raises(ReadPoolUnavailable, match='retired'):
            with pools[0].acquire():
                pytest.fail('failed load left its pool available')
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            acquired[0].execute('SELECT 1')
        with pytest.raises(searcher.RetrievalStateChanged):
            with reader.read_snapshot():
                pytest.fail('failed load admitted a query')
        borrowed.close.assert_not_called()
    finally:
        reader.close()
