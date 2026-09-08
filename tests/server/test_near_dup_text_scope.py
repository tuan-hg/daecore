"""The write-side duplicate probe searches eligible memory text only."""
from daecore import storage
from daecore.memory.index_projection import record_to_chunk
from daecore.server import lifecycle
from tests._helpers.records import make_record
from tests.retrieval.test_unique_text_ranking import _put


class Model:
    def embed(self, texts, *, input_role):
        assert input_role == 'passage'
        return [[1.0, 0.0, 0.0] for _ in texts]


def test_probe_finds_memory_below_nearer_corpus_rows(native_text_searcher, monkeypatch):
    for number in range(70):
        _put(native_text_searcher, f'{number}.md', f'nearer corpus {number}')
    record = make_record('memory insight')
    storage.upsert_memory_chunk(
        native_text_searcher.conn, chunk=record_to_chunk(record), embedding=[0.8, 0.2, 0.0], now_epoch=1,
    )
    native_text_searcher.conn.commit()
    monkeypatch.setattr(lifecycle._state, '_searcher', native_text_searcher)
    monkeypatch.setattr(lifecycle._state, '_model', Model())
    result = lifecycle._make_near_dup_probe()('new content')
    assert result is not None and result[0] == record.id
    assert 0.96 < result[1] < 0.98


def test_corpus_only_probe_never_suppresses_a_write(native_text_searcher, monkeypatch):
    _put(native_text_searcher, 'a.md', 'corpus text')
    monkeypatch.setattr(lifecycle._state, '_searcher', native_text_searcher)
    monkeypatch.setattr(lifecycle._state, '_model', Model())
    assert lifecycle._make_near_dup_probe()('new content') is None
