"""Native corpus and memory candidates share one unique-text ranking."""
from daecore.memory.index_projection import record_to_chunk
from daecore.retrieval.channel_fusion import RerankChannel, shared_order
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index import chunk_projection
from tests._helpers.records import make_record
from tests._helpers.reranking import RerankerSession, serving_reranker
from tests.retrieval.test_unique_text_ranking import _put


def _memory(searcher, text):
    record = make_record(text)
    chunk_projection.upsert_memory_chunk(
        searcher.conn, chunk=record_to_chunk(record), embedding=[0.8, 0.2, 0.0], now_epoch=1,
    )
    searcher.conn.commit()
    return record


def _channels():
    return [
        RerankChannel('corpus', ChunkSelection.corpus()),
        RerankChannel('memory', ChunkSelection.memory()),
    ]


def test_combined_top_50_is_scored_once_without_a_channel_quota(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for number in range(55):
        _put(searcher, f'{number}.md', f'anchor corpus {number}')
    _memory(searcher, 'anchor memory')
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, query, passages):
            calls.append((query, list(passages)))
            return [10.0 if text == 'anchor memory' else 1.0 for text in passages]

    searcher.reranker = serving_reranker(monkeypatch, Reranker())
    results = shared_order(searcher.fused_channel_search(
        'anchor memory', [0.8, 0.2, 0.0], channels=_channels(),
    ))
    assert len(calls) == 1 and len(calls[0][1]) == 50
    assert len(set(calls[0][1])) == 50
    assert len(results) == 50
    assert results[0]['text'] == 'anchor memory'
    assert [row['fused_rank'] for row in results] == list(range(50))


def test_shared_text_crossing_channels_occupies_one_slot_with_both_references(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor shared')
    memory = _memory(searcher, 'anchor shared')
    result = shared_order(searcher.fused_channel_search('anchor', None, channels=_channels()))
    assert len(result) == 1
    assert result[0]['memory_id'] == memory.id
    assert result[0]['provenance_count'] == 2
    assert {ref['memory_id'] for ref in result[0]['provenance']} == {None, memory.id}


def test_channel_order_cannot_change_fusion_order(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor corpus')
    _memory(searcher, 'anchor memory')
    forward = shared_order(searcher.fused_channel_search('anchor', None, channels=_channels()))
    backward = shared_order(searcher.fused_channel_search('anchor', None, channels=list(reversed(_channels()))))
    assert forward == backward


def test_shared_order_keeps_the_exact_rank_on_its_own_item():
    result = shared_order({
        'corpus': [{'fused_rank': 9}, {'fused_rank': 2}],
        'memory': [{'fused_rank': 3}],
    })
    assert [row['fused_rank'] for row in result] == [2, 3, 9]


def test_parent_metadata_does_not_collapse_or_replace_distinct_passages(native_text_searcher):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'anchor first passage')
    _put(searcher, 'b.md', 'anchor second passage')
    before = searcher.hybrid_search('anchor', None)
    parent = searcher.conn.execute('SELECT id FROM chunks WHERE rowid=?', (first,)).fetchone()[0]
    searcher.conn.execute('UPDATE chunks SET parent_id=?', (parent,))
    searcher.conn.commit()
    after = searcher.hybrid_search('anchor', None)
    assert [row['text'] for row in after] == [row['text'] for row in before]
    assert len(after) == 2
