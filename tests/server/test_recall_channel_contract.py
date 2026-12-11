"""Recall channels share a delivery budget and retry changes during ranking."""
from __future__ import annotations

import pytest

import daecore.server.reads.recall as server_search_recall
from daecore.retrieval.selection import ChunkSelection
from tests.server.test_recall_channel_fusion import (
    _source,
)
from tests.server.test_recall_channel_fusion import (
    channel_boundary as _channel_boundary_fixture,
)

channel_boundary = _channel_boundary_fixture


def test_delivery_budget_creates_no_per_channel_reservation(channel_boundary):
    stub = channel_boundary(sources=[_source('docs')])

    server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )

    channels = {channel.name: channel for channel in stub.fused_kwargs['channels']}
    assert set(channels) == {'corpus', 'memory'}
    assert all(not hasattr(channel, 'top_k') for channel in channels.values())
    assert 'budget' not in stub.fused_kwargs


def _ranking_fails(stub, error, times):
    calls = []
    ranked = stub.fused_channel_search

    def fused(*args, **kwargs):
        calls.append(1)
        if len(calls) <= times:
            raise error('changed under the snapshot')
        return ranked(*args, **kwargs)

    stub.fused_channel_search = fused
    return calls


def test_saved_memory_changing_during_ranking_is_read_again_within_the_deadline(channel_boundary):
    import time

    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.request_deadline import RequestDeadline, bind_deadline

    calls = _ranking_fails(channel_boundary(sources=[_source('docs')]), MemoryQueryChanged, 3)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5.0)):
        server_search_recall.search_channels('anything', [('anything', [0.1])])
    assert len(calls) == 4


def test_without_a_deadline_a_data_change_is_read_again_once(channel_boundary):
    import pytest

    from daecore.retrieval.searcher import RetrievalDataChanged

    calls = _ranking_fails(channel_boundary(sources=[_source('docs')]), RetrievalDataChanged, 2)
    with pytest.raises(RetrievalDataChanged):
        server_search_recall.search_channels('anything', [('anything', [0.1])])
    assert len(calls) == 2


def test_a_reloading_reader_is_read_again_once_even_within_a_deadline(channel_boundary):
    import time

    import pytest

    from daecore.request_deadline import RequestDeadline, bind_deadline
    from daecore.retrieval.searcher import RetrievalStateChanged

    calls = _ranking_fails(channel_boundary(sources=[_source('docs')]), RetrievalStateChanged, 2)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5.0)), pytest.raises(RetrievalStateChanged):
        server_search_recall.search_channels('anything', [('anything', [0.1])])
    assert len(calls) == 2


def test_the_index_membership_gate_is_structural_only(channel_boundary):
    """Only structure decides which current memories reactive recall searches."""
    stub = channel_boundary(sources=[_source('docs')])

    server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )
    assert next(c for c in stub.fused_kwargs['channels'] if c.name == 'memory').selection == ChunkSelection.memory()


@pytest.mark.parametrize(('embedding', 'fused_rank', 'pipeline'), [
    ([0.1], 3, 'hybrid_rerank'), ([0.1], None, 'hybrid_fusion'), (None, None, 'lexical_fallback'),
    # Words alone found the candidates, as the reply's ranking names it, even when the reranker ordered them.
    (None, 3, 'lexical_fallback'),
], ids=['reranked', 'fusion-only', 'words-only', 'words-then-reranked'])
def test_each_passage_names_the_pipeline_that_ranked_the_reply(
        channel_boundary, monkeypatch, embedding, fused_rank, pipeline):
    channel_boundary(sources=[_source('docs')], memory_rowids=frozenset(),
                     ranked={'corpus': [{'chunk_id': 'c1', 'text': 'a passage', 'fused_rank': fused_rank}]})
    named = []
    monkeypatch.setattr(server_search_recall, 'attach_evidence',
                        lambda rows, _config, *, pipeline: named.append(pipeline) or rows)

    server_search_recall.search_channels('anything', [('anything', embedding)])

    assert named == [pipeline]
