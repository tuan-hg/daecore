"""Shared-budget, dormancy, and sealed-row recall channel contracts."""
from __future__ import annotations

import daecore.server.search.recall as server_search_recall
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


def test_the_index_membership_gate_is_structural_only(channel_boundary):
    """Attention never removes a current memory from reactive recall."""
    stub = channel_boundary(sources=[_source('docs')])

    server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )
    assert next(c for c in stub.fused_kwargs['channels'] if c.name == 'memory').selection == ChunkSelection.memory()

def test_scoped_sealed_chunks_are_counted_as_candidate_exclusions(
    channel_boundary, monkeypatch,
):
    stub = channel_boundary(
        sources=[_source('docs')],
        corpus_rowids=frozenset({1, 2}),
        sealed_rowids=frozenset({8, 9}),
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )
    stub.conn.execute("UPDATE chunks SET workspace_id='other' WHERE id NOT IN ('1','8')")

    corpus, _memory_hits, _metadata = server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert corpus.sealed_excluded_count == 1
