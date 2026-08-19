"""Shared-budget, dormancy, and sealed-row recall channel contracts."""
from __future__ import annotations

from daecore.server import search as server_search
from tests.server.test_recall_channel_fusion import (
    _source,
)
from tests.server.test_recall_channel_fusion import (
    channel_boundary as _channel_boundary_fixture,
)

channel_boundary = _channel_boundary_fixture


def test_delivery_budget_creates_no_per_channel_reservation(channel_boundary):
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    channels = {channel.name: channel for channel in stub.fused_kwargs['channels']}
    assert channels['corpus'].top_k == 10
    assert channels['memory'].top_k == 40
    assert stub.fused_kwargs['budget'] == 10


def test_the_index_membership_gate_is_structural_only(channel_boundary):
    """Dormancy never narrows index membership.

    The gate admits every current projected row; attention is applied after
    hydration, against the STORE copy. Threading a posture into the index
    prefilter would decide eligibility from a projection that can lag the
    record by one outbox hop — and would make a dormant record unsearchable
    rather than merely outside the active working set.
    """
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )
    assert stub.memory_kwargs == {}

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
        include_dormant=False,
    )
    assert stub.memory_kwargs == {}


def test_scoped_sealed_chunks_are_counted_as_candidate_exclusions(
    channel_boundary, monkeypatch,
):
    channel_boundary(
        sources=[_source('docs')],
        corpus_rowids=frozenset({1, 2}),
        sealed_rowids=frozenset({8, 9}),
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )
    monkeypatch.setattr(
        server_search,
        '_workspace_rowids_for',
        lambda *_args: {1, 8},
    )

    corpus, _memory_hits, _metadata = server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert corpus.sealed_excluded_count == 1
