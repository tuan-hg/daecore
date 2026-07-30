"""`_search_recall_channels` reports an unavailable memory channel as absent.

An empty result list and an unavailable channel are different facts. The fused
pass ranks whatever the index projected; when it projected no memory rows at
all, the pass says nothing about the store, and answering `[]` would claim it
ran and found nothing relevant. That claim is what let a fresh or isolated
store look healthy while every record in it stayed invisible.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.retrieval.channel_fusion import FusedSearchResults
from daecore.server import search as server_search


class _StubSearcher:
    def __init__(self, *, corpus_rowids, memory_rowids, ranked):
        self._corpus = corpus_rowids
        self._memory = memory_rowids
        self._ranked = ranked
        self.fused_kwargs = None

    def _rowids_for_facets(self, _facets, corpus_state=None):  # noqa: ARG002
        return set(self._corpus)

    def _rowids_for_memory(self, **_kwargs):
        return set(self._memory)

    def _oci_rank_config(self, **_kwargs):
        return None

    def fused_channel_search(self, *_args, **kwargs):
        self.fused_kwargs = kwargs
        return self._ranked


@pytest.fixture
def fused_boundary(monkeypatch):
    config = SimpleNamespace(fusion=SimpleNamespace(mode='rrf', alpha=0.6))
    monkeypatch.setattr(server, '_get_config', lambda: config)
    monkeypatch.setattr(server_search, '_workspace_rowids_for', lambda *_a: None)
    monkeypatch.setattr(server_search, '_query_variant_pairs', lambda *_a: None)
    monkeypatch.setattr(
        server_search, 'attach_evidence', lambda rows, *_a, **_kw: rows,
    )

    def _install(*, memory_rowids, ranked):
        stub = _StubSearcher(
            corpus_rowids={1, 2}, memory_rowids=memory_rowids, ranked=ranked,
        )
        monkeypatch.setattr(
            server,
            '_get_searcher',
            lambda: stub,
        )
        return stub
    return _install


def test_no_projected_memory_rows_reports_absence(fused_boundary):
    fused_boundary(memory_rowids=set(), ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []})

    corpus, memory_hits, fused_rank = server_search._search_recall_channels(
        'anything', [0.1], profile_facet='trap', tool_name='recall_risks', budget=5, dense_threshold=None,
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert memory_hits is None, 'an unprojected channel is absent, not empty'
    assert fused_rank == {}


def test_fused_expansion_metadata_survives_channel_hydration(fused_boundary):
    ranked = FusedSearchResults(
        {'corpus': [{'chunk_id': 'c1'}], 'memory': []},
        expansion_metadata={
            'triggered': True,
            'triggers': ['low_confidence'],
            'original_max_results': 5,
            'expanded_max_results': 8,
        },
    )
    fused_boundary(memory_rowids=set(), ranked=ranked)

    corpus, _memory_hits, _fused_rank = server_search._search_recall_channels(
        'anything', [0.1],
        profile_facet='trap',
        tool_name='recall_risks',
        budget=5,
        dense_threshold=None,
    )

    assert corpus.expansion_metadata == ranked.expansion_metadata


def test_projected_rows_with_no_hits_report_an_empty_channel(fused_boundary, monkeypatch):
    fused_boundary(memory_rowids={7}, ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []})
    monkeypatch.setattr(server, '_get_memory_store', lambda: SimpleNamespace(get=lambda _id: None))

    _corpus, memory_hits, fused_rank = server_search._search_recall_channels(
        'anything', [0.1], profile_facet='trap', tool_name='recall_risks', budget=5, dense_threshold=None,
    )

    assert memory_hits == [], 'the channel ran; it simply matched nothing'
    assert fused_rank == {}


def test_a_broken_memory_store_never_takes_corpus_recall_down(fused_boundary, monkeypatch):
    """Corpus results are already computed by the time the store is opened.

    Hydration opened the store before iterating, so a locked, corrupt, or
    unprovisioned store raised out of the channel helper and aborted an
    otherwise healthy federated recall instead of degrading to corpus-only.
    """
    fused_boundary(
        memory_rowids={7},
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': [{'memory_id': 'm1'}]},
    )

    def _broken():
        raise RuntimeError('store is locked')

    monkeypatch.setattr(server, '_get_memory_store', _broken)

    corpus, memory_hits, fused_rank = server_search._search_recall_channels(
        'anything', [0.1], profile_facet='trap', tool_name='recall_risks', budget=5,
        dense_threshold=None,
    )

    assert corpus == [{'chunk_id': 'c1'}], 'corpus survives a broken store'
    # The store fault keeps its own identity: a distinct sentinel, not the
    # `None` that means 'nothing projected'. Sharing `None` let a transient
    # store fault surface downstream as `no_memory_index_rows` — a false
    # 'run refresh' claim.
    assert memory_hits is server_search.MEMORY_STORE_UNAVAILABLE, (
        'the channel reports a store fault, not empty and not absence'
    )
    assert fused_rank == {}


def test_no_memory_rows_never_opens_the_store_at_all(fused_boundary, monkeypatch):
    """Nothing to hydrate needs no store — opening one made a broken store
    fail a recall that had nothing to ask of it."""
    fused_boundary(
        memory_rowids={7},
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )
    opened = []

    def _record():
        opened.append(True)
        raise RuntimeError('store is locked')

    monkeypatch.setattr(server, '_get_memory_store', _record)

    _corpus, memory_hits, _fused_rank = server_search._search_recall_channels(
        'anything', [0.1], profile_facet='trap', tool_name='recall_risks', budget=5,
        dense_threshold=None,
    )

    assert opened == [], 'an empty channel must not touch the store'
    assert memory_hits == []


def test_fused_channels_keep_candidate_headroom_without_inflating_rerank_depth(
    fused_boundary,
):
    """Candidate padding and cross-encoder depth are independent budgets."""
    stub = fused_boundary(
        memory_rowids={7},
        ranked={'corpus': [], 'memory': []},
    )

    server_search._search_recall_channels(
        'anything', [0.1],
        profile_facet='trap',
        tool_name='recall_risks',
        reconstitute=True,
        budget=50,
        dense_threshold=None,
    )

    channels = {channel.name: channel for channel in stub.fused_kwargs['channels']}
    assert channels['corpus'].top_k == 150
    assert channels['memory'].top_k == 200
    assert channels['corpus'].rerank_top_k == 50
    assert channels['memory'].rerank_top_k == 50
    assert stub.fused_kwargs['top_n'] >= 200


def test_shared_corpus_policy_owns_membership_and_reconstitution_headroom(
    monkeypatch,
):
    searcher = _StubSearcher(
        corpus_rowids={1, 2, 3},
        memory_rowids=set(),
        ranked={},
    )
    monkeypatch.setattr(
        server_search,
        '_workspace_rowids_for',
        lambda *_args: {2, 3, 4},
    )

    policy = server_search._corpus_recall_policy(
        searcher,
        SimpleNamespace(),
        content_types=None,
        profile_facet='decision',
        tool_name='recall_decisions',
        reconstitute=True,
        top_k=5,
        top_n=8,
        workspace_ids=('ws-local',),
    )

    assert policy.rowids == {2, 3}
    assert policy.top_k == 15
    assert policy.top_n == 15
    assert policy.oci_context.facet == 'decision'
    assert policy.oci_context.tool == 'recall_decisions'


def test_hydration_miss_recovers_live_store_only_records(
    fused_boundary, monkeypatch,
):
    """A stale projected id must not suppress the live-store recovery union."""
    from daecore.memory.search import MemorySearchHit

    fused_boundary(
        memory_rowids={7},
        ranked={
            'corpus': [{'chunk_id': 'c1'}],
            'memory': [{'memory_id': 'm-stale', 'score': 0.8, 'fused_rank': 1}],
        },
    )
    store = SimpleNamespace(get=lambda _memory_id: None)
    live = SimpleNamespace(
        id='m-live',
        tier=SimpleNamespace(value='long'),
        facet_confidence=None,
    )
    monkeypatch.setattr(server, '_get_memory_store', lambda: store)
    monkeypatch.setattr(
        'daecore.memory.search.search_memory',
        lambda *_args, **_kwargs: [
            MemorySearchHit(record=live, score=0.7, reasons=['lexical recovery']),
        ],
    )

    _corpus, memory_hits, _ranks = server_search._search_recall_channels(
        'anything', [0.1],
        profile_facet='trap',
        tool_name='recall_risks',
        budget=5,
        dense_threshold=None,
    )

    assert [hit.record.id for hit in memory_hits] == ['m-live']


def test_memory_hydration_carries_shared_rank_metadata(
    fused_boundary, monkeypatch,
):
    """The final post-store cut still needs the fused pass's rank basis."""
    fused_boundary(
        memory_rowids={7},
        ranked={
            'corpus': [],
            'memory': [
                {
                    'memory_id': 'm-live',
                    'score': 0.8,
                    'hybrid_rank': 2,
                },
            ],
        },
    )
    live = SimpleNamespace(
        id='m-live',
        tier=SimpleNamespace(value='long'),
        facet_confidence=None,
    )
    monkeypatch.setattr(
        server,
        '_get_memory_store',
        lambda: SimpleNamespace(get=lambda _memory_id: live),
    )

    _corpus, memory_hits, rank_metadata = (
        server_search._search_recall_channels(
            'anything', [0.1],
            profile_facet='trap',
            tool_name='recall_risks',
            budget=5,
            dense_threshold=None,
        )
    )

    assert [hit.record.id for hit in memory_hits] == ['m-live']
    assert rank_metadata == {'m-live': {'hybrid_rank': 2}}
