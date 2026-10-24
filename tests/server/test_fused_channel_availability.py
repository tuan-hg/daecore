"""`search_channels` reports an unavailable memory channel as absent.

An empty result list and an unavailable channel are different facts. The fused
pass ranks whatever the index projected; when it projected no memory rows at
all, the pass says nothing about the store, and answering `[]` would claim it
ran and found nothing relevant. That claim is what let a fresh or isolated
store look healthy while every record in it stayed invisible.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import daecore.server.reads.recall as server_search_corpus
import daecore.server.reads.recall as server_search_recall
from daecore.server.lifecycle import get_context as serving_context
from tests._helpers.memory_revisions import observation_fixture
from tests._helpers.search_membership import membership_connection, memory_store_stub


class _StubSearcher:
    # No reranker scores this ranking, so none counts the query.
    reranker = SimpleNamespace(check_query=lambda _query: None)

    def __init__(self, *, corpus_rowids, memory_rowids, ranked):
        self._corpus = corpus_rowids
        self._memory = memory_rowids
        self._ranked = ranked
        self.conn = membership_connection(self._corpus, self._memory, getattr(self, "_sealed", ()))
        self.fused_kwargs = None

    def _rowids_for_facets(self, _facets, corpus_state=None):  # noqa: ARG002
        return set(self._corpus)

    def _rowids_for_memory(self, **_kwargs):
        return set(self._memory)

    def read_snapshot(self, **_kwargs):
        from contextlib import nullcontext

        return nullcontext()

    def fused_channel_search(self, *_args, **kwargs):
        from daecore.retrieval.channel_fusion import FusedSearchResults

        self.fused_kwargs = kwargs
        return FusedSearchResults(self._ranked)


@pytest.fixture
def fused_boundary(monkeypatch, request):
    from daecore.server.scoping import CorpusWorkspaceSelection

    monkeypatch.setattr(server_search_recall, 'resolve_workspace_selection', lambda *_a, **_kw: CorpusWorkspaceSelection.pinned('ws-local'))
    monkeypatch.setattr(
        server_search_recall, 'attach_evidence', lambda rows, *_a, **_kw: rows,
    )

    def _install(*, memory_rowids, ranked):
        sources = [SimpleNamespace(name='docs')]
        config = SimpleNamespace(
            sources=sources,
        )
        monkeypatch.setattr(serving_context(), 'config', lambda: config)
        stub = _StubSearcher(
            corpus_rowids={1, 2}, memory_rowids=memory_rowids, ranked=ranked,
        )
        monkeypatch.setattr(
            serving_context(),
            'query_searcher',
            lambda: stub,
        )
        request.addfinalizer(stub.conn.close)
        monkeypatch.setattr(serving_context(), 'memory_store', lambda: memory_store_stub(get=lambda _id: None))
        return stub
    return _install


def test_no_projected_memory_rows_reports_absence(fused_boundary):
    fused_boundary(memory_rowids=set(), ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []})

    corpus, memory_hits, fused_rank = server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert memory_hits is None, 'an unprojected channel is absent, not empty'
    assert fused_rank == {}




def test_projected_rows_with_no_hits_report_an_empty_channel(fused_boundary, monkeypatch):
    fused_boundary(memory_rowids={7}, ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []})
    monkeypatch.setattr(serving_context(), 'memory_store', lambda: memory_store_stub(get=lambda _id: None))

    _corpus, memory_hits, fused_rank = server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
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

    monkeypatch.setattr(serving_context(), 'memory_store', _broken)

    corpus, memory_hits, fused_rank = server_search_recall.search_channels(
        'anything', [('anything', [0.1])],

    )

    assert corpus == [{'chunk_id': 'c1'}], 'corpus survives a broken store'
    # The store fault keeps its own identity: a distinct sentinel, not the
    # `None` that means 'nothing projected'. Sharing `None` let a transient
    # store fault surface downstream as `no_memory_index_rows` — a false
    # 'run refresh' claim.
    assert memory_hits is server_search_corpus.MEMORY_STORE_UNAVAILABLE, (
        'the channel reports a store fault, not empty and not absence'
    )
    assert fused_rank == {}


def test_no_memory_rows_never_opens_the_store_at_all(fused_boundary, monkeypatch):
    """Nothing to hydrate needs no store — opening one made a broken store
    fail a recall that had nothing to ask of it."""
    fused_boundary(
        memory_rowids=set(),
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )
    opened = []

    def _record():
        opened.append(True)
        raise RuntimeError('store is locked')

    monkeypatch.setattr(serving_context(), 'memory_store', _record)

    _corpus, memory_hits, _fused_rank = server_search_recall.search_channels(
        'anything', [('anything', [0.1])],

    )

    assert opened == [], 'an empty channel must not touch the store'
    assert memory_hits is None


def test_workspace_scoping_narrows_the_corpus_channel_only(
    fused_boundary, monkeypatch,
):
    """The corpus channel carries the workspace posture; memory never does.

    Owned memory is installation-global, so intersecting it with a workspace
    row set would hide records the caller is entitled to — and would make the
    delivered order depend on which workspace happened to be active.
    """
    stub = fused_boundary(
        memory_rowids={7, 8},
        ranked={'corpus': [], 'memory': []},
    )
    stub.conn.execute("UPDATE chunks SET workspace_id='other' WHERE id='1'")

    server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )

    channels = {channel.name: channel for channel in stub.fused_kwargs['channels']}
    for name, expected in (('corpus', {2}), ('memory', {7, 8})):
        selection = channels[name].selection
        actual = {row[0] for row in stub.conn.execute(
            f'SELECT c.rowid FROM chunks c WHERE {selection.sql}', selection.parameters,
        )}
        assert actual == expected


def test_hydration_cannot_add_unranked_recovery_identities(monkeypatch, fused_boundary):
    fused_boundary(memory_rowids={7}, ranked={'memory': [{'memory_id': 'm-stale', 'score': 0.8}]})
    monkeypatch.setattr('daecore.memory.search.search_memory',
                        lambda *_a, **_kw: pytest.fail('hydration cannot search'))
    with pytest.raises(KeyError, match='m-stale'):
        server_search_recall.search_channels('query', [('query', [0.1])])


def test_memory_hydration_carries_the_query_snapshot_record_and_rank(monkeypatch, fused_boundary):
    from daecore.retrieval.channel_fusion import FusedSearchResults

    snapshot_record = SimpleNamespace(id='m-live', content='ranked exact text')
    stub = fused_boundary(memory_rowids={7}, ranked={})
    ranked = FusedSearchResults({'memory': [{'memory_id': 'm-live', 'score': .8, 'hybrid_rank': 2}]})
    ranked.memory_observations = {'m-live': observation_fixture(snapshot_record)}
    store = memory_store_stub()
    reads = []

    def read_store():
        reads.append(True)
        assert len(reads) == 1, 'hydration reopened the live store after ranking'
        return store

    monkeypatch.setattr(serving_context(), 'memory_store', read_store)
    monkeypatch.setattr(stub, 'fused_channel_search', lambda *_a, **_kw: ranked)
    _corpus, hits, ranks = server_search_recall.search_channels('query', [('query', [0.1])])
    assert hits[0].record is snapshot_record
    assert hits[0].score == .8
    assert ranks == {'m-live': {'hybrid_rank': 2}}
