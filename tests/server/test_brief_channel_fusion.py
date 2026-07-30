"""`brief` federates corpus and store memory through ONE cross-encoder pass.

The composed bundle used to run two serial reranks over the same index — the
corpus entry, then the memory channel's own `hybrid_search` inside
`retrieve_memory_context` — which paid for the recall's dominant cost twice and
left the two channels' scores on incomparable scales. These tests pin the
converted shape: one batched scoring pass, a scoring window composed PER
channel (so the corpus:memory volume asymmetry cannot starve memory out of
being scored), and the bundle-specific behavior that must survive the change —
separate corpus/memory budgets, the source-profile caps, the historical
snapshot, and the degraded-store path.
"""
from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests._server_test_helpers import _load_server_with_config, _stub_deps

_stub_deps()

import daecore.server as server  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from daecore.server import search as server_search  # noqa: E402
from daecore.server.scoping import CorpusWorkspaceSelection  # noqa: E402

# Two sources, neither reconstituting, so the end-to-end tests exercise the
# fused pass rather than entry reassembly (which has its own coverage).
_TWO_SOURCE_TOML = (
    'schema_version = 1\n'
    '[[sources]]\n'
    'name = "docs"\n'
    'path = "docs/guide.md"\n'
    '[[sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
)

_RECONSTITUTING_TOML = (
    'schema_version = 1\n'
    '[[sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
    'reconstitute = true\n'
)


# ---------------------------------------------------------------------------
# Channel-composition boundary — what `_search_brief_channels` hands the pass
# ---------------------------------------------------------------------------

class _StubSearcher:
    """Records the channel spec the fused pass is asked to rank."""

    chunk_count = 8

    def __init__(self, *, corpus_rowids, memory_rowids, ranked, source_rowids=None):
        self._corpus = corpus_rowids
        self._memory = memory_rowids
        self._source_rowids = source_rowids or {}
        self._ranked = ranked
        self.fused_kwargs = None
        self.memory_kwargs = None
        self.sources_asked: list[str] = []

    def _rowids_for_facets(self, _facets, corpus_state=None):  # noqa: ARG002
        return set(self._corpus)

    def _rowids_for_source(self, source):
        self.sources_asked.append(source)
        return set(self._source_rowids.get(source, ()))

    def _rowids_for_memory(self, **kwargs):
        self.memory_kwargs = kwargs
        return set(self._memory)

    def fused_channel_search(self, *_args, **kwargs):
        self.fused_kwargs = kwargs
        return self._ranked


@pytest.fixture
def channel_boundary(monkeypatch):
    """Install a stub searcher and neutralize everything outside the channels."""

    def _install(*, sources, memory_rowids=frozenset({7}), ranked=None,
                 source_rowids=None, corpus_rowids=frozenset({1, 2})):
        config = SimpleNamespace(
            fusion=SimpleNamespace(mode='rrf', alpha=0.6),
            sources=sources,
        )
        monkeypatch.setattr(server, '_get_config', lambda: config)
        monkeypatch.setattr(
            server_search, '_resolve_scoping',
            lambda *_a, **_kw: (
                CorpusWorkspaceSelection.merged(), ('ws-local',), 0.25,
            ),
        )
        monkeypatch.setattr(server_search, '_workspace_rowids_for', lambda *_a: None)
        monkeypatch.setattr(server_search, '_query_variant_pairs', lambda *_a: None)
        monkeypatch.setattr(
            server_search, 'attach_evidence', lambda rows, *_a, **_kw: rows,
        )
        stub = _StubSearcher(
            corpus_rowids=set(corpus_rowids),
            memory_rowids=set(memory_rowids),
            ranked=ranked if ranked is not None else {},
            source_rowids=source_rowids,
        )
        monkeypatch.setattr(server, '_get_searcher', lambda: stub)
        return stub

    return _install


def _source(name, *, reconstitute=False):
    return SimpleNamespace(name=name, reconstitute=reconstitute)


def _channels_by_name(stub):
    return {channel.name: channel for channel in stub.fused_kwargs['channels']}


def test_each_channel_sizes_its_own_scoring_window(channel_boundary):
    """One shared depth would provision the pass off the wrong budget.

    Corpus and memory carry SEPARATE bundle budgets, so each channel's
    cross-encoder window resolves off its own — that is the guarantee that the
    ~11:1 volume asymmetry cannot starve memory out of being scored.
    """
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=6, dense_threshold=0.20,
    )

    channels = _channels_by_name(stub)
    assert channels['corpus'].rerank_top_k == 10
    assert channels['memory'].rerank_top_k == 6
    # Candidate/output headroom is a separate budget from scoring depth: the
    # memory pool stays bounded at the delivered budget plus its 4x padding for
    # post-scoring lifecycle attrition.
    assert channels['memory'].top_k == 24


def test_lifecycle_and_reconstitution_padding_never_widen_the_rerank_window(
    channel_boundary,
):
    """Over-fetch pads candidates for post-scoring attrition, not the pass."""
    stub = channel_boundary(sources=[_source('errors', reconstitute=True)])

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    channels = _channels_by_name(stub)
    assert channels['corpus'].top_k == 30
    assert channels['corpus'].rerank_top_k == 10
    assert channels['memory'].top_k == 40
    assert channels['memory'].rerank_top_k == 10
    # Candidate admission must be at least as deep as every downstream pool.
    assert stub.fused_kwargs['top_n'] >= 40


def test_memory_channel_stays_workspace_invariant_and_coordinate_exempt(
    channel_boundary,
):
    """Memory is installation-global; joining the pass must not scope it."""
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    memory = _channels_by_name(stub)['memory']
    assert memory.local_workspace_ids is None
    assert memory.foreign_floor is None
    assert memory.dense_threshold is None
    assert memory.oci_config.mode == 'off'


def test_corpus_channel_keeps_local_preference_and_the_foreign_floor(
    channel_boundary,
):
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    corpus = _channels_by_name(stub)['corpus']
    assert corpus.local_workspace_ids == ('ws-local',)
    assert corpus.foreign_floor == 0.25
    assert corpus.dense_threshold == 0.20


def test_dormant_posture_reaches_the_memory_membership_gate(channel_boundary):
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
        include_dormant=True,
    )

    assert stub.memory_kwargs == {
        'include_candidates': True, 'include_dormant': True,
    }


def test_unprojected_memory_index_reports_absence_not_emptiness(channel_boundary):
    """`[]` would claim the channel ran; the lexical fallback needs None."""
    channel_boundary(
        sources=[_source('docs')],
        memory_rowids=frozenset(),
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )

    corpus, memory_hits = server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert memory_hits is None


def test_projected_rows_with_no_hits_report_an_empty_channel(
    channel_boundary, monkeypatch,
):
    channel_boundary(
        sources=[_source('docs')],
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': []},
    )
    monkeypatch.setattr(
        server, '_get_memory_store', lambda: SimpleNamespace(get=lambda _id: None),
    )

    _corpus, memory_hits = server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    assert memory_hits == [], 'the channel ran; it simply matched nothing'


def test_a_broken_memory_store_never_takes_the_corpus_channel_down(
    channel_boundary, monkeypatch,
):
    """The store fault keeps its own identity: a distinct sentinel, not the
    `None` that means 'nothing projected'. Sharing `None` let a transient
    store fault surface downstream as `no_memory_index_rows` — a false
    'run refresh' claim."""
    channel_boundary(
        sources=[_source('docs')],
        ranked={'corpus': [{'chunk_id': 'c1'}], 'memory': [{'memory_id': 'm1'}]},
    )

    def _broken():
        raise RuntimeError('store is locked')

    monkeypatch.setattr(server, '_get_memory_store', _broken)

    corpus, memory_hits = server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
    )

    assert corpus == [{'chunk_id': 'c1'}]
    assert memory_hits is server_search.MEMORY_STORE_UNAVAILABLE
    assert memory_hits is not None, 'a store fault must not read as absence'


def test_source_profile_gives_every_profiled_source_its_own_channel(
    channel_boundary,
):
    """The per-source caps ARE the profile: one pooled channel would let a
    single source consume the whole budget."""
    stub = channel_boundary(
        sources=[_source('lessons'), _source('errors'), _source('handoffs')],
        source_rowids={'lessons': {1}, 'errors': {2}},
    )

    server_search._search_brief_channels(
        'anything', [0.1], max_corpus=10, max_memory=10, dense_threshold=0.20,
        source_profile='reflex_actionable',
    )

    channels = _channels_by_name(stub)
    assert set(channels) == {'corpus:lessons', 'corpus:errors', 'memory'}
    assert channels['corpus:lessons'].top_k == 4
    assert channels['corpus:errors'].top_k == 3
    assert channels['corpus:lessons'].rerank_top_k == 4
    assert stub.sources_asked == ['lessons', 'errors']


def test_source_profile_assembles_in_profile_order_within_the_corpus_budget(
    channel_boundary,
):
    channel_boundary(
        sources=[_source('lessons'), _source('errors')],
        source_rowids={'lessons': {1}, 'errors': {2}},
        memory_rowids=frozenset(),
        ranked={
            'corpus:lessons': [{'chunk_id': f'l{i}'} for i in range(4)],
            'corpus:errors': [{'chunk_id': f'e{i}'} for i in range(3)],
            'memory': [],
        },
    )

    corpus, _memory = server_search._search_brief_channels(
        'anything', [0.1], max_corpus=5, max_memory=10, dense_threshold=0.20,
        source_profile='reflex_actionable',
    )

    assert [row['chunk_id'] for row in corpus] == ['l0', 'l1', 'l2', 'l3', 'e0']


# ---------------------------------------------------------------------------
# End-to-end — one scoring pass through the real searcher
# ---------------------------------------------------------------------------

class _CountingReranker:
    """Records every rerank invocation and the batch it was handed."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def rerank(self, query, passages, batch_size=16):  # noqa: ARG002
        passages = list(passages)
        self.calls.append(passages)
        for passage in passages:
            yield float(len(passage))


def _fused_searcher(*, corpus=6, memory=6, corpus_sources=('docs',)):
    """A real searcher over a minimal in-memory index of both row classes."""
    # The MCP tool guard runs a tool on a worker thread; the served searcher is
    # a daemon singleton shared across them.
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        'CREATE TABLE chunks (id TEXT, content TEXT, memory_id TEXT, '
        'source TEXT, source_path TEXT, title TEXT, corpus_state TEXT, '
        'served_to TEXT, invalid_at TEXT, attention TEXT)'
    )
    for i in range(corpus):
        source = corpus_sources[i % len(corpus_sources)]
        conn.execute(
            'INSERT INTO chunks VALUES (?, ?, NULL, ?, ?, ?, ?, NULL, NULL, NULL)',
            (f'c{i}', f'corpus passage {i} ' + 'x' * (40 - i), source,
             f'{source}/{i}.md', f'C{i}', 'live'),
        )
    for i in range(memory):
        conn.execute(
            'INSERT INTO chunks VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)',
            (f'm{i}', f'memory note {i} ' + 'y' * (30 - i), f'mem_{i}', 'memory',
             f'memory://mem_{i}', 'established'),
        )
    conn.commit()

    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher.conn = conn
    searcher._facet_rowids_cache = {}
    searcher._rowids_cache = {}
    searcher._reranker = None
    searcher._reranker_init_attempted = True
    rows = conn.execute('SELECT rowid, memory_id FROM chunks').fetchall()
    order = [int(r['rowid']) for r in rows]

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        return rankings, [list(order)], {rid: 0.9 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    return searcher


@pytest.fixture
def fused_brief(monkeypatch):
    """Drive `brief` over the real fused pass with a counting cross-encoder."""

    def _install(toml_text=_TWO_SOURCE_TOML, *, memory=6, corpus_sources=('docs',)):
        srv, _path = _load_server_with_config(toml_text)
        srv._cache_clear()
        searcher = _fused_searcher(memory=memory, corpus_sources=corpus_sources)
        reranker = _CountingReranker()
        searcher._reranker = reranker
        searcher._init_reranker = lambda: None  # type: ignore[method-assign]
        record = SimpleNamespace(
            id='mem_0',
            tier=SimpleNamespace(value='long'),
            facet_confidence=None,
        )
        monkeypatch.setattr(srv, '_get_searcher', lambda: searcher)
        monkeypatch.setattr(srv, '_embed', lambda _q: [0.1])
        monkeypatch.setattr(
            srv, '_get_memory_store',
            lambda: SimpleNamespace(get=lambda memory_id: (
                record if memory_id == 'mem_0' else None
            )),
        )
        monkeypatch.setattr(server_search, '_workspace_rowids_for', lambda *_a: None)
        # Telemetry has its own coverage and writes outside the test tree.
        monkeypatch.setattr(
            'daecore.observability.query_log.append_recall',
            lambda **_kwargs: None,
        )
        # Adaptive depth deliberately RE-RUNS the whole fused pass at the next
        # ladder value, so pin it off: these assertions are about fusion, not
        # about the expansion ladder (which has its own coverage).
        monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'off')
        return srv, reranker

    return _install


def test_brief_runs_exactly_one_cross_encoder_pass(fused_brief, monkeypatch):
    srv, reranker = fused_brief()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    srv.brief('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1, 'the cross-encoder must run once per brief'
    scored = reranker.calls[0]
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)


def test_brief_query_log_stamps_the_corpus_embedder_outage(fused_brief, monkeypatch):
    """The durable query log is what degradation-rate metrics read.

    A brief whose body discloses a BM25-only corpus ranking must not log a
    healthy hybrid corpus channel through the same outage — the memory half
    of the identical channel_status already stamps it, and one logged row
    contradicting itself sent an operator hunting a phantom asymmetry.
    """
    from daecore.server.scoping import CorpusWorkspaceSelection

    srv, _reranker = fused_brief()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )
    # A resolved workspace: 'corpus_workspace_unresolved' deliberately
    # outranks the embedder reason, and this test pins the embedder stamp.
    monkeypatch.setattr(
        srv, '_resolve_scoping',
        lambda *_a, **_kw: (CorpusWorkspaceSelection.merged(), None, None),
    )

    def _raise(_query):
        raise RuntimeError('embedder bundle missing')
    monkeypatch.setattr(srv, '_embed', _raise)
    captured: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: captured.update(kwargs),
    )

    srv.brief('how does the deploy pipeline work?')

    corpus = captured['channel_status']['corpus']
    assert corpus['degraded'] is True
    assert corpus['degradation_reason'] == 'corpus_embedder_unavailable'


def test_brief_scores_both_channels_on_a_keyword_query(fused_brief, monkeypatch):
    """The keyword cap is a small absolute number.

    Resolved once over a concatenated window it would score only that window's
    front and hand whichever channel sits second zero scored candidates.
    """
    srv, reranker = fused_brief()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    srv.brief('stale index deployment rollback')

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert any(p.startswith('memory note') for p in scored), (
        'the memory channel must receive scored candidates on keyword queries'
    )


def test_brief_hands_scored_hits_to_the_store_side_stages(fused_brief, monkeypatch):
    """Store-side lifecycle gating stays downstream; retrieval must not repeat."""
    srv, _reranker = fused_brief()
    seen = {}

    def _capture(_store, _query, **kwargs):
        seen.update(kwargs)
        return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context', _capture,
    )

    srv.brief('how does the deploy pipeline work?')

    assert seen['prefetched'] is True
    assert seen['prefetched_hits'] is not None
    # A second ranking of the same query is exactly what fusion removes.
    assert 'searcher' not in seen
    assert 'query_embedding' not in seen


def test_brief_reports_an_absent_memory_projection_as_absence(
    fused_brief, monkeypatch,
):
    """An unprojected index must still reach the labeled lexical fallback.

    `[]` would claim the channel ran and matched nothing, which is what let a
    fresh or isolated store look healthy while every record stayed invisible.
    """
    srv, _reranker = fused_brief(memory=0)
    seen = {}

    def _capture(_store, _query, **kwargs):
        seen.update(kwargs)
        return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context', _capture,
    )

    srv.brief('how does the deploy pipeline work?')

    assert seen['prefetched'] is True
    assert seen['prefetched_hits'] is None


def test_brief_renders_both_channels_from_the_one_pass(fused_brief, monkeypatch):
    srv, reranker = fused_brief()
    memory_item = {
        'memory_id': 'mem_0',
        'tier': 'long',
        'attention': 'established',
        'text': 'memory note 0',
        'score': 0.8,
        'score_kind': 'hybrid_fused',
        'rank': 1,
    }
    delivered_keys = set(memory_item)
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {
            'channel': 'generated_memory',
            'items': [memory_item],
            'ranking_pipeline': 'memory_hybrid',
            'score_kind': 'hybrid_fused',
            'degraded': False,
            'degradation_reason': None,
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
        },
    )

    body = srv.brief('how does the deploy pipeline work?', format='json')

    assert len(reranker.calls) == 1
    payload = json.loads(body)
    channels = [section['channel'] for section in payload['sections']]
    assert channels == ['corpus', 'generated_memory']
    assert payload['sections'][0]['items'], 'the corpus section must be composed'
    assert payload['sections'][1]['items'], 'the memory section must be composed'
    assert payload['guardrails']['memory_ranking_pipeline'] == 'memory_hybrid'
    # The bundle keeps SEPARATE per-section budgets, so it needs no shared cut
    # and must not stamp the pass's internal rank basis onto delivered items —
    # that would widen the published bundle's item shape.
    assert set(memory_item) == delivered_keys
    assert set(payload['sections'][1]['items'][0]) == delivered_keys


def test_brief_still_degrades_visibly_when_the_store_is_unavailable(
    fused_brief, monkeypatch,
):
    """A broken store is a fact about ONE channel; the corpus survives it."""
    srv, reranker = fused_brief()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(srv, '_get_memory_store', _broken)

    body = srv.brief('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1
    assert '# Agent context for: how does the deploy pipeline work?' in body
    assert 'memory_store_unavailable' in body
    assert 'corpus passage' in body


def test_brief_store_outage_is_not_reported_as_an_absent_projection(
    fused_brief, monkeypatch,
):
    """Ranked memory rows + an unopenable store is a STORE fault.

    Labeling it `no_memory_index_rows` advised a refresh that fixes nothing
    and dressed the outage as the fresh-install lexical fallback. The store
    stage must not even run: a second open attempt can succeed and mint
    exactly that mislabel.
    """
    srv, _reranker = fused_brief()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(srv, '_get_memory_store', _broken)
    composer_calls: list[dict] = []
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **kw: composer_calls.append(kw) or {'items': []},
    )

    body = srv.brief('how does the deploy pipeline work?', format='json')

    payload = json.loads(body)
    assert 'memory_store_unavailable' in (
        payload['guardrails']['memory_filtered_reasons']
    )
    assert 'no_memory_index_rows' not in body
    assert composer_calls == [], 'the store stage must not run on a store fault'


def test_brief_as_of_resolves_history_over_the_fused_results(
    fused_brief, monkeypatch,
):
    srv, reranker = fused_brief()
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )
    applied = {}

    def _apply_as_of(results, _as_of, _store):
        applied['corpus_rows'] = len(results)
        return list(results), 1, 0, 0

    monkeypatch.setattr('daecore.memory.as_of.apply_as_of', _apply_as_of)
    monkeypatch.setattr(
        'daecore.memory.as_of.resolve_history',
        lambda *_a, **_kw: ([], 0, 2, 0),
    )

    body = srv.brief(
        'how does the deploy pipeline work?',
        as_of='2020-01-01',
        format='json',
    )

    assert len(reranker.calls) == 1
    assert applied['corpus_rows'] > 0, 'the snapshot must see the fused results'
    payload = json.loads(body)
    assert payload['as_of'] == {
        'requested': '2020-01-01', 'applied': True,
        'substituted': 1, 'dropped': 2, 'expanded': 0,
    }


def test_brief_source_profile_runs_one_pass_over_every_profiled_source(
    fused_brief, monkeypatch,
):
    srv, reranker = fused_brief(
        'schema_version = 1\n'
        '[[sources]]\n'
        'name = "lessons"\n'
        'path = "docs/lessons.md"\n'
        '[[sources]]\n'
        'name = "errors"\n'
        'path = "docs/errors.md"\n',
        corpus_sources=('lessons', 'errors'),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )

    body = srv.brief(
        'stale index deployment rollback',
        source_profile='reflex_actionable',
        format='json',
    )

    assert len(reranker.calls) == 1, (
        'a profile must not reintroduce one rerank pass per source'
    )
    # Every profiled source reached the one batch, so the caps are applied over
    # candidates that were actually scored.
    scored = reranker.calls[0]
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)
    sources = {item['source'] for item in json.loads(body)['sections'][0]['items']}
    assert sources == {'lessons', 'errors'}


def test_brief_reconstituting_corpus_keeps_one_pass(fused_brief, monkeypatch):
    srv, reranker = fused_brief(_RECONSTITUTING_TOML)
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )

    srv.brief('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1
