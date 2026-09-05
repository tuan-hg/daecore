"""`recall` federates corpus and store memory through ONE cross-encoder pass.

Recall used to run two serial reranks over the same index — the corpus entry,
then the memory channel's own `hybrid_search` inside
`retrieve_memory_context` — which paid for the recall's dominant cost twice and
left the two channels' scores on incomparable scales. These tests pin the
converted shape: one batched scoring pass over one globally ordered top-50
window, with no channel reservation, plus the packet behavior that must
survive the change — the single shared delivered-item cut on that order by the
Composer, the historical snapshot, and the degraded-store path.
"""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._server_test_helpers import _load_server_with_config, _stub_deps

_stub_deps()

import daecore.server as server  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from daecore.server import search as server_search  # noqa: E402
from daecore.server.scoping import CorpusWorkspaceSelection  # noqa: E402

# Two sources, neither reconstituting, so the end-to-end tests exercise the
# fused pass rather than entry reassembly (which has its own coverage).
_TWO_SOURCE_TOML = (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "docs"\n'
    'path = "docs/guide.md"\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
)

_RECONSTITUTING_TOML = (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
    'reconstitute = true\n'
)


# ---------------------------------------------------------------------------
# Channel-composition boundary — what `_search_recall_channels` hands the pass
# ---------------------------------------------------------------------------

class _StubSearcher:
    """Records the channel spec the fused pass is asked to rank."""

    chunk_count = 8

    def __init__(
        self,
        *,
        corpus_rowids,
        memory_rowids,
        ranked,
        source_rowids=None,
        sealed_rowids=None,
    ):
        self._corpus = corpus_rowids
        self._sealed = set(sealed_rowids or ())
        self._memory = memory_rowids
        self._source_rowids = source_rowids or {}
        self._ranked = ranked
        self.fused_kwargs = None
        self.memory_kwargs = None
        self.sources_asked: list[str] = []

    def _rowids_for_facets(self, _facets, corpus_state=None):  # noqa: ARG002
        if corpus_state == 'sealed':
            return set(self._sealed)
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
                 source_rowids=None, corpus_rowids=frozenset({1, 2}),
                 sealed_rowids=frozenset()):
        config = SimpleNamespace(
            fusion=SimpleNamespace(mode='rrf', alpha=0.6),
            sources=sources,
        )
        monkeypatch.setattr(server, '_get_config', lambda: config)
        monkeypatch.setattr(
            server,
            '_configured_source_entries',
            lambda *_a, **_kw: tuple(
                SimpleNamespace(workspace_id='', source=source)
                for source in sources
            ),
        )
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
            sealed_rowids=sealed_rowids,
        )
        monkeypatch.setattr(server, '_get_searcher', lambda: stub)
        return stub

    return _install


def _source(name, *, reconstitute=False):
    return SimpleNamespace(name=name, reconstitute=reconstitute)


def _channels_by_name(stub):
    return {channel.name: channel for channel in stub.fused_kwargs['channels']}


def test_lifecycle_and_reconstitution_padding_never_widen_the_rerank_window(
    channel_boundary,
):
    """Over-fetch pads candidates for post-scoring attrition, not the pass.

    The rerank window is a property of the combined recall (the hard 50-pair
    ceiling inside ``fused_channel_search``), never of a channel — so there
    must be NO channel field or call kwarg through which the 3x/4x padding
    below could reach rerank sizing. Re-adding one is the regression this
    test is named for.
    """
    stub = channel_boundary(sources=[_source('errors', reconstitute=True)])

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    channels = _channels_by_name(stub)
    assert channels['corpus'].top_k == 30
    assert channels['memory'].top_k == 40
    # Candidate admission must be at least as deep as every downstream pool.
    assert stub.fused_kwargs['top_n'] >= 40
    # The padded sizes above must have no path into the scored pass: no
    # per-channel window field, no window kwarg on the fused call.
    assert 'rerank_top_k' not in stub.fused_kwargs
    assert all(
        not hasattr(channel, 'rerank_top_k')
        for channel in stub.fused_kwargs['channels']
    )


def test_memory_channel_stays_workspace_invariant_and_coordinate_exempt(
    channel_boundary,
):
    """Memory is installation-global; joining the pass must not scope it."""
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    memory = _channels_by_name(stub)['memory']
    assert memory.local_workspace_ids is None
    assert memory.foreign_floor is None
    assert memory.dense_threshold is None
    # Coordinate re-ranking is retired: a channel carries no coordinate
    # posture field through which it could return.
    assert not hasattr(memory, 'oci_config')
    assert not hasattr(memory, 'oci_context')


def test_corpus_channel_keeps_local_preference_and_the_foreign_floor(
    channel_boundary,
):
    stub = channel_boundary(sources=[_source('docs')])

    server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    corpus = _channels_by_name(stub)['corpus']
    assert corpus.local_workspace_ids == ('ws-local',)
    assert corpus.foreign_floor == 0.25
    assert corpus.dense_threshold == 0.20


def test_unprojected_memory_index_reports_absence_not_emptiness(channel_boundary):
    """`[]` would claim the channel ran; the lexical fallback needs None."""
    channel_boundary(
        sources=[_source('docs')],
        memory_rowids=frozenset(),
        ranked={'corpus': [{'chunk_id': corp_ref('boundary-c1')}], 'memory': []},
    )

    corpus, memory_hits, rank_metadata = server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    assert corpus == [{'chunk_id': corp_ref('boundary-c1')}]
    assert memory_hits is None
    assert rank_metadata == {}


def test_projected_rows_with_no_hits_report_an_empty_channel(
    channel_boundary, monkeypatch,
):
    channel_boundary(
        sources=[_source('docs')],
        ranked={'corpus': [{'chunk_id': corp_ref('boundary-c1')}], 'memory': []},
    )
    monkeypatch.setattr(
        server, '_get_memory_store', lambda: SimpleNamespace(get=lambda _id: None),
    )

    _corpus, memory_hits, _rank_metadata = server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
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
        ranked={
            'corpus': [{'chunk_id': corp_ref('boundary-c1')}],
            'memory': [{'memory_id': mem_ref('boundary-m1')}],
        },
    )

    def _broken():
        raise RuntimeError('store is locked')

    monkeypatch.setattr(server, '_get_memory_store', _broken)

    corpus, memory_hits, _rank_metadata = server_search._search_recall_channels(
        'anything', [0.1], budget=10, dense_threshold=0.20,
    )

    assert corpus == [{'chunk_id': corp_ref('boundary-c1')}]
    assert memory_hits is server_search.MEMORY_STORE_UNAVAILABLE
    assert memory_hits is not None, 'a store fault must not read as absence'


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
            (corp_ref(str(i)), f'corpus passage {i} ' + 'x' * (40 - i), source,
             f'{source}/{i}.md', f'C{i}', 'live'),
        )
    for i in range(memory):
        conn.execute(
            'INSERT INTO chunks VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)',
            (f'm{i}', f'memory note {i} ' + 'y' * (30 - i), mem_ref(str(i)), 'memory',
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
        return rankings, [list(order)], {rid: 0.9 for rid in order}

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    return searcher


@pytest.fixture
def fused_recall(monkeypatch):
    """Drive `recall` over the real fused pass with a counting cross-encoder."""

    def _install(toml_text=_TWO_SOURCE_TOML, *, memory=6, corpus_sources=('docs',)):
        srv, _path = _load_server_with_config(toml_text)
        searcher = _fused_searcher(memory=memory, corpus_sources=corpus_sources)
        reranker = _CountingReranker()
        searcher._reranker = reranker
        searcher._init_reranker = lambda: None  # type: ignore[method-assign]
        record = SimpleNamespace(
            id=mem_ref('0'),
            tier=SimpleNamespace(value='long'),
            facet_confidence=None,
        )
        monkeypatch.setattr(srv, '_get_searcher', lambda: searcher)
        monkeypatch.setattr(srv, '_embed', lambda _q: [0.1])
        monkeypatch.setattr(
            srv, '_get_memory_store',
            lambda: SimpleNamespace(get=lambda memory_id: (
                record if memory_id == mem_ref('0') else None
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


def test_recall_runs_exactly_one_cross_encoder_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    srv.recall('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1, 'the cross-encoder must run once per recall'
    scored = reranker.calls[0]
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)


def test_recall_query_log_stamps_the_corpus_embedder_outage(fused_recall, monkeypatch):
    """The durable query log is what degradation-rate metrics read.

    A recall whose body discloses a BM25-only corpus ranking must not log a
    healthy hybrid corpus channel through the same outage — the memory half
    of the identical channel_status already stamps it, and one logged row
    contradicting itself sent an operator hunting a phantom asymmetry.
    """
    from daecore.server.scoping import CorpusWorkspaceSelection

    srv, _reranker = fused_recall()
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

    srv.recall('how does the deploy pipeline work?')

    corpus = captured['channel_status']['corpus']
    assert corpus['degraded'] is True
    assert corpus['degradation_reason'] == 'corpus_embedder_unavailable'


def test_a_stitched_recall_still_writes_a_valid_query_log_entry(
    fused_recall, monkeypatch,
):
    """Stitching absorbs sibling fragments; the log must still balance.

    A stitched unit is delivered as ONE atom, so its absorbed siblings have no
    delivered row. They are logged as `computed_only` with a
    `stitched_into_sibling` reason — otherwise a chunk retrieval genuinely
    returned is recorded nowhere and the corpus channel undercounts. The count
    fields are the thing to prove: `chunk_count` and
    `channel_status.*.delivered_rows` are cross-checked against the logged
    chunks, and a mismatch does not warn — it silently discards the ENTIRE
    recall entry.
    """
    from daecore.observability import query_log
    from daecore.observability.semconv import validate_event_record

    srv, _reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )
    # Give every corpus row the structure coordinates stitching keys on, with
    # short bodies so the joined unit still fits the top ladder rung and the
    # unit actually forms.
    from daecore.retrieval import context_composer

    real_compose = context_composer.compose_context_bundle

    def _stitchable(query, corpus_results, memory_context, **kwargs):
        for ordinal, result in enumerate(corpus_results):
            result['parent_id'] = 'docs/guide.md#one-section'
            result['passage_ordinal'] = ordinal
            result['text'] = f'fragment {ordinal}'
        return real_compose(query, corpus_results, memory_context, **kwargs)

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle', _stitchable,
    )
    captured: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: captured.update(kwargs),
    )

    srv.recall('how does the deploy pipeline work?')

    rows = captured['results']
    stitched = [
        row for row in rows
        if row.get('drop_reason') == 'stitched_into_sibling'
    ]
    assert stitched, 'the fixture did not actually stitch anything'
    assert all(row['shown'] == 'computed_only' for row in stitched)
    assert all(row['memory_id'] is None for row in stitched)

    # Build the entry exactly as the writer does and validate it. Zero issues
    # is the assertion: any count disagreement is a dropped entry, not a
    # degraded one.
    entry = query_log._build_entry(
        tool='recall',
        query='how does the deploy pipeline work?',
        results=rows,
        duration_ms=1.0,
        max_results=captured.get('max_results'),
        agent_runtime=captured.get('agent_runtime'),
        agent_session=captured.get('agent_session'),
        recall_focus=captured.get('recall_focus'),
        focus_explicit=captured.get('focus_explicit'),
        strict_role_inventory=captured.get('strict_role_inventory'),
        inspection_hint_reasons=captured.get('inspection_hint_reasons'),
        channel_status=captured.get('channel_status'),
    )
    assert validate_event_record('queries', entry) == []
    # The absorbed fragments are accounted for without being counted as
    # results the caller received.
    assert entry['chunk_count'] == sum(
        1 for row in rows if row.get('shown') != 'computed_only'
    )
    assert entry['channel_status']['corpus']['computed_only_rows'] >= len(stitched)


def test_recall_scores_both_channels_on_a_keyword_query(fused_recall, monkeypatch):
    """Keyword-shaped input receives the same shared rerank as prose."""
    srv, reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    srv.recall('stale index deployment rollback')

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert any(p.startswith('memory note') for p in scored), (
        'the memory channel must receive scored candidates on keyword queries'
    )


def test_recall_hands_scored_hits_to_the_store_side_stages(fused_recall, monkeypatch):
    """Store-side lifecycle gating stays downstream; retrieval must not repeat."""
    srv, _reranker = fused_recall()
    seen = {}

    def _capture(_store, _query, **kwargs):
        seen.update(kwargs)
        return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context', _capture,
    )

    srv.recall('how does the deploy pipeline work?')

    assert seen['prefetched'] is True
    assert seen['prefetched_hits'] is not None
    # A second ranking of the same query is exactly what fusion removes.
    assert 'searcher' not in seen
    assert 'query_embedding' not in seen


def test_recall_reports_an_absent_memory_projection_as_absence(
    fused_recall, monkeypatch,
):
    """An unprojected index must still reach the labeled lexical fallback.

    `[]` would claim the channel ran and matched nothing, which is what let a
    fresh or isolated store look healthy while every record stayed invisible.
    """
    srv, _reranker = fused_recall(memory=0)
    seen = {}

    def _capture(_store, _query, **kwargs):
        seen.update(kwargs)
        return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context', _capture,
    )

    srv.recall('how does the deploy pipeline work?')

    assert seen['prefetched'] is True
    assert seen['prefetched_hits'] is None


def test_recall_delivers_both_channels_from_the_one_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    memory_item = {
        'memory_id': mem_ref('0'),
        'kind': 'owned_memory',
        'text': 'memory note 0',
        'score': 0.8,
        'score_kind': 'hybrid_fused',
        'rank': 1,
    }
    logged: dict = {}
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
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: logged.update(kwargs),
    )

    body = srv.recall('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1
    # One flat packet, both channels inside it, no grouping to reorder them.
    assert f'id="{mem_ref("0")}"' in body
    assert 'corpus passage' in body
    assert logged['channel_status']['corpus']['delivered_rows'] > 0
    assert logged['channel_status']['memory']['delivered_rows'] == 1
    # The Composer cuts ONE shared budget on the fused order, so the memory
    # row's logged rank is its position in the DELIVERED packet — not the
    # rank=1 its own channel handed in.
    delivered = [r for r in logged['results'] if r.get('shown') == 'delivered']
    row = next(r for r in delivered if r.get('memory_id') == mem_ref('0'))
    assert row['ranking_pipeline'] == 'memory_hybrid'
    assert row['rank'] == delivered.index(row) + 1
    assert [r['rank'] for r in delivered] == list(range(1, len(delivered) + 1))


def test_recall_still_degrades_visibly_when_the_store_is_unavailable(
    fused_recall, monkeypatch,
):
    """A broken store is a fact about ONE channel; the corpus survives it."""
    srv, reranker = fused_recall()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(srv, '_get_memory_store', _broken)

    body = srv.recall('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1
    assert 'Returned evidence' in body
    assert 'memory_store_unavailable' in body
    assert 'corpus passage' in body


def test_recall_store_outage_is_not_reported_as_an_absent_projection(
    fused_recall, monkeypatch,
):
    """Ranked memory rows + an unopenable store is a STORE fault.

    Labeling it `no_memory_index_rows` advised a refresh that fixes nothing
    and dressed the outage as the fresh-install lexical fallback. The store
    stage must not even run: a second open attempt can succeed and mint
    exactly that mislabel.
    """
    srv, _reranker = fused_recall()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(srv, '_get_memory_store', _broken)
    composer_calls: list[dict] = []
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **kw: composer_calls.append(kw) or {'items': []},
    )
    logged: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: logged.update(kwargs),
    )

    body = srv.recall('how does the deploy pipeline work?')

    assert logged['channel_status']['memory']['degradation_reason'] == (
        'memory_store_unavailable'
    )
    assert 'no_memory_index_rows' not in body
    assert composer_calls == [], 'the store stage must not run on a store fault'


def test_recall_as_of_resolves_history_over_the_fused_results(
    fused_recall, monkeypatch,
):
    srv, reranker = fused_recall()
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )
    applied = {}

    def _apply_as_of(results, _as_of, _store, **_kwargs):
        applied['corpus_rows'] = len(results)
        return list(results), 1, 0, 0

    monkeypatch.setattr('daecore.memory.as_of.apply_as_of', _apply_as_of)
    monkeypatch.setattr(
        'daecore.memory.as_of.resolve_history',
        lambda *_a, **_kw: ([], 0, 2, 0),
    )

    body = srv.recall(
        'how does the deploy pipeline work?',
        as_of='2020-01-01',
    )

    assert len(reranker.calls) == 1
    assert applied['corpus_rows'] > 0, 'the snapshot must see the fused results'
    assert '_as_of 2020-01-01: substituted 1, dropped 2, expanded 0' in body


def test_recall_reconstituting_corpus_keeps_one_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall(_RECONSTITUTING_TOML)
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )

    srv.recall('how does the deploy pipeline work?')

    assert len(reranker.calls) == 1
