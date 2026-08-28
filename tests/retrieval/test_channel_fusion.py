"""Single-pass channel fusion: one candidate union, one rerank pass, one budget.

Covers the invariants that make fusion safe to serve: the cross-encoder runs
exactly ONCE per recall over at most 50 globally ordered candidates, selection
is relevance-first across channels, and channel membership guarantees neither
a model slot nor a delivered result slot.
"""
from __future__ import annotations

import sqlite3

import pytest

from daecore.retrieval.channel_fusion import (
    RerankChannel,
    reserve_pending,
    shared_order,
)
from daecore.retrieval.searcher import SemanticSearcher
from tests._helpers.evidence_ids import mem_ref


class _CountingReranker:
    """Records every rerank invocation and the batch it was handed."""

    def __init__(self, score_fn=None):
        self.calls: list[list[str]] = []
        self._score_fn = score_fn or (lambda _q, passage: float(len(passage)))

    def rerank(self, query, passages, batch_size=16):  # noqa: ARG002
        passages = list(passages)
        self.calls.append(passages)
        for passage in passages:
            yield self._score_fn(query, passage)


def _make_searcher(tmp_path, *, corpus=8, memory=8):
    """Build a searcher over a minimal in-memory index of both row classes."""
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute(
        'CREATE TABLE chunks (id TEXT, content TEXT, memory_id TEXT, '
        'source TEXT, source_path TEXT, title TEXT)'
    )
    for i in range(corpus):
        conn.execute(
            'INSERT INTO chunks (id, content, memory_id, source, source_path, title) '
            'VALUES (?, ?, NULL, ?, ?, ?)',
            (f'c{i}', f'corpus passage {i} ' + 'x' * (40 - i), 'docs', f'docs/{i}.md', f'C{i}'),
        )
    for i in range(memory):
        conn.execute(
            'INSERT INTO chunks (id, content, memory_id, source, source_path, title) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (f'm{i}', f'memory note {i} ' + 'y' * (30 - i), mem_ref(str(i)), 'memory',
             f'memory://mem_{i}', None),
        )
    conn.commit()

    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher.conn = conn
    searcher._facet_rowids_cache = {}
    searcher._reranker = None
    searcher._reranker_init_attempted = True
    rows = conn.execute('SELECT rowid, memory_id FROM chunks').fetchall()
    corpus_ids = {int(r['rowid']) for r in rows if r['memory_id'] is None}
    memory_ids = {int(r['rowid']) for r in rows if r['memory_id'] is not None}
    return searcher, corpus_ids, memory_ids


def _channels(corpus_ids, memory_ids, *, top_k=20):
    return [
        RerankChannel(name='corpus', rowids=corpus_ids, top_k=top_k),
        RerankChannel(name='memory', rowids=memory_ids, top_k=top_k),
    ]


def _stub_candidates(searcher, order):
    """Deterministic candidate generation with one shared lane order.

    Membership filtering retains each channel's eligible rows before the
    resulting candidate lists are reunited in that shared order.
    """

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        return rankings, [list(order)], {rid: 0.9 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]


def test_cross_encoder_runs_exactly_once_across_both_channels(tmp_path):
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert len(reranker.calls) == 1, 'the cross-encoder must run once per recall'
    scored = reranker.calls[0]
    # The single batch carries BOTH channels' candidates.
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)
    assert out['corpus'] and out['memory']


def test_keyword_shape_caps_the_combined_candidate_order(tmp_path, monkeypatch):
    """The keyword cap is one global head, not one allowance per channel."""
    # Pin the keyword gate explicitly: the ambient environment may carry the
    # documented escape hatches (a different cap, or mode=skip), and this
    # test's counts are about the cap being GLOBAL, not about its default.
    monkeypatch.setenv('DAECORE_RERANK_KEYWORD_MODE', 'cap')
    monkeypatch.setenv('DAECORE_RERANK_KEYWORD_CAP', '10')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    # No '?', no leading question stem, few function words -> keyword shape.
    out = searcher.fused_channel_search(
        'stale index deployment rollback', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert len(scored) == 10
    assert sum(p.startswith('corpus passage') for p in scored) == 8
    assert sum(p.startswith('memory note') for p in scored) == 2
    assert out['memory'], 'scored memory should compete normally after the keyword cap'


def test_channel_membership_filter_keeps_eligible_rows_in_the_union(
    tmp_path, monkeypatch,
):
    """Filtering one membership set must not delete the other set's rows.

    The pool deliberately exceeds the 50-row admission floor so both oracles
    have teeth: candidate admission must stay per-channel (a union-wide cut
    at the floored ``top_n`` would evict every memory candidate before the
    window is composed), and the admission floor must guarantee a full
    top-50 window even when the caller's ``top_n`` is smaller.
    """
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path, corpus=60, memory=6)
    # Every corpus row outranks every memory row in the shared lane order.
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids, top_k=5),
        budget=5,
        # Smaller than either the floor or the corpus channel alone: a
        # union-wide cut here would leave the memory channel with nothing.
        top_n=10,
    )

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert len(scored) == 50, (
        'the admission floor must fill the full top-50 window even when the '
        'caller passes a smaller top_n'
    )
    assert all(p.startswith('corpus passage') for p in scored), (
        'relevance-first: no channel is owed a model slot'
    )
    assert out['memory'], (
        'membership filtering is per channel — memory rows survive to the '
        'unscored tail and still deliver'
    )


def test_disabled_reranker_still_returns_both_channels(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_DISABLE_RERANKER', '1')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    searcher._reranker = _CountingReranker()

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert out['corpus'] and out['memory']


def test_empty_membership_returns_empty_channels(tmp_path):
    searcher, corpus_ids, _memory_ids = _make_searcher(tmp_path)
    out = searcher.fused_channel_search(
        'anything?', [0.1],
        channels=[
            RerankChannel(name='corpus', rowids=set(), top_k=5),
            RerankChannel(name='memory', rowids=set(), top_k=5),
        ],
        budget=5,
    )
    assert out == {'corpus': [], 'memory': []}


# --------------------------------------------------------------------------
# Shared order and the pending reservation
#
# `shared_order` decides WHICH rows outrank which; `reserve_pending` decides
# how many acknowledged-but-unindexed writes are held inside a returned-result
# window. The Composer is the only production caller of both, and it applies
# them exactly once — these tests own the policies, not a second copy of them.
# --------------------------------------------------------------------------

def _item(channel, rank):
    return {'chunk_id': f'{channel}-{rank}', 'fused_rank': rank}


def _cut(results_by_channel, *, budget):
    """The shared order truncated to ``budget`` — one relevance-first cut."""
    return shared_order(results_by_channel)[:max(0, budget)]


def _ranks(rows, channel):
    return [
        row['fused_rank'] for row in rows
        if str(row.get('chunk_id', '')).startswith(f'{channel}-')
    ]


def test_budget_is_one_shared_cut_not_a_quota_each():
    kept = _cut(
        {
            'corpus': [_item('c', r) for r in (0, 1, 2, 3, 6)],
            'memory': [_item('m', r) for r in (4, 5, 7, 8)],
        },
        budget=6,
    )
    assert len(kept) == 6
    # Relevance-first: the six best fused ranks win, regardless of channel.
    assert _ranks(kept, 'c') == [0, 1, 2, 3]
    assert _ranks(kept, 'm') == [4, 5]


def test_no_channel_is_owed_a_slot_it_did_not_earn():
    """The conditional per-channel floor was retired 2026-07-27.

    It guaranteed presence in the RESULT LIST, contradicting relevance-first
    selection, and nothing bounded the rank gap it would bridge. The volume
    asymmetry it reached for cannot be solved by another quota upstream:
    retrieval and scoring both remain relevance-ordered, and memory can lose
    every slot on the merits.
    """
    kept = _cut(
        {
            'corpus': [_item('c', r) for r in range(0, 10)],
            'memory': [_item('m', r) for r in (50, 51, 52)],
        },
        budget=6,
    )
    assert _ranks(kept, 'c') == [0, 1, 2, 3, 4, 5]
    assert _ranks(kept, 'm') == []


def test_memory_wins_slots_on_relevance_alone():
    kept = _cut(
        {
            'corpus': [_item('c', r) for r in (0, 4, 5)],
            'memory': [_item('m', r) for r in (1, 2, 3)],
        },
        budget=4,
    )
    assert _ranks(kept, 'c') == [0]
    assert _ranks(kept, 'm') == [1, 2, 3]


def test_shared_cut_preserves_each_channels_policy_order():
    """Upstream channel policy may choose which row occupies a channel's slots.

    The corpus channel below has already promoted raw rank 9 ahead of ranks 2
    and 5. The shared cut may interleave that channel with memory, but sorting
    the rows themselves back on ``fused_rank`` erases the policy that
    ``_build_results`` deliberately applied.
    """
    promoted = [
        {'chunk_id': 'c-promoted', 'fused_rank': 9},
        {'chunk_id': 'c-raw-best', 'fused_rank': 2},
        {'chunk_id': 'c-raw-next', 'fused_rank': 5},
    ]
    kept = _cut(
        {
            'corpus': promoted,
            'memory': [_item('m', r) for r in (3, 4)],
        },
        budget=3,
    )

    corpus_kept = [
        row['chunk_id'] for row in kept
        if str(row['chunk_id']).startswith('c-')
    ]
    assert corpus_kept == ['c-promoted']
    assert _ranks(kept, 'm') == [3, 4]


def _only_channel(kept, channel):
    return [
        row for row in kept
        if str(row.get('chunk_id', '')).startswith(f'{channel}-')
        or row.get('chunk_id') == channel
    ]


def test_unscored_rows_order_by_the_shared_dense_score():
    """With no cross-encoder score, the global dense lane is the shared order.

    Ranking unscored rows equal let a stable sort hand the whole budget to
    whichever channel the caller listed first — corpus, always, by dict order
    rather than by relevance.
    """
    kept = _cut(
        {
            'corpus': [{'chunk_id': 'c-low', 'score': 0.41}],
            'memory': [{'chunk_id': 'm-high', 'score': 0.88}],
        },
        budget=1,
    )
    assert [row['chunk_id'] for row in kept] == ['m-high']


def test_scored_rows_still_outrank_every_unscored_row():
    kept = _cut(
        {
            'corpus': [{'chunk_id': 'c-dense', 'score': 0.99}],
            'memory': [_item('m', 3)],
        },
        budget=1,
    )
    assert [row['chunk_id'] for row in kept] == ['m-3']


def test_incomparable_lexical_scores_never_rank_against_a_cosine():
    """A lexical-fallback memory row shares no scale with a dense cosine."""
    kept = _cut(
        {
            'corpus': [{'chunk_id': 'c', 'score': 0.31}],
            'memory': [{'chunk_id': 'm', 'score': 9.4, 'score_kind': 'lexical_overlap'}],
        },
        budget=1,
    )
    assert [row['chunk_id'] for row in kept] == ['c']


def test_shared_hybrid_rank_keeps_a_bm25_only_hit_competitive():
    """The global lexical+dense fusion is comparable even when cosine is not.

    A BM25-only corpus row legitimately carries ``score=None``.  Falling
    straight back to the dense-score tier demotes it below every dense row and
    throws away the hybrid order on the keyword-shaped queries where BM25 is
    most useful.
    """
    kept = _cut(
        {
            'corpus': [
                {'chunk_id': 'c-keyword', 'score': None, 'hybrid_rank': 0},
            ],
            'memory': [
                {'chunk_id': 'm-dense', 'score': 0.99, 'hybrid_rank': 1},
            ],
        },
        budget=1,
    )

    assert [row['chunk_id'] for row in kept] == ['c-keyword']


def test_pending_rows_are_excluded_from_the_shared_order():
    """A pending row carries no comparable signal, so it earns no rank.

    It must not be scored against indexed evidence on some substitute scale —
    that would be ranking by availability. It leaves the order entirely and is
    reinstated only by the bounded reservation below.
    """
    order = shared_order({
        'corpus': [_item('c', 0)],
        'memory': [
            _item('m', 1),
            {'memory_id': 'm-new', 'pending_projection': True},
        ],
    })

    assert [row['chunk_id'] for row in order] == ['c-0', 'm-1']


def test_acknowledged_writes_survive_the_shared_cut():
    """Read-your-write: a just-written memory is not in the index yet.

    Pending rows carry no shared rank by construction, so a relevance-first cut
    drops them every time — a caller that just wrote a memory would not see it
    in the very next recall.
    """
    reserved, overflow = reserve_pending(
        [{'memory_id': 'm-new', 'pending_projection': True}],
        budget=5,
        ranked_available=True,
    )
    assert [row['memory_id'] for row in reserved] == ['m-new']
    assert overflow == []


def test_pending_backlog_keeps_the_newest_write_and_one_ranked_result():
    reserved, overflow = reserve_pending(
        [{'memory_id': f'm{i}', 'pending_projection': True} for i in range(4)],
        budget=2,
        ranked_available=True,
    )
    # A backlog may use the availability exception, but not consume every slot
    # while comparable indexed evidence exists. Outbox order is oldest-first,
    # so the newest acknowledged write wins the reserved pending slot.
    assert [row['memory_id'] for row in reserved] == ['m3']
    # The rest is RETURNED, not discarded: the caller has to account for it.
    assert [row['memory_id'] for row in overflow] == ['m0', 'm1', 'm2']


def test_pending_only_window_keeps_the_newest_acknowledged_writes():
    reserved, overflow = reserve_pending(
        [{'memory_id': f'm{i}', 'pending_projection': True} for i in range(4)],
        budget=2,
        ranked_available=False,
    )

    assert [row['memory_id'] for row in reserved] == ['m2', 'm3']
    assert [row['memory_id'] for row in overflow] == ['m0', 'm1']


@pytest.mark.parametrize('budget', [0, -1])
def test_non_positive_budget_reserves_nothing(budget):
    pending = [{'memory_id': 'm-new', 'pending_projection': True}]
    reserved, overflow = reserve_pending(
        pending, budget=budget, ranked_available=True,
    )
    assert reserved == []
    assert overflow == pending


def test_reconstituted_entries_keep_their_place_in_the_shared_order():
    """A merged entry must carry the best rank of the chunks it stands for.

    Reconstitution rebuilds sibling chunks into one result. Losing `fused_rank`
    in that rebuild made every merged group sort as unscored — behind every
    scored row of the other channel — so the strongest corpus evidence was
    demoted for no reason but having been merged.
    """
    from daecore.retrieval.reconstitution import reconstitute_errors_entries

    corpus_rows = [
        {
            'text': f'bullet {rank}',
            'source': 'errors',
            'source_path': 'docs/logs/errors.md',
            'section_path': f'Incident {rank // 2} :: {"Cause" if rank % 2 else "Fix"}',
            'chunk_id': f'c{rank}',
            'score': 1.0 - rank / 10,
            'fused_rank': rank,
        }
        for rank in range(6)
    ]
    merged = reconstitute_errors_entries(corpus_rows)
    assert len(merged) == 3, 'three incidents, two sibling bullets each'

    kept = _cut(
        {'corpus': merged, 'memory': [_item('m', r) for r in (10, 11, 12)]},
        budget=3,
    )
    # Corpus holds ranks 0/2/4 against memory's 10/11/12, so relevance-first
    # selection keeps corpus outright. Without the carry the merged entries
    # would fall to the unscored tier and memory would take every slot.
    assert [row['fused_rank'] for row in kept] == [0, 2, 4]
    assert _ranks(kept, 'm') == []


def test_rerank_mode_off_disables_the_fused_pass_too(tmp_path, monkeypatch):
    """`DAECORE_RERANK_MODE=off` must mean the same thing on both paths.

    The single-channel path returns the fused order untouched when the mode is
    not `replace`. The fused path consulted only `DAECORE_DISABLE_RERANKER`, so
    the documented disable switch silently stopped working the moment a recall
    federated memory — the operator's latency escape hatch was live for a
    corpus-only recall and dead for a federated one.
    """
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert reranker.calls == [], 'rerank must be off on both search paths'
    assert out['corpus'] and out['memory'], 'both channels still return candidates'


def test_weak_dense_affinity_skips_the_cross_encoder(tmp_path, monkeypatch):
    """The dense early-exit applies to the fused pass as well.

    When no candidate has reasonable dense affinity the cross-encoder cannot
    manufacture a good answer, and it is the dominant per-query cost. The
    single-channel path short-circuits; the fused path paid it anyway.
    """
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'off')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    order = sorted(corpus_ids) + sorted(memory_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        # Every candidate sits below the embedder-calibrated dense floor.
        return rankings, [list(order)], {rid: 0.01 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert reranker.calls == [], 'a hopeless query must not pay the cross-encoder'
    assert out['corpus'] and out['memory'], 'candidates are kept in fused order'


def test_mixed_dense_affinity_uses_one_query_wide_early_exit(
    tmp_path, monkeypatch,
):
    """One strong population activates the pass over the combined head.

    Early exit decides whether the query pays for the model. It does not issue
    separate channel decisions or scoring reservations.
    """
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'off')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    order = sorted(corpus_ids) + sorted(memory_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        dense = {
            rid: (0.01 if rid in corpus_ids else 0.90)
            for rid in order
        }
        return rankings, [list(order)], dense, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)


def test_keyword_skip_mode_scores_nothing_at_all(tmp_path, monkeypatch):
    """`skip` must leave the fused order untouched, not score the whole channel.

    `_rerank_cap` returns `skip=True` to mean "do not cross-encode this query".
    Treating that the same as "everything fits inside the cap" put the entire
    channel into the scored window — the exact inverse of the gate's intent,
    and the most expensive possible reading of it.
    """
    monkeypatch.setenv('DAECORE_RERANK_KEYWORD_MODE', 'skip')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    _stub_candidates(searcher, sorted(corpus_ids) + sorted(memory_ids))
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'stale index deployment rollback', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert reranker.calls == [], 'a skipped query must not reach the cross-encoder'
    assert out['corpus'] and out['memory'], 'both channels still return candidates'
    # Nothing was scored, so nothing carries a position in a shared order.
    assert all(
        'fused_rank' not in result
        for results in out.values() for result in results
    )


def test_keyword_skip_carries_the_global_hybrid_order_across_channels(
    tmp_path, monkeypatch,
):
    """BM25-only rows must retain their place when reranking is skipped."""
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'off')
    searcher, corpus_ids, memory_ids = _make_searcher(
        tmp_path, corpus=1, memory=1,
    )
    corpus_rowid = next(iter(corpus_ids))
    memory_rowid = next(iter(memory_ids))
    searcher._query_definitely_misses = lambda _query: False  # type: ignore[method-assign]
    searcher._dense_retrieve = (  # type: ignore[method-assign]
        lambda _embedding, *, top_n: [(memory_rowid, 0.99)]
    )
    searcher._bm25_retrieve_scored = (  # type: ignore[method-assign]
        lambda _query, *, top_n: [(corpus_rowid, -20.0)]
    )

    ranked = searcher.fused_channel_search(
        'deployment rollback identifier', [0.1],
        channels=_channels(corpus_ids, memory_ids, top_k=1),
        budget=1,
        top_n=2,
    )
    kept = _cut(ranked, budget=1)

    assert ranked['corpus'][0]['score'] is None
    assert ranked['corpus'][0]['hybrid_rank'] == 0
    assert ranked['memory'][0]['hybrid_rank'] == 1
    assert [row['chunk_id'] for row in kept] == [
        ranked['corpus'][0]['chunk_id'],
    ]


def test_paraphrase_route_fires_on_the_fused_path_too(tmp_path, monkeypatch):
    """The router decision belongs to the query, not to a channel.

    `_generate_candidates` captures the primary lane pairs over the whole index
    before any channel admission, and the single-channel path returns the dense
    order when they show the paraphrase regime. The fused path discarded those
    pairs, so a federated recall silently lost the routing — and the registered
    split-versus-fused replay would have been comparing two ranking changes.
    """
    monkeypatch.setenv('DAECORE_PARAPHRASE_ROUTE', '1')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    order = sorted(corpus_ids) + sorted(memory_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        dense_pairs = [(rid, 0.9 - i * 0.01) for i, rid in enumerate(order)]
        # BM25 top-1 weaker than the calibrated threshold, dense strong: the
        # paraphrase regime exactly.
        bm25_pairs = [(order[0], -1.0)]
        return rankings, [list(order)], dict(dense_pairs), dense_pairs, bm25_pairs

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'what happens when the index goes stale?', [0.1],
        channels=_channels(corpus_ids, memory_ids), budget=5,
    )

    assert reranker.calls == [], 'the route returns before the cross-encoder'
    assert out['corpus'] and out['memory'], 'every channel takes the dense order'
    assert all(
        'fused_rank' not in result
        for results in out.values() for result in results
    ), 'nothing was scored, so nothing carries a shared cross-encoder rank'


def test_paraphrase_route_still_applies_adaptive_expansion(tmp_path, monkeypatch):
    """Routing changes the ranking lane, not the adaptive-depth contract."""
    monkeypatch.setenv('DAECORE_PARAPHRASE_ROUTE', '1')
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'on')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    order = sorted(corpus_ids) + sorted(memory_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        dense_pairs = [(rid, 0.40 - i * 0.001) for i, rid in enumerate(order)]
        return (
            rankings,
            [list(order)],
            dict(dense_pairs),
            dense_pairs,
            [(order[0], -1.0)],
        )

    searcher._generate_candidates = _generate  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'what happens when the index goes stale?', [0.1],
        channels=_channels(corpus_ids, memory_ids, top_k=5), budget=5,
        top_n=20,
    )

    assert len(out['corpus']) == 8
    assert len(out['memory']) == 8


def test_empty_fused_candidate_set_still_applies_adaptive_expansion(
    tmp_path, monkeypatch,
):
    """Empty results are an explicit adaptive trigger, not a terminal exit."""
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'on')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    searcher, corpus_ids, memory_ids = _make_searcher(tmp_path)
    order = sorted(corpus_ids) + sorted(memory_ids)
    calls = 0

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ({name: [] for name in channel_rowids}, [], {}, [], [])
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        return rankings, [list(order)], {rid: 0.80 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=_channels(corpus_ids, memory_ids, top_k=5),
        budget=5,
        top_n=20,
    )

    assert out['corpus']
    assert out['memory']


def test_adaptive_expansion_never_shrinks_an_overfetching_channel(
    tmp_path, monkeypatch,
):
    """An expansion must not replace a 3x pool with the next return rung."""
    searcher, corpus_ids, _memory_ids = _make_searcher(
        tmp_path, corpus=20, memory=0,
    )
    order = sorted(corpus_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        return rankings, [list(order)], {rid: 0.40 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]
    channel = RerankChannel(name='corpus', rowids=corpus_ids, top_k=15)

    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'off')
    baseline = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=[channel], budget=5, top_n=20,
    )
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'on')
    expanded = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=[channel], budget=5, top_n=20,
    )

    assert len(baseline['corpus']) == 15
    assert len(expanded['corpus']) >= len(baseline['corpus'])


def test_adaptive_expansion_keeps_trigger_metadata(tmp_path, monkeypatch):
    """The fused path must expose the same expansion telemetry as hybrid_search."""
    monkeypatch.setenv('DAECORE_ADAPTIVE_TOPK', 'on')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    searcher, corpus_ids, _memory_ids = _make_searcher(
        tmp_path, corpus=12, memory=0,
    )
    order = sorted(corpus_ids)

    def _generate(_query_text, _query_embedding, *, channel_rowids, top_n, **_kw):
        rankings = {}
        for name, allowed in channel_rowids.items():
            seq = [r for r in order if allowed is None or r in allowed][:top_n]
            rankings[name] = [seq] if seq else []
        return rankings, [list(order)], {rid: 0.40 for rid in order}, [], []

    searcher._generate_candidates = _generate  # type: ignore[method-assign]
    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=[
            RerankChannel(name='corpus', rowids=corpus_ids, top_k=5),
        ],
        budget=5,
        top_n=12,
    )

    assert out.expansion_metadata is not None
    assert out.expansion_metadata['triggers'] == ['low_confidence']
    assert out.expansion_metadata['original_max_results'] == 5
    assert out.expansion_metadata['expanded_max_results'] == 8


def test_combined_candidate_pool_caps_cross_encoder_at_fifty_total(
    tmp_path, monkeypatch,
):
    """Channel headroom must not become one rerank allowance per channel.

    The shared hybrid order below puts every corpus candidate ahead of every
    generated-memory candidate. A combined top-50 window therefore contains
    exactly 50 corpus rows. Concatenating per-channel windows would score 100
    rows and would make channel identity, rather than relevance, decide who
    reaches the cross-encoder.
    """
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    searcher, corpus_ids, memory_ids = _make_searcher(
        tmp_path, corpus=80, memory=80,
    )
    order = sorted(corpus_ids) + sorted(memory_ids)
    _stub_candidates(searcher, order)
    reranker = _CountingReranker()
    searcher._reranker = reranker
    searcher._init_reranker = lambda: None  # type: ignore[method-assign]

    out = searcher.fused_channel_search(
        'how does this work?', [0.1],
        channels=[
            RerankChannel(
                name='corpus', rowids=corpus_ids, top_k=60,
            ),
            RerankChannel(
                name='memory', rowids=memory_ids, top_k=80,
            ),
        ],
        budget=20,
        top_n=80,
    )

    assert len(reranker.calls) == 1
    assert len(reranker.calls[0]) == 50
    assert all(
        passage.startswith('corpus passage')
        for passage in reranker.calls[0]
    ), 'the rerank window must be the top 50 of the combined candidate order'
    assert len(out['corpus']) == 60
    assert len(out['memory']) == 80


def test_reranker_hard_ceiling_is_fifty_even_for_larger_overrides(
    monkeypatch,
):
    """No recall mode or escape-hatch setting may widen production past 50."""

    monkeypatch.setenv('DAECORE_RERANK_CAP', '200')
    searcher = SemanticSearcher.__new__(SemanticSearcher)

    cap, skip = searcher._rerank_cap(
        'What evidence explains the deployment failure?',
        top_k=100,
    )

    assert skip is False
    assert cap == 50
