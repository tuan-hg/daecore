"""Recall retrieval: one fused corpus+memory pass over everything.

Collaborators that tests patch through the ``daecore.server.search`` namespace
(``attach_evidence``, ``_resolve_scoping``, ``_workspace_rowids_for``,
``_query_variant_pairs``) are resolved through the package at call time so
those patches keep intercepting.
"""
from __future__ import annotations

from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)
from daecore.server.search.corpus import _memory_hits_from_rows
from daecore.server.search.degradation import optional_observation

_RECALL_CORPUS_PIPELINE = 'hybrid_rerank'


class RecallCorpusResults(list):
    """Corpus hits plus candidate-pool exclusions owned by this retrieval.

    ``expansion_metadata`` is carried from the fused pass, not re-derived: the
    adaptive top-k decision is made in there and the per-trigger kill rules are
    adjudicated against what this call actually did. A wrapper that dropped it
    would make every expansion invisible to the query log while the retrieval
    still paid for it.
    """

    def __init__(
        self,
        rows=(),
        *,
        sealed_excluded_count: int = 0,
        expansion_metadata: dict | None = None,
        dense_degradation=None,
        rerank_degradation=None,
        served_generation: int | None = None,
        served_index_signature: str | None = None,
    ) -> None:
        super().__init__(rows)
        self.sealed_excluded_count = max(0, int(sealed_excluded_count))
        self.expansion_metadata = expansion_metadata
        self.dense_degradation = dense_degradation
        self.rerank_degradation = rerank_degradation
        self.served_generation = served_generation
        self.served_index_signature = served_index_signature


def _search_recall_channels(
    query_text: str,
    query_embedding,
    *,
    budget: int,
    dense_threshold: float,
    include_dormant: bool = True,
    cwd=None,
    workspace_selector=None,
    resolved_scoping=None,
    result_type: str | None = None,
):
    """Rank a composed bundle's corpus and store-memory channels in ONE pass.

    Returns ``(corpus_results, memory_hits, memory_rank_metadata)``.
    ``memory_hits`` is None when the index carries no projected memory rows at
    all — absence of the channel, which the composer answers by falling back
    to the lexical scorer over the store, as distinct from an empty list
    meaning the channel ran and matched nothing.

    ``budget`` is the bundle's single delivered-item budget. Each channel
    over-fetches candidate headroom around it (reconstitution merging,
    live-store lifecycle attrition), but headroom reserves neither reranker
    capacity nor delivered slots: candidate generation forms one combined
    relevance order, the reranker scores at most its first 50 rows total, and
    the Composer cuts the delivered bundle on that shared order.

    Each channel keeps its own structural policy: corpus carries the workspace
    posture; memory threads no workspace priors, so its candidates, scores,
    and order stay workspace-invariant by construction. Store-side lifecycle
    gating stays downstream in `retrieve_memory_context` — only retrieval
    moves here. Reactive recall is lossless across attention states, so
    neither the membership gate here nor the lifecycle gate downstream
    narrows by dormancy.

    Recall is a plain retrieval over everything: one pooled live-corpus channel
    plus the memory channel, no per-source sections or caps.
    """
    import daecore.server as _s
    import daecore.server.search as _pkg
    from daecore.retrieval.channel_fusion import RerankChannel

    config = _s._get_config()
    searcher = _s._get_searcher()
    if result_type not in {None, 'memory', 'corpus'}:
        raise ValueError("result_type must be 'memory', 'corpus', or None")
    if result_type == 'memory':
        workspace_ids = local_workspace_ids = foreign_floor = None
        workspace_rowids = None
    else:
        if resolved_scoping is None:
            resolved_scoping = _pkg._resolve_scoping(
                config, workspace_selector, cwd=cwd,
            )
        workspace_ids, local_workspace_ids, foreign_floor = resolved_scoping
        workspace_rowids = _pkg._workspace_rowids_for(workspace_ids, config)

    def _scoped(rowids: set[int]) -> set[int]:
        return rowids if workspace_rowids is None else rowids & workspace_rowids

    # Sealed source chunks remain historical evidence but are not candidates
    # for current-state retrieval. Count the scoped exclusion so the composed
    # result can disclose what the candidate gate removed.
    sealed_excluded_count = (
        0
        if result_type == 'memory'
        else len(_scoped(
            searcher._rowids_for_facets(None, corpus_state='sealed'),
        ))
    )

    needs_reconstitute = result_type != 'memory' and any(
        entry.source.reconstitute
        for entry in _s._configured_source_entries(
            config, workspace_selection=workspace_ids,
        )
    )
    channels = []
    if result_type != 'memory':
        channels.append(RerankChannel(
            name='corpus',
            # Only LIVE corpus is recallable as current guidance; sealed rows
            # are excluded here just as on the recent-corpus/timeline path.
            rowids=_scoped(
                searcher._rowids_for_facets(None, corpus_state='live'),
            ),
            top_k=(
                max(budget * 3, budget + 10)
                if needs_reconstitute else budget
            ),
            dense_threshold=dense_threshold,
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        ))

    # Reactive membership is lossless across attention states; dormancy never
    # narrows the index prefilter. Any proactive exclusion happens downstream
    # in the store-side lifecycle gate, on the live record.
    memory_rowids = (
        searcher._rowids_for_memory() if result_type != 'corpus' else set()
    )
    # The index row can lag the live store by one outbox hop. Preserve the
    # historical 4x candidate headroom so lifecycle-invalid rows do not occupy
    # the whole memory pool. It does not reserve reranker capacity.
    memory_top_k = max(budget * 4, budget)
    if result_type != 'corpus':
        channels.append(RerankChannel(
            name='memory',
            rowids=memory_rowids,
            top_k=memory_top_k,
            # The memory channel carries pure query relevance and no workspace
            # prior, so its order is workspace-invariant.
            dense_threshold=None,
        ))

    ranked = searcher.fused_channel_search(
        query_text,
        query_embedding,
        channels=channels,
        # Adaptive depth evaluates once over the fused union, against what the
        # bundle actually delivers.
        budget=budget,
        # Candidate admission must be at least as deep as every channel's
        # downstream pool. The public result cap does not cap internal
        # reconstitution/lifecycle headroom.
        top_n=max(budget * 4, 20, *(channel.top_k for channel in channels)),
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
    )

    corpus_results = list(ranked.get('corpus', []))
    if needs_reconstitute:
        corpus_results = _reconstitute_errors_entries(corpus_results)
    # The full channel headroom is handed to the Composer; the single shared
    # budget cut happens there, on the combined relevance order.
    corpus_results = RecallCorpusResults(
        _pkg.attach_evidence(
            corpus_results,
            config,
            pipeline=_RECALL_CORPUS_PIPELINE,
        ),
        sealed_excluded_count=sealed_excluded_count,
        expansion_metadata=getattr(ranked, 'expansion_metadata', None),
        dense_degradation=optional_observation(searcher, 'dense_degradation'),
        rerank_degradation=optional_observation(searcher, 'rerank_degradation'),
        served_generation=optional_observation(searcher, 'generation'),
        served_index_signature=optional_observation(
            searcher,
            'index_config_hash',
        ),
    )

    if not memory_rowids:
        # Nothing was projected for the memory channel to rank, so the fused
        # pass says nothing about it. Reporting `[]` here would claim the
        # channel ran and found nothing relevant, which is what made a fresh
        # or isolated store look healthy while its records stayed invisible.
        return corpus_results, None, {}
    memory_hits, memory_rank_metadata = _memory_hits_from_rows(
        ranked.get('memory', []),
        query=query_text,
        limit=budget,
        include_dormant=include_dormant,
    )
    return corpus_results, memory_hits, memory_rank_metadata
