"""Brief retrieval: one fused corpus+memory pass over everything.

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

_BRIEF_CORPUS_PIPELINE = 'hybrid_rerank'


def _search_brief_channels(
    query_text: str,
    query_embedding,
    *,
    max_corpus: int,
    max_memory: int,
    dense_threshold: float,
    include_dormant: bool = False,
    cwd=None,
):
    """Rank a composed bundle's corpus and store-memory channels in ONE pass.

    Returns ``(corpus_results, memory_hits)``. ``memory_hits`` is None when the
    index carries no projected memory rows at all — absence of the channel,
    which the composer answers by falling back to the lexical scorer over the
    store, as distinct from an empty list meaning the channel ran and matched
    nothing. Replaces the pair of independent `hybrid_search` invocations — the
    corpus entry plus the memory channel's own call inside
    `retrieve_memory_context` — that ran the lexical/dense lanes and the
    cross-encoder once per channel and left the two channels' scores on
    incomparable scales.

    A composed bundle keeps SEPARATE corpus and memory delivery budgets because
    they render as two sections, but those section sizes do not reserve
    cross-encoder capacity. Candidate generation forms one combined relevance
    order and the reranker scores at most its first 50 rows total.

    Each channel keeps its own ranking policy: corpus carries the workspace
    posture; memory ranks on relevance alone (coordinate ranking off, no
    workspace priors), so its candidates, scores, and order stay
    workspace-invariant by construction. Store-side lifecycle gating stays
    downstream in `retrieve_memory_context` — only retrieval moves here. A
    composed bundle exposes no `include_candidates` control, so the membership
    gate here and the lifecycle gate downstream both take the candidate-visible
    default; they must keep answering that question the same way, or candidates
    would be retrieved and then filtered out.

    Brief is a plain retrieval over everything: one pooled live-corpus channel
    plus the memory channel, no per-source sections or caps (retired 2026-07-30
    — per-operation shaping belongs to the future composer, not retrieval).
    """
    import daecore.server as _s
    import daecore.server.search as _pkg
    from daecore.retrieval.channel_fusion import RerankChannel
    from daecore.retrieval.oci_ranker import OciRankConfig

    config = _s._get_config()
    searcher = _s._get_searcher()
    workspace_ids, local_workspace_ids, foreign_floor = _pkg._resolve_scoping(
        config, None, cwd=cwd,
    )
    workspace_rowids = _pkg._workspace_rowids_for(workspace_ids, config)

    def _scoped(rowids: set[int]) -> set[int]:
        return rowids if workspace_rowids is None else rowids & workspace_rowids

    needs_reconstitute = any(
        entry.source.reconstitute
        for entry in _s._configured_source_entries(
            config, workspace_selection=workspace_ids,
        )
    )
    channels = [RerankChannel(
        name='corpus',
        # Only LIVE corpus is recallable as current guidance; sealed rows
        # are excluded here just as on the recent-corpus/timeline path.
        rowids=_scoped(
            searcher._rowids_for_facets(None, corpus_state='live'),
        ),
        top_k=(
            max(max_corpus * 3, max_corpus + 10)
            if needs_reconstitute else max_corpus
        ),
        dense_threshold=dense_threshold,
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )]

    memory_rowids = searcher._rowids_for_memory(
        include_candidates=True,
        include_dormant=include_dormant,
    )
    # The index row can lag the live store by one outbox hop. Preserve the
    # historical 4x candidate headroom so lifecycle-invalid rows do not occupy
    # the whole memory pool. It does not reserve reranker capacity.
    memory_top_k = max(max_memory * 4, max_memory)
    channels.append(RerankChannel(
        name='memory',
        rowids=memory_rowids,
        top_k=memory_top_k,
        # The memory channel carries pure query relevance: no coordinate policy
        # and no workspace prior, so its order is workspace-invariant.
        dense_threshold=None,
        oci_config=OciRankConfig(mode='off'),
    ))

    ranked = searcher.fused_channel_search(
        query_text,
        query_embedding,
        channels=channels,
        # Adaptive depth evaluates once over the fused union, against what the
        # bundle actually delivers across both sections.
        budget=max_corpus + max_memory,
        # Candidate admission must be at least as deep as every channel's
        # downstream pool. The public result cap does not cap internal
        # reconstitution/lifecycle headroom.
        top_n=max(max_corpus * 4, 20, *(channel.top_k for channel in channels)),
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
    )

    corpus_results = list(ranked.get('corpus', []))
    if needs_reconstitute:
        corpus_results = _reconstitute_errors_entries(corpus_results)
    corpus_results = _pkg.attach_evidence(
        corpus_results[:max_corpus],
        config,
        pipeline=_BRIEF_CORPUS_PIPELINE,
    )

    if not memory_rowids:
        # Nothing was projected for the memory channel to rank, so the fused
        # pass says nothing about it. Reporting `[]` here would claim the
        # channel ran and found nothing relevant, which is what made a fresh
        # or isolated store look healthy while its records stayed invisible.
        return corpus_results, None
    memory_hits, _rank_metadata = _memory_hits_from_rows(
        ranked.get('memory', []),
        query=query_text,
        limit=max_memory,
        include_candidates=True,
        include_dormant=include_dormant,
    )
    return corpus_results, memory_hits
