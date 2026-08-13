"""Core corpus recall: single-channel search and the fused corpus+memory pass.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and sibling
singletons via a lazy `daecore.server` import so that test-side assignments
like `server._get_config = lambda: ...` patch the live binding visible to
these helpers at call time. Collaborators that tests patch through the
``daecore.server.search`` namespace (``attach_evidence``, ``_resolve_scoping``,
``_workspace_rowids_for``, ``_query_variant_pairs``) are resolved through the
package at call time for the same reason.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)
from daecore.server.search.clamps import _MCP_MAX_RESULTS


def _query_variant_pairs(query_text: str, query_embedding) -> list[tuple[str, object]] | None:
    """Delegate to query_variant_pairs via the parent module at call time.

    ``None`` embedding means the embedder could not be loaded and retrieval is
    running lexical-only. Decomposition exists to add DENSE reach, and building
    it would re-enter the very model that just failed, so the caller falls back
    to the single-variant path.
    """
    if query_embedding is None:
        return None
    import daecore.server as _s
    from daecore.retrieval import query_variant_pairs
    return query_variant_pairs(_s._get_model(), query_text, query_embedding)


@dataclass(frozen=True)
class _CorpusRecallPolicy:
    """Shared corpus membership and ranking policy for recall operations."""

    rowids: set[int]
    top_k: int
    top_n: int
    oci_context: object
    oci_config: object
    local_workspace_ids: tuple[str, ...] | None
    foreign_floor: float | None


_CORPUS_RECALL_PIPELINE = 'facet_rerank'


def _corpus_recall_policy(
    searcher,
    config,
    *,
    content_types=None,
    profile_facet=None,
    tool_name=None,
    reconstitute: bool,
    top_k: int,
    top_n: int,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
) -> _CorpusRecallPolicy:
    """Resolve the corpus policy shared by single- and fused-channel recall."""
    import daecore.server.search as _pkg
    from daecore.retrieval.oci_ranker import OPERATION_COEFFICIENTS, QueryContext

    rowids = searcher._rowids_for_facets(
        content_types,
        corpus_state='live',
    )
    workspace_rowids = _pkg._workspace_rowids_for(workspace_ids, config)
    if workspace_rowids is not None:
        rowids = rowids & workspace_rowids
    facet = profile_facet or (
        content_types[0]
        if content_types and len(content_types) == 1
        else None
    )
    inner_top_k = max(top_k * 3, top_k + 10) if reconstitute else top_k
    return _CorpusRecallPolicy(
        rowids=rowids,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        oci_context=QueryContext(facet=facet, tool=tool_name),
        oci_config=searcher._oci_rank_config(
            per_tool=OPERATION_COEFFICIENTS,
        ),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )


def _search_corpus_by_facets(
    query_text: str,
    query_embedding,
    *,
    content_types=None,
    profile_facet=None,
    tool_name=None,
    reconstitute=False,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
) -> list[dict]:
    """Rank a corpus-only candidate pool with a facet as a SOFT weight.

    - **Operation default** (`content_types` is None): rank the FULL corpus
      pool — the same live corpus-class membership `_search_corpus` uses —
      with `profile_facet` applied only as a soft OCI re-rank weight. No
      content_types membership gate, so a relevant chunk that is not stamped
      with the facet still surfaces.
    - **Internal diagnostic filter** (`content_types` given): narrows corpus
      membership via set-membership over the stored multi-label column.

    `profile_facet` is the operation's own facet — the soft OCI weight — and
    falls back to a single requested `content_types` for internal callers.

    reconstitute (resolved-error entries): merge a multi-chunk error entry
    back into ONE result — an entry split across chunks otherwise returns as
    competing fragments that eat top_k slots and starve other entries.
    Over-fetch first (merging shrinks the count), then trim.
    """
    import daecore.server as _s
    import daecore.server.search as _pkg

    searcher = _s._get_searcher()
    config = _s._get_config()
    policy = _corpus_recall_policy(
        searcher,
        config,
        content_types=content_types,
        profile_facet=profile_facet,
        tool_name=tool_name,
        reconstitute=reconstitute,
        top_k=top_k,
        top_n=top_n,
        workspace_ids=workspace_ids,
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    if not policy.rowids:
        return []
    raw = searcher.hybrid_search(
        query_text,
        query_embedding,
        top_k=policy.top_k,
        top_n=policy.top_n,
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
        facet_rowids=policy.rowids,
        local_workspace_ids=policy.local_workspace_ids,
        foreign_floor=policy.foreign_floor,
        oci_context=policy.oci_context,
        oci_config=policy.oci_config,
    )
    if reconstitute:
        from daecore.retrieval.reconstitution import reconstitute_errors_entries
        raw = reconstitute_errors_entries(raw)
    return _pkg.attach_evidence(
        list(raw[:top_k]),
        config,
        pipeline=_CORPUS_RECALL_PIPELINE,
    )


def _search_recall_channels(
    query_text: str,
    query_embedding,
    *,
    profile_facet=None,
    tool_name=None,
    reconstitute: bool = False,
    budget: int,
    dense_threshold: float,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
    include_candidates: bool = True,
    include_dormant: bool = False,
):
    """Rank corpus and store memory for one recall through ONE rerank pass.

    Returns ``(corpus_results, memory_hits, memory_rank_metadata)``, where
    ``memory_hits`` is None when the index carries no projected memory rows at
    all — absence of the channel, which the composer answers by falling back to
    the lexical scorer over the store, as distinct from an empty list meaning
    the channel ran and found nothing. Replaces the
    pair of independent `hybrid_search` invocations — `_search_corpus_by_facets`
    plus the memory channel's own call inside `retrieve_memory_context` — that
    ran the lexical/dense lanes and the cross-encoder once per channel and left
    the two channels' scores on incomparable scales.

    Each channel keeps its own ranking policy: corpus carries the operation's
    facet as a soft coordinate weight and the workspace posture; memory ranks on
    relevance alone (coordinate ranking off, no workspace priors), so its
    candidates, scores, and order stay workspace-invariant by construction.
    Store-side lifecycle gating stays downstream in `retrieve_memory_context` —
    only retrieval moves here.
    """
    import daecore.server as _s
    import daecore.server.search as _pkg
    from daecore.retrieval.channel_fusion import RerankChannel

    config = _s._get_config()
    searcher = _s._get_searcher()
    corpus_policy = _corpus_recall_policy(
        searcher,
        config,
        profile_facet=profile_facet,
        tool_name=tool_name,
        reconstitute=reconstitute,
        top_k=budget,
        top_n=min(max(budget * 5, 50), _MCP_MAX_RESULTS),
        workspace_ids=workspace_ids,
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    memory_rowids = searcher._rowids_for_memory(
        include_candidates=include_candidates,
        include_dormant=include_dormant,
    )

    from daecore.retrieval.oci_ranker import OciRankConfig

    # The index row can lag the live store by one outbox hop. Preserve the
    # historical 4x candidate headroom so lifecycle-invalid rows do not occupy
    # the whole memory pool. This is downstream headroom only; it reserves no
    # space in the combined top-50 cross-encoder window.
    memory_top_k = max(budget * 4, budget)
    channels = [
        RerankChannel(
            name='corpus',
            rowids=corpus_policy.rowids,
            top_k=corpus_policy.top_k,
            dense_threshold=dense_threshold,
            oci_context=corpus_policy.oci_context,
            oci_config=corpus_policy.oci_config,
            local_workspace_ids=corpus_policy.local_workspace_ids,
            foreign_floor=corpus_policy.foreign_floor,
        ),
        RerankChannel(
            name='memory',
            rowids=memory_rowids,
            top_k=memory_top_k,
            # The memory channel carries pure query relevance: no coordinate
            # policy and no workspace prior, so its order is workspace-invariant.
            dense_threshold=None,
            oci_config=OciRankConfig(mode='off'),
        ),
    ]
    ranked = searcher.fused_channel_search(
        query_text,
        query_embedding,
        channels=channels,
        budget=budget,
        # Candidate admission must be at least as deep as every channel's
        # downstream pool. The public result cap does not cap internal
        # reconstitution/lifecycle headroom.
        top_n=max(
            corpus_policy.top_n,
            memory_top_k,
        ),
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
    )

    expansion_metadata = getattr(ranked, 'expansion_metadata', None)
    corpus_results = ranked.get('corpus', [])
    if reconstitute:
        from daecore.retrieval.reconstitution import reconstitute_errors_entries
        corpus_results = reconstitute_errors_entries(corpus_results)
    corpus_results = _pkg.attach_evidence(
        list(corpus_results),
        config,
        pipeline=_CORPUS_RECALL_PIPELINE,
    )
    # Match ``hybrid_search``'s list contract while carrying the fused pass's
    # adaptive decision through reconstitution and evidence attachment.
    from daecore.retrieval.searcher import SearchResults
    corpus_results = SearchResults(
        corpus_results,
        expansion_metadata=expansion_metadata,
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
        include_candidates=include_candidates,
        include_dormant=include_dormant,
    )
    return corpus_results, memory_hits, memory_rank_metadata


class _MemoryStoreUnavailable:
    """Sentinel: memory rows were RANKED but the store could not be opened.

    Distinct from ``None`` (nothing projected for the memory channel to rank)
    on purpose: the two used to share ``None``, so a transient store fault was
    reported to the caller as ``no_memory_index_rows`` — an actionable-looking
    "run refresh" claim that was false, rendered under a ``ranking_pipeline``
    of ``memory_lexical_fallback`` as if the fresh-install recovery path had
    legitimately engaged.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — debugging aid only
        return '<MEMORY_STORE_UNAVAILABLE>'


MEMORY_STORE_UNAVAILABLE = _MemoryStoreUnavailable()


def _memory_hits_from_rows(
    rows: list[dict],
    *,
    query: str,
    limit: int,
    include_candidates: bool,
    include_dormant: bool,
):
    """Convert fused memory result rows into store-backed search hits.

    Returns ``(hits, rank_metadata_by_memory_id)``. Governance decisions read the
    STORE copy, never the index row — the projection can lag the record by one
    outbox hop — so each row is hydrated by id. If any projected row cannot be
    hydrated, union the live store's lexical recovery path exactly as the
    pre-fusion ``hybrid_memory_hits`` path did. This recovers records stranded
    off the served generation without running a second index or reranker pass.

    ``hits`` is :data:`MEMORY_STORE_UNAVAILABLE` when the store cannot be
    opened at all. A locked, corrupt, or unprovisioned store is a fact about
    the memory channel and must never take an otherwise healthy corpus recall
    down with it — the corpus results are already computed by the time this
    runs — but it must also never masquerade as an empty projection.
    """
    import daecore.server as _s
    from daecore.memory.search import MemorySearchHit

    # No rows to hydrate needs no store. Opening one anyway made a broken store
    # fail a recall that had nothing to ask of it.
    if not rows:
        return [], {}
    try:
        store = _s._get_memory_store()
    except Exception:  # noqa: BLE001 — corpus recall survives a broken store
        return MEMORY_STORE_UNAVAILABLE, {}
    hits: list[MemorySearchHit] = []
    rank_metadata: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    missed = False
    for row in rows:
        memory_id = row.get('memory_id')
        if not memory_id:
            continue
        try:
            record = store.get(memory_id)
        except Exception:  # noqa: BLE001 — one unreadable record is not an outage
            missed = True
            continue
        if record is None:
            missed = True
            continue
        score = float(row.get('score') or 0.0)
        carried_ranks = {
            key: int(row[key])
            for key in ('fused_rank', 'hybrid_rank')
            if row.get(key) is not None
        }
        if carried_ranks:
            rank_metadata[memory_id] = carried_ranks
        hits.append(MemorySearchHit(
            record=record,
            score=round(score, 6),
            reasons=[
                f'hybrid={score:.4f}',
                f'tier={record.tier.value}',
                (
                    f'facet_confidence={record.facet_confidence:.2f}'
                    if record.facet_confidence is not None
                    else 'facet_confidence=null'
                ),
            ],
        ))
        seen.add(record.id)
    if missed:
        from daecore.memory.search import search_memory

        try:
            recovered = search_memory(
                store,
                query,
                limit=(
                    None
                    if not include_candidates
                    else max(limit * 4, limit)
                ),
                include_dormant=include_dormant,
            )
            for hit in recovered:
                if hit.record.id in seen:
                    continue
                hits.append(hit)
                seen.add(hit.record.id)
        except Exception:
            # A recovery scan is optional degraded coverage. One unreadable
            # record or scan must not take the already-ranked corpus down.
            pass
    return hits, rank_metadata


def _search_corpus(
    query_text: str,
    query_embedding,
    *,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    cwd=None,
):
    """Search the whole configured corpus once for global top-K context.

    Corpus rows only: memory records live in the same index but are a
    separate channel with their own working-set gating —
    letting them surface here would double-count them against the memory
    channel and mislabel them as canonical corpus.

    ``cwd`` (the per-request relay-stamped launch directory) is threaded into
    the active-workspace resolution so the local boost tracks the request's
    workspace; None preserves the persisted-pointer behavior for the ctx-less
    callers (salience inference, timeline merge).
    """
    import daecore.server as _s
    import daecore.server.search as _pkg

    config = _s._get_config()
    workspace_ids, local_workspace_ids, foreign_floor = _pkg._resolve_scoping(
        config, None, cwd=cwd
    )
    needs_reconstitute = any(
        entry.source.reconstitute
        for entry in _s._configured_source_entries(
            config, workspace_selection=workspace_ids,
        )
    )
    inner_top_k = max(top_k * 3, top_k + 10) if needs_reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
        # Only LIVE corpus is recallable as current guidance; sealed rows are
        # excluded here just as on the recent-corpus/timeline path.
        facet_rowids=_s._get_searcher()._rowids_for_facets(
            None, corpus_state='live',
        ),
        workspace_rowids=_pkg._workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    if needs_reconstitute:
        raw = _reconstitute_errors_entries(raw)
    return _pkg.attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')
