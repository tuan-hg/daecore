"""Search helpers and MCP input validators for the Daecore server.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and
sibling singletons via a lazy `daecore.server` import so that test-side
assignments like `server._get_config = lambda: ...` patch the live binding
visible to these helpers at call time.

Constant sentinels (_MCP_MAX_RESULTS, _MCP_MAX_QUERY_CHARS,
_MCP_DEFAULT_THRESHOLD, _PREPARE_AGENT_SOURCE_PROFILES) are defined here
and re-exported from daecore.server.__init__ for test access.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC

from daecore.agentic import attach_evidence
from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)
from daecore.server.attribution import (
    _PROCESS_SESSION_ID,  # noqa: F401 — re-exported via daecore.server
    _UNKNOWN_RUNTIME,  # noqa: F401 — re-exported via daecore.server
)
from daecore.server.attribution import (
    extract_agent_attribution as _shared_extract_agent_attribution,
)
from daecore.server.scoping import (
    CorpusWorkspaceSelection,
    _resolve_scoping,
    _resolve_workspace_ids,  # noqa: F401 — re-exported via daecore.server
    _workspace_rowids_for,
)

# ---------------------------------------------------------------------------
# MCP input clamps
# ---------------------------------------------------------------------------

_MCP_MAX_RESULTS = 100
_MCP_MAX_QUERY_CHARS = 4000
_MCP_DEFAULT_THRESHOLD = 0.20


def _clamp_query(query) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if not query.strip():
        raise ValueError("query must be non-empty")
    return query[:_MCP_MAX_QUERY_CHARS]


def _clamp_threshold(threshold, default: float = _MCP_DEFAULT_THRESHOLD) -> float:
    try:
        t = float(threshold)
    except (TypeError, ValueError):
        return default
    # Reject NaN / Inf (truthy comparisons let them through silently).
    if t != t or t == float('inf') or t == float('-inf'):
        return default
    return max(0.0, min(1.0, t))


def _clamp_max_results(max_results, default: int = 20) -> int:
    try:
        n = int(max_results)
    except (TypeError, ValueError):
        return default
    return max(1, min(_MCP_MAX_RESULTS, n))


# ---------------------------------------------------------------------------
# Agent attribution
# ---------------------------------------------------------------------------

def _extract_agent_attribution(ctx) -> tuple[str, str]:
    """Return (agent_runtime, agent_session) from an MCP Context.

    Delegates to ``daecore.server.attribution`` — the single owner of the
    identity precedence (relay episode -> legacy connection scratch ->
    ``unattributed_session`` -> process id). The runtime name is the
    normalised ``client_info.name`` from the handshake or per-request client
    identity.
    """
    return _shared_extract_agent_attribution(ctx)


def _extract_request_cwd(ctx) -> str | None:
    """Return the per-request launch cwd the relay stamped, or None.

    The native-free relay (``scripts/mcp_relay``) stamps its launch directory —
    the workspace the MCP host spawned it in — onto every forwarded request as
    ``params._meta.cwd`` (a transport-only, model-invisible field). The MCP
    lowlevel server surfaces ``params._meta`` as ``ctx.request_context.meta``
    (``RequestParams.Meta`` allows extra keys), readable here from the tool
    worker thread because MCPServer's ``request_context`` is a plain instance
    attribute, not a contextvar.

    Returns None on every absent/degraded path so the resolver falls back to the
    persisted active-workspace pointer (cold CLI, an old relay that does not
    stamp, a direct call, or a test ctx with ``request_context=None``).
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
    except (AttributeError, ValueError):
        # MCPServer raises ValueError("Context is not available outside of a
        # request"); a stub ctx may expose request_context=None.
        return None
    meta = getattr(request_context, 'meta', None) if request_context is not None else None
    if meta is None:
        return None
    # `meta` is a RequestParams.Meta (extra='allow') for a real request; the
    # stamped cwd lands in model_extra. Tolerate a plain dict / object too.
    cwd = None
    extra = getattr(meta, 'model_extra', None)
    if isinstance(extra, dict):
        cwd = extra.get('cwd')
    if cwd is None:
        cwd = getattr(meta, 'cwd', None)
    if cwd is None and isinstance(meta, dict):
        cwd = meta.get('cwd')
    return cwd if isinstance(cwd, str) and cwd.strip() else None


# ---------------------------------------------------------------------------
# Per-source retrieval profile caps (used by brief)
# ---------------------------------------------------------------------------

_PREPARE_AGENT_SOURCE_PROFILES: dict[str, dict[str, int]] = {
    # Reflex prompts fire automatically, so prefer durable traps / resolved
    # failures and generated memory. Handoffs are intentionally absent: they
    # are useful for resume intent, but noisy for tool-result boundaries.
    'reflex_actionable': {
        'lessons': 4,
        'errors': 3,
        'lessons_archive': 1,
        'errors_archive': 1,
    },
    # Planning prompts need rationale and active invariants first, with only a
    # small trap budget so an old operational handoff cannot dominate.
    'reflex_planning': {
        'decisions': 3,
        'rules': 2,
        'docs_general': 2,
        'implementations': 1,
        'research': 1,
        'lessons': 1,
        'errors': 1,
    },
}


# ---------------------------------------------------------------------------
# Core search helpers
# ---------------------------------------------------------------------------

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


def _search_source(
    query_text: str,
    query_embedding,
    *,
    source_filter: str,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    reconstitute: bool,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
):
    import daecore.server as _s
    from daecore.retrieval.oci_ranker import QueryContext

    config = _s._get_config()
    inner_top_k = max(top_k * 3, top_k + 10) if reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        source_filter=source_filter,
        top_k=inner_top_k,
        top_n=top_n,
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_query_variant_pairs(query_text, query_embedding),
        workspace_rowids=_workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
        oci_context=QueryContext(tool=f'recall_{source_filter}'),
    )
    if reconstitute:
        raw = _reconstitute_errors_entries(raw)
    # Per-source recalls query specific corpora; generated memory is composed
    # through its own canonical-store channel and must not appear under another
    # source's authority.
    return attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')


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
    from daecore.retrieval.oci_ranker import OPERATION_COEFFICIENTS, QueryContext

    rowids = searcher._rowids_for_facets(
        content_types,
        corpus_state='live',
    )
    workspace_rowids = _workspace_rowids_for(workspace_ids, config)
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
        query_variants=_query_variant_pairs(query_text, query_embedding),
        facet_rowids=policy.rowids,
        local_workspace_ids=policy.local_workspace_ids,
        foreign_floor=policy.foreign_floor,
        oci_context=policy.oci_context,
        oci_config=policy.oci_config,
    )
    if reconstitute:
        from daecore.retrieval.reconstitution import reconstitute_errors_entries
        raw = reconstitute_errors_entries(raw)
    return attach_evidence(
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
    # the whole memory pool, while `rerank_top_k=budget` keeps that padding
    # from recreating the retired 160-pair cross-encoder pass.
    memory_top_k = max(budget * 4, budget)
    channels = [
        RerankChannel(
            name='corpus',
            rowids=corpus_policy.rowids,
            top_k=corpus_policy.top_k,
            rerank_top_k=budget,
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
            rerank_top_k=budget,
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
        query_variants=_query_variant_pairs(query_text, query_embedding),
    )

    expansion_metadata = getattr(ranked, 'expansion_metadata', None)
    corpus_results = ranked.get('corpus', [])
    if reconstitute:
        from daecore.retrieval.reconstitution import reconstitute_errors_entries
        corpus_results = reconstitute_errors_entries(corpus_results)
    corpus_results = attach_evidence(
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


def _order_timeline_hits(
    results: list[dict],
    *,
    since: str | None,
    until: str | None,
    order: str,
    max_results: int,
) -> list[dict]:
    """Keep dated hits, window by [since, until] inclusive, sort, cap.

    Pure post-processing over corpus results: a hit with no resolved
    `corpus_date` cannot be placed on a timeline and is dropped (until the
    v10 refresh stamps dates, this legitimately empties against a live index).
    `since`/`until` are ISO date strings compared lexically — valid because
    YYYY-MM-DD sorts chronologically. `order='asc'` is oldest-first; anything
    else (default `'desc'`) is newest-first.
    """
    dated = [r for r in results if r.get('corpus_date')]
    if since is not None:
        dated = [r for r in dated if r['corpus_date'] >= since]
    if until is not None:
        dated = [r for r in dated if r['corpus_date'] <= until]
    dated.sort(key=lambda r: r['corpus_date'], reverse=(order != 'asc'))
    return dated[:max_results]


def _search_corpus_timeline(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
    cwd: str | None = None,
) -> list[dict]:
    """Corpus hits for `query_text`, ordered by per-document `corpus_date`.

    Runs the standard corpus search, then keeps only date-bearing hits,
    windows by `since`/`until` (inclusive ISO dates), and sorts by
    `corpus_date` (`order`). Over-fetches the inner search (date filtering
    discards hits, so a tight top_k would starve the window) then caps to
    `max_results`. Corpus-side only: memory records' bi-temporal chain is a
    separate follow-up and is not merged here.
    """
    # Over-fetch so post-filtering by date still has enough candidates to fill
    # max_results; the inner cap is bounded by the MCP max-results clamp.
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    results = _search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
        cwd=cwd,
    )
    return _order_timeline_hits(
        results,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )


def _memory_timeline_date(record) -> str | None:
    """Resolve a record's timeline date as a `YYYY-MM-DD` string, or None.

    The bi-temporal axis is `valid_at` (when the fact became true), falling
    back to `observed_at` then `created_at`. Returned as a date string — not a
    datetime — because `_order_timeline_hits` compares it lexically against the
    corpus `corpus_date` strings, and a datetime there would raise on compare.
    `created_at` is always set, so a well-formed record is essentially always
    dated.
    """
    dt = record.valid_at or record.observed_at or record.created_at
    if dt is None:
        return None
    return dt.date().isoformat()


def _memory_timeline_items(
    query_text: str,
    *,
    since: str | None,
    until: str | None,
    max_results: int,
    include_candidates: bool = True,
    include_dormant: bool = False,
    request_cwd: str | None = None,
) -> list[dict]:
    """Memory records matching `query_text`, shaped as timeline hits.

    Reads all retained revisions directly from the store because normal recall
    excludes closed revisions. A light token-overlap filter (the same `_tokens` recall_memory
    scores on) keeps "matches topic" consistent across the two tools without
    re-running lifecycle scoring.

    Store-owned memory is installation-global. Workspace attribution remains
    provenance and does not change timeline membership.

    Each item is stamped with a `corpus_date` string so the one shared
    `_order_timeline_hits` windows and sorts corpus and memory items together,
    and carries a `generated_memory` provenance marker + `memory_id` so the
    merged stream stays distinguishable. Pending projection records need no
    overlay here: their canonical store timestamps are already available.
    """
    import daecore.server as _s
    from daecore.memory.coordinates import Attention, governance, standing
    from daecore.memory.search import _tokens

    store = _s._get_memory_store()

    q_terms = _tokens(query_text)
    items: list[dict] = []
    for record in store.list_records(include_inactive=True):
        if record.attention is Attention.CANDIDATE and not include_candidates:
            continue
        if record.attention is Attention.DORMANT and not include_dormant:
            continue
        if (getattr(record, 'metadata', None) or {}).get('scanner_flagged') is True:
            # Content-safety: a scanner-flagged body is withheld from the timeline
            # like every other recall surface (see memory.policy.is_scanner_flagged);
            # it surfaces only through the operator review path.
            continue
        corpus_date = _memory_timeline_date(record)
        if corpus_date is None:
            continue
        # Cheap pre-window before the (cheaper still) token filter: a record
        # outside [since, until] never reaches the merged list, so skip it here
        # too — `_order_timeline_hits` re-applies the same bound on the union.
        if since is not None and corpus_date < since:
            continue
        if until is not None and corpus_date > until:
            continue
        r_terms = _tokens(
            ' '.join([record.content, ' '.join(record.tags)])
        )
        if q_terms and not (q_terms & r_terms):
            continue
        items.append({
            'channel': 'generated_memory',
            'source': 'generated_memory',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': record.id,
            'title': f'memory:{record.id}',
            'text': record.content,
            'corpus_date': corpus_date,
            'origin': record.origin.value,
            'origin_subtype': record.origin_subtype,
            'standing': standing(record.origin, record.origin_subtype).value,
            'governance': governance(record.origin).value,
            'attention': record.attention.value,
            'tier': record.tier.value,
            'evidence': {
                'retrieval_pipeline': 'generated_memory_timeline',
                'memory_id': record.id,
                'corpus_date': corpus_date,
                'attention': record.attention.value,
            },
        })
        # Bound the scan contribution; the merge re-sorts and caps anyway, but
        # an unbounded home should not balloon the pre-merge list.
        if len(items) >= max_results * 5:
            break
    return items


def _search_timeline_merged(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
    include_candidates: bool = True,
    include_dormant: bool = False,
    request_cwd: str | None = None,
    telemetry_status: dict[str, object] | None = None,
) -> list[dict]:
    """Unified timeline: corpus `corpus_date` hits + memory bi-temporal records.

    Over-fetches BOTH surfaces, concatenates, then runs `_order_timeline_hits`
    ONCE over the union so corpus and memory items compete on equal footing at
    the date-window boundary (capping the corpus side first via
    `_search_corpus_timeline` would let it crowd out in-window memory records).
    The two surfaces are disjoint — memory records live only in the store, never
    as corpus chunks (the memory JSONL home is not a configured corpus source) —
    so no dedup is needed. Honest degradation: the memory contribution is
    best-effort (a missing/unbuildable store yields corpus-only), and corpus
    dates stay empty until the v10 refresh stamps them, so the tool is useful
    against memory today and fills in corpus dates post-refresh.
    """
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    corpus = _search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
        cwd=request_cwd,
    )
    try:
        memory_items = _memory_timeline_items(
            query_text, since=since, until=until, max_results=max_results,
            include_candidates=include_candidates,
            include_dormant=include_dormant,
            request_cwd=request_cwd,
        )
    except Exception:  # noqa: BLE001 — memory is best-effort; degrade to corpus-only
        memory_items = []
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = True
            telemetry_status['memory_degradation_reason'] = (
                'memory_store_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = False
    return _order_timeline_hits(
        corpus + memory_items,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )


_HISTORY_MAX_RESULTS = 25  # fixed result cap for recall_history


def _to_utc_iso(dt) -> str:
    """Canonical UTC ISO-8601 string for the recency sort key.

    `_search_history_merged` orders the merged stream by a plain string compare,
    so both surfaces must emit the SAME timestamp shape. Corpus carries an
    explicit `+00:00`; direct callers may supply a tz-naive memory `updated_at`.
    A naive string lacks the offset and lexically sorts BEFORE a
    same-instant offset string, mis-ranking same-date memory-vs-corpus items.
    Normalizing every memory timestamp to a UTC offset keeps the compare monotone.
    """
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()


def _memory_history_item(rec) -> dict | None:
    """Shape one currently eligible memory record for history/orientation."""

    if (getattr(rec, 'metadata', None) or {}).get('scanner_flagged') is True:
        return None
    from daecore.memory.coordinates import Origin, governance, standing

    if rec.origin is Origin.DERIVED:
        return None
    updated = getattr(rec, 'updated_at', None)
    if updated is None:
        return None
    revision = _to_utc_iso(updated)
    return {
        'title': f'memory:{rec.id}',
        'text': rec.content,
        'source_path': 'generated_memory',
        'lane': 'generated_memory',
        'memory_id': rec.id,
        'origin': rec.origin.value,
        'origin_subtype': rec.origin_subtype,
        'standing': standing(rec.origin, rec.origin_subtype).value,
        'governance': governance(rec.origin).value,
        'attention': rec.attention.value,
        'last_modified': revision,
        'evidence_ref': f'memory:{rec.id}',
        'revision': revision,
    }


def _recent_memory_items(
    max_results: int,
    *,
    include_candidates: bool = True,
    include_dormant: bool = False,
    request_cwd: str | None = None,
    strict: bool = False,
) -> list[dict]:
    """Active written/imported memory records, most-recently-MODIFIED first.

    Ordered by updated_at (true wall-clock write time). Derived (shelf-class)
    records are excluded. Reads the store directly and does NOT activate the
    records (no recall_count bump — this is a non-mutating recency browse).
    """
    import daecore.server as _s
    from daecore.memory.coordinates import Attention
    try:
        records = _s._get_memory_store().list_records(
            include_inactive=include_dormant,
        )
    except Exception:  # noqa: BLE001 — public history is best-effort
        if strict:
            raise
        return []

    rows = []
    for rec in records:
        if not rec.is_current:
            continue
        if rec.attention is Attention.CANDIDATE and not include_candidates:
            continue
        if rec.attention is Attention.DORMANT and not include_dormant:
            continue
        item = _memory_history_item(rec)
        if item is None:
            continue
        rows.append((rec.updated_at, item))
    rows.sort(key=lambda t: t[0], reverse=True)
    return [item for _updated, item in rows[:max_results]]


def _row_col(row, key: str, idx: int):
    return row[key] if hasattr(row, 'keys') else row[idx]


def _corpus_history_item(row) -> dict:
    from daecore.memory.coordinates import standing

    chunk_id = _row_col(row, 'id', 0)
    cd = _row_col(row, 'corpus_date', 4)
    origin = _row_col(row, 'origin', 5)
    origin_subtype = _row_col(row, 'origin_subtype', 6)
    try:
        resolved_standing = standing(origin, origin_subtype).value
    except ValueError:
        # Chunk rows are never revalidated on read; one malformed
        # (origin, origin_subtype) pair degrades attribution instead of
        # failing the whole history read.
        resolved_standing = None
    return {
        'title': _row_col(row, 'source_path', 2)
        or _row_col(row, 'source', 1)
        or '?',
        'text': _row_col(row, 'content', 3) or '',
        'source_path': _row_col(row, 'source_path', 2),
        'lane': 'corpus',
        'origin': origin,
        'origin_subtype': origin_subtype,
        'standing': resolved_standing,
        'last_modified': f'{cd}T00:00:00+00:00' if cd else None,
        'evidence_ref': f'corpus:{chunk_id}',
        'revision': str(chunk_id),
    }


def _recent_corpus_items(
    max_results: int, *, request_cwd: str | None = None,
    workspace_ref: str | None = None, strict: bool = False,
) -> list[dict]:
    """Most-recently-dated corpus documents, one row per source_path.

    corpus_date is the recency signal; NULL-dated docs are omitted. The normal
    strict corpus selection applies; store-owned memory remains global in the
    sibling channel.
    """
    import daecore.server as _s
    searcher = _s._get_searcher()
    conn = getattr(searcher, 'conn', None)
    if conn is None:
        if strict:
            raise RuntimeError('corpus index is unavailable')
        return []
    config = _s._get_config()
    if workspace_ref is None:
        selection, _local, _floor = _resolve_scoping(
            config, None, cwd=request_cwd,
        )
    else:
        # Conversation binding is stricter than configurable recall posture:
        # its attested cwd selects exactly one registered corpus workspace.
        selection = CorpusWorkspaceSelection.pinned(workspace_ref)
    allowed = _workspace_rowids_for(selection, config)
    if allowed == set():
        return []
    predicate = (
        "memory_id IS NULL AND invalid_at IS NULL AND served_to IS NULL "
        "AND corpus_state = 'live' AND corpus_date IS NOT NULL"
    )
    params: list[object] = []
    if allowed is not None:
        placeholders = ','.join('?' for _ in allowed)
        predicate += f" AND rowid IN ({placeholders})"
        params.extend(sorted(allowed))
    params.append(max_results)
    try:
        rows = conn.execute(
            "SELECT id, source, source_path, content, corpus_date, origin, "
            "origin_subtype FROM ("
            "SELECT id, source, source_path, content, corpus_date, origin, "
            "origin_subtype, "
            "ROW_NUMBER() OVER (PARTITION BY source_path "
            "ORDER BY corpus_date DESC, id ASC) AS recency_rank "
            "FROM chunks "
            f"WHERE {predicate}"
            ") WHERE recency_rank = 1 "
            "ORDER BY corpus_date DESC, source_path ASC, id ASC LIMIT ?",
            params,
        ).fetchall()
    except Exception:  # noqa: BLE001 — public history is best-effort
        if strict:
            raise
        return []
    return [_corpus_history_item(row) for row in rows]


def _orientation_items_for_refs(
    refs: tuple[tuple[str, str], ...],
    *,
    request_cwd: str,
    workspace_ref: str,
) -> list[dict]:
    """Rehydrate only exact receipt refs without a new broad recency browse."""

    import daecore.server as _s

    requested = {evidence_ref for evidence_ref, _revision in refs}
    if len(requested) != len(refs):
        raise ValueError('orientation receipt contains duplicate evidence refs')

    memory_refs = {
        evidence_ref[len('memory:'):]: evidence_ref
        for evidence_ref in requested
        if evidence_ref.startswith('memory:')
    }
    corpus_refs = {
        evidence_ref[len('corpus:'):]: evidence_ref
        for evidence_ref in requested
        if evidence_ref.startswith('corpus:')
    }
    if len(memory_refs) + len(corpus_refs) != len(requested):
        raise ValueError('orientation receipt contains an unknown evidence lane')

    by_ref: dict[str, dict] = {}
    if memory_refs:
        records = _s._get_memory_store().list_records(include_inactive=False)
        for rec in records:
            evidence_ref = memory_refs.get(str(rec.id))
            if evidence_ref is None:
                continue
            item = _memory_history_item(rec)
            if item is not None:
                by_ref[evidence_ref] = item

    if corpus_refs:
        searcher = _s._get_searcher()
        conn = getattr(searcher, 'conn', None)
        if conn is None:
            raise RuntimeError('corpus index is unavailable')
        config = _s._get_config()
        allowed = _workspace_rowids_for(
            CorpusWorkspaceSelection.pinned(workspace_ref), config
        )
        placeholders = ','.join('?' for _ in corpus_refs)
        rows = conn.execute(
            "SELECT id, source, source_path, content, corpus_date, origin, "
            "origin_subtype, rowid FROM chunks "
            f"WHERE id IN ({placeholders}) AND memory_id IS NULL "
            "AND invalid_at IS NULL AND served_to IS NULL",
            tuple(corpus_refs),
        ).fetchall()
        for row in rows:
            chunk_id = str(_row_col(row, 'id', 0))
            evidence_ref = corpus_refs.get(chunk_id)
            if evidence_ref is None:
                continue
            rowid = int(_row_col(row, 'rowid', 7))
            if allowed is not None and rowid not in allowed:
                continue
            by_ref[evidence_ref] = _corpus_history_item(row)

    if set(by_ref) != requested:
        raise LookupError('one or more orientation refs are unavailable')
    return [by_ref[evidence_ref] for evidence_ref, _revision in refs]


def _search_history_merged(
    max_results: int,
    *,
    include_candidates: bool = True,
    include_dormant: bool = False,
    request_cwd: str | None = None,
    telemetry_status: dict[str, object] | None = None,
) -> list[dict]:
    """Most-recently-modified items across corpus + written + imported memory.

    No query or embedding — pure recency browse. Merges both surfaces, sorts
    newest-first on the ISO last_modified key, caps to max_results. Derived
    memory records are excluded (written/imported only). Corpus items appear
    only when their corpus_date is stamped (schema-v10+ index); against a
    freshly-built index the result is memory-only, which is acceptable and
    never errors.
    """
    try:
        memory_items = _recent_memory_items(
            max_results,
            include_candidates=include_candidates,
            include_dormant=include_dormant,
            request_cwd=request_cwd,
            strict=True,
        )
    except Exception:  # noqa: BLE001 — public history is best-effort
        memory_items = []
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = True
            telemetry_status['memory_degradation_reason'] = (
                'memory_store_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = False

    try:
        corpus_items = _recent_corpus_items(
            max_results,
            request_cwd=request_cwd,
            strict=True,
        )
    except Exception:  # noqa: BLE001 — public history is best-effort
        corpus_items = []
        if telemetry_status is not None:
            telemetry_status['corpus_degraded'] = True
            telemetry_status['corpus_degradation_reason'] = (
                'corpus_index_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['corpus_degraded'] = False

    items = [
        item
        for item in memory_items + corpus_items
        if item.get('last_modified')
    ]
    items.sort(
        key=lambda it: (it['last_modified'], it.get('evidence_ref') or it.get('title') or ''),
        reverse=True,
    )
    return items[:max_results]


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

    config = _s._get_config()
    workspace_ids, local_workspace_ids, foreign_floor = _resolve_scoping(
        config, None, cwd=cwd
    )
    needs_reconstitute = any(source.reconstitute for source in config.sources)
    inner_top_k = max(top_k * 3, top_k + 10) if needs_reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_query_variant_pairs(query_text, query_embedding),
        # Only LIVE corpus is recallable as current guidance; sealed rows are
        # excluded here just as on the recent-corpus/timeline path.
        facet_rowids=_s._get_searcher()._rowids_for_facets(
            None, corpus_state='live',
        ),
        workspace_rowids=_workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    if needs_reconstitute:
        raw = _reconstitute_errors_entries(raw)
    return attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')


_BRIEF_CORPUS_PIPELINE = 'hybrid_rerank'


def _search_brief_channels(
    query_text: str,
    query_embedding,
    *,
    source_profile: str | None = None,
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

    A composed bundle keeps SEPARATE corpus and memory budgets because they
    render as two sections, so there is no single shared cut here. What fusion
    changes is that both channels are scored in one batched cross-encoder pass
    and therefore land on one comparable scale. Each channel still resolves its
    OWN scoring window — corpus off `max_corpus`, memory off `max_memory` — so
    the corpus:memory volume asymmetry cannot starve memory out of being scored,
    and a keyword-shape cap (a small absolute number) cannot hand whichever
    channel sits second zero scored candidates.

    Each channel keeps its own ranking policy: corpus carries the workspace
    posture; memory ranks on relevance alone (coordinate ranking off, no
    workspace priors), so its candidates, scores, and order stay
    workspace-invariant by construction. Store-side lifecycle gating stays
    downstream in `retrieve_memory_context` — only retrieval moves here. A
    composed bundle exposes no `include_candidates` control, so the membership
    gate here and the lifecycle gate downstream both take the candidate-visible
    default; they must keep answering that question the same way, or candidates
    would be retrieved and then filtered out.

    ``source_profile`` keeps its deterministic per-source caps by giving each
    profiled source its own channel. The caps are the point of the profile: one
    pooled corpus channel would let a single source consume the whole budget.
    """
    import daecore.server as _s
    from daecore.retrieval.channel_fusion import RerankChannel
    from daecore.retrieval.oci_ranker import OciRankConfig, QueryContext

    config = _s._get_config()
    searcher = _s._get_searcher()
    workspace_ids, local_workspace_ids, foreign_floor = _resolve_scoping(
        config, None, cwd=cwd,
    )
    workspace_rowids = _workspace_rowids_for(workspace_ids, config)

    def _scoped(rowids: set[int]) -> set[int]:
        return rowids if workspace_rowids is None else rowids & workspace_rowids

    channels = []
    # (channel name, delivered cap, reconstitute) in corpus assembly order.
    corpus_plan: list[tuple[str, int, bool]] = []
    if source_profile is None:
        needs_reconstitute = any(source.reconstitute for source in config.sources)
        channels.append(RerankChannel(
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
            # Reconstitution over-fetch is candidate/output headroom. It must
            # not widen the cross-encoder window, which is sized off the
            # delivered budget.
            rerank_top_k=max_corpus,
            dense_threshold=dense_threshold,
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        ))
        corpus_plan.append(('corpus', max_corpus, needs_reconstitute))
    else:
        by_name = {source.name: source for source in config.sources}
        caps = _PREPARE_AGENT_SOURCE_PROFILES[source_profile]
        for source_name, cap in caps.items():
            source = by_name.get(source_name)
            if source is None or cap <= 0:
                continue
            per_source_k = min(cap, max_corpus)
            name = f'corpus:{source_name}'
            channels.append(RerankChannel(
                name=name,
                # A profiled source is corpus-class by construction: projected
                # memory rows carry the reserved source name `memory`, which no
                # profile addresses, so the channels stay disjoint.
                rowids=_scoped(searcher._rowids_for_source(source_name)),
                top_k=(
                    max(per_source_k * 3, per_source_k + 10)
                    if source.reconstitute else per_source_k
                ),
                rerank_top_k=per_source_k,
                dense_threshold=dense_threshold,
                oci_context=QueryContext(tool=f'recall_{source_name}'),
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
            ))
            corpus_plan.append((name, per_source_k, source.reconstitute))

    memory_rowids = searcher._rowids_for_memory(
        include_candidates=True,
        include_dormant=include_dormant,
    )
    # The index row can lag the live store by one outbox hop. Preserve the
    # historical 4x candidate headroom so lifecycle-invalid rows do not occupy
    # the whole memory pool, while `rerank_top_k=max_memory` keeps that padding
    # from recreating the retired oversized cross-encoder pass.
    memory_top_k = max(max_memory * 4, max_memory)
    channels.append(RerankChannel(
        name='memory',
        rowids=memory_rowids,
        top_k=memory_top_k,
        rerank_top_k=max_memory,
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
        query_variants=_query_variant_pairs(query_text, query_embedding),
    )

    corpus_results: list[dict] = []
    for name, cap, reconstitute in corpus_plan:
        remaining = max_corpus - len(corpus_results)
        if remaining <= 0:
            break
        rows = list(ranked.get(name, []))
        if reconstitute:
            rows = _reconstitute_errors_entries(rows)
        corpus_results.extend(rows[:min(cap, remaining)])
    corpus_results = attach_evidence(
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
