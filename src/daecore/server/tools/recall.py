"""Recall tool factory: fixed facet tools (recall_decisions, recall_constraints,
recall_mechanism, recall_procedure, recall_risks), recall_timeline, and
recall_history.

All recall tools are hand-built here — no source-name-based `recall_<name>`
tools are ever minted. Ingestion is unchanged (sources are still parsed,
indexed, and facet-stamped); agents reach that content through the fixed
tools above. Shared retrieval helpers are accessed via the parent module so
patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import json
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.workspace.registry import load_registry  # module-level so tests can patch it


def empty_result_metadata(
    *,
    query: str,
    corpus_size_in_zone: int,
    warmup: bool,
) -> dict:
    """Return structured metadata for zero-result recall responses."""
    query_l = (query or '').lower()
    knowledge_terms = {'what', 'why', 'how', 'pattern', 'rule', 'decision', 'lesson', 'error'}
    # A knowledge-shaped query (lessons, rules, rationale) routes to the
    # trap facet recall; everything else falls back to `brief`. There is
    # no `recall_expertise` tool — knowledge intent is served by the fixed facet
    # recalls, of which recall_risks absorbs the lesson/error/pitfall axis.
    suggested = 'brief'
    if any(term in query_l for term in knowledge_terms):
        suggested = 'recall_risks'
    import daecore.server as _s
    try:
        building = _s.index_build_in_progress()
    except Exception:
        building = False
    # Check whether the global registry has zero absorbed workspaces. This is
    # advisory only — bare recall never errors, and a corrupt registry here must
    # not propagate (it would violate that invariant).
    no_workspaces = False
    try:
        _reg = load_registry()
        no_workspaces = len(_reg.workspaces) == 0
    except Exception:  # noqa: BLE001 — advisory enrichment must never raise
        pass
    # `building` wins the reason: during the cold first build the index is an
    # empty placeholder, so a zero-result is "still indexing", not a genuinely
    # empty corpus — the agent must not treat it as "no memory exists".
    reason = (
        'index_build_in_progress'
        if building else
        'warmup_mode_active'
        if warmup else
        'no_workspaces_absorbed'
        if no_workspaces else
        'empty_source_zone'
        if corpus_size_in_zone == 0 else
        'no_hits_above_threshold'
    )
    result: dict = {
        'warmup': bool(warmup),
        'index_status': 'building' if building else 'ready',
        'corpus_size_in_zone': int(corpus_size_in_zone),
        'suggested_next_tool': suggested,
        'reason': reason,
    }
    if reason == 'no_workspaces_absorbed':
        result['hint'] = 'No workspaces absorbed — run `daecore absorb <path>`, then `daecore refresh`.'
    return result



# ---------------------------------------------------------------------------
# Facet-routed recall tools (the built-in default)
# ---------------------------------------------------------------------------

# One intent sentence per facet, prepended to each tool's description so an
# agent picks by question shape: mechanism answers "how does this system
# work?", procedure answers "what steps to run?", and they are not
# interchangeable.
_FACET_TOOL_INTENT: dict[str, str] = {
    'decision': (
        'Recall recorded decisions: choices of one option over alternatives, '
        'with their rationale (ADR-style "chose A over B because Z").'
    ),
    'constraint': (
        'Recall active constraints: rules, policies, conventions, and '
        'invariants that must be followed.'
    ),
    'mechanism': (
        'Recall how a system works: how a system, component, schema, API, or '
        'mechanism is structured, connected, or behaves.'
    ),
    'procedure': (
        'Recall how to perform an operation: sequenced actions, commands, or '
        'checklist steps for a task, runbook, operation, or migration.'
    ),
    'trap': (
        'Recall known risks: past failures (traps), bugs, pitfalls, and '
        'resolved errors with root cause and fix.'
    ),
}


_CORPUS_EMBEDDER_DEGRADATION = 'corpus_embedder_unavailable'
_MEMORY_EMBEDDER_DEGRADATION = 'memory_embedder_unavailable'
_DENSE_POOL_TRUNCATED = 'dense_pool_truncated'


def _dense_pool_degradation():
    """The searcher's dense-pool truncation record for THIS process, or None.

    A COMPLETENESS caveat, not a validity one, which is why it is reported
    separately from ``degradation_reason`` instead of becoming its value:
    the served rows are real and correctly ranked, only the pool the
    structural filters ran over was cut short of the requested depth. The
    channel's single reason also gates the result cache and carries a
    precedence order among mutually exclusive failures; a corpus permanently
    past the exact-scan bound would otherwise disable caching for every query
    and mask an embedder outage behind a ceiling that does not invalidate an
    answer.

    The record is searcher-lifetime state, refreshed on every truncation and
    cleared only by `reload()`, so it reports the CURRENT index generation's
    ceiling rather than one query's. A query whose own pool happened to fit can
    therefore still carry it. That is the conservative direction — the ceiling
    is a property of corpus size against a configured bound, so a generation
    that truncated once truncates for every corpus-deep pool until it is
    rebuilt — but it is a per-generation claim, not a per-query one.

    Never raises: a caveat that can take down a recall is worse than a missing
    caveat, and a caller that stubs the searcher has no record to read.
    """
    import daecore.server as _s

    try:
        return getattr(_s._get_searcher(), 'dense_degradation', None)
    except Exception:  # noqa: BLE001 — a caveat must never break a recall
        return None


def _dense_pool_status(record) -> dict:
    """Channel-status entry for a truncated dense pool."""
    return {
        'code': str(getattr(record, 'code', _DENSE_POOL_TRUNCATED)),
        'requested': int(getattr(record, 'requested', 0)),
        'served': int(getattr(record, 'served', 0)),
        'corpus': int(getattr(record, 'corpus', 0)),
    }


def _dense_pool_note(record) -> str:
    """Body note for a truncated dense pool, in the degradation-note shape."""
    return (
        f'\n\n{getattr(record, "message", _DENSE_POOL_TRUNCATED)} The results '
        'shown are ranked normally; this bounds completeness, not their '
        'validity.'
    )


def _embed_query_or_degrade(query: str):
    """Embed ``query``; on embedder failure fall back to the lexical lane.

    Returns ``(embedding_or_None, degradation_reason_or_None)``. A missing or
    unloadable model is a fact about the DENSE lane, not about the corpus: BM25
    still answers, so raising here would take a whole recall down over one
    unavailable component — the same reasoning the memory channel already
    applies to an unopenable store. The reason is surfaced to the caller rather
    than swallowed; a silently lexical answer misrepresents its own quality.

    ``ModelStagingInProgress`` re-raises: it is not an outage — the bundle is
    downloading and will answer shortly — and the tool runtime maps exactly
    this exception to the structured retryable refusal (retry_after_sec).
    Swallowing it here would hand the caller a silently weaker lexical answer
    when 'retry in 30s' is both available and strictly better.
    """
    import daecore.server as _s
    from daecore.inference.model_registry import ModelStagingInProgress

    try:
        return _s._embed(query), None
    except ModelStagingInProgress:
        raise
    except Exception:  # noqa: BLE001 — dense is one lane, not the whole recall
        return None, _CORPUS_EMBEDDER_DEGRADATION


def _memory_query_log_row(
    item: dict,
    *,
    pipeline: str | None,
    degradation_reason: str | None,
    shown: str,
    drop_reason: str | None = None,
) -> dict:
    """Content-free query-log projection for one memory-channel disposition."""
    row = {
        'chunk_id': item.get('memory_id') or '',
        'memory_id': item.get('memory_id') or '',
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'section_path': item.get('tier'),
        'score': item.get('score'),
        'rank': item.get('rank') if shown == 'delivered' else None,
        'ranking_pipeline': item.get('ranking_pipeline') or pipeline,
        'score_kind': item.get('score_kind'),
        'degradation_reason': degradation_reason,
        'pending_projection': item.get('pending_projection'),
        'shown': shown,
    }
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


def _corpus_query_log_row(
    item: dict,
    *,
    shown: str,
    drop_reason: str | None = None,
) -> dict:
    """Query-log projection for one corpus-channel disposition."""
    row = {**item, 'shown': shown}
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


def _corpus_row_identity(item: dict) -> str:
    """Stable identity for comparing an over-fetch pool with a delivered cut."""
    return str(item.get('chunk_id') or item.get('id') or '')


def _merged_channel_status(
    results: list[dict],
    *,
    corpus_workspace_unresolved: bool,
    retrieval_status: dict[str, object] | None = None,
) -> dict:
    """Channel delivery counts for timeline/history merged-result tools."""
    retrieval_status = retrieval_status or {}
    memory_rows = sum(
        bool(item.get('memory_id')) or item.get('source') == 'generated_memory'
        for item in results
        if isinstance(item, dict)
    )
    corpus_rows = len(results) - memory_rows
    corpus_degraded = (
        corpus_workspace_unresolved
        or retrieval_status.get('corpus_degraded') is True
    )
    corpus_degradation_reason = (
        'corpus_workspace_unresolved'
        if corpus_workspace_unresolved
        else retrieval_status.get('corpus_degradation_reason')
    )
    memory_degraded = retrieval_status.get('memory_degraded') is True
    memory_degradation_reason = retrieval_status.get(
        'memory_degradation_reason',
    )
    dense_pool_truncated = retrieval_status.get('corpus_dense_pool_truncated')
    return {
        'corpus': {
            'attempted': True,
            'delivered_rows': corpus_rows,
            'computed_only_rows': 0,
            'degraded': corpus_degraded,
            **(
                {'degradation_reason': str(corpus_degradation_reason)}
                if corpus_degradation_reason
                else {}
            ),
            **(
                {_DENSE_POOL_TRUNCATED: dense_pool_truncated}
                if dense_pool_truncated
                else {}
            ),
        },
        'memory': {
            'attempted': True,
            'delivered_rows': memory_rows,
            'computed_only_rows': 0,
            'degraded': memory_degraded,
            **(
                {'degradation_reason': str(memory_degradation_reason)}
                if memory_degradation_reason
                else {}
            ),
        },
    }


def _make_facet_recall_tool(
    tool_name: str,
    content_types: list[str] | None = None,
    *,
    reconstitute: bool = False,
):
    """Build a semantic operation over corpus plus optional global memory.

    The operation name expresses caller intent through the natural-language
    query; retrieval ranks on query/content relevance alone, and stored facet
    stamps remain labels on each result. The corpus channel is always
    class-fenced to canonical corpus rows and is strict by workspace by
    default. Store-owned memory is a separate, installation-global channel.
    ``as_of`` returns the supersession-aware snapshot current at a past time;
    ``include_superseded`` attaches a corrected memory's predecessor.
    """
    label = tool_name.replace('recall_', '').replace('_', ' ').title()
    # The facet this tool declares (single content_type): the production-faithful
    # query facet, logged without a labeling pass.
    query_facet = content_types[0] if content_types and len(content_types) == 1 else None

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        threshold: float = 0.20,
        max_results: int = 20,
        include_memory: bool = True,
        include_candidates: bool = True,
        include_dormant: bool = True,
        include_superseded: bool = False,
        as_of: str | None = None,
        workspaces: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        try:
            query = _s._clamp_query(query)
        except ValueError as e:
            return f"ERROR: {e}"
        threshold = _s._clamp_threshold(threshold)
        max_results = _s._clamp_max_results(max_results)
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        as_of_dt = None
        if as_of is not None:
            from daecore.memory.as_of import parse_as_of
            try:
                as_of_dt = parse_as_of(as_of)
            except ValueError as e:
                return f"ERROR: {e}"

        try:
            workspace_ids, local_workspace_ids, foreign_floor = _s._resolve_scoping(
                _s._get_config(), workspaces, cwd=request_cwd
            )
        except ValueError as e:
            return f"ERROR: {e}"
        federate_memory = bool(include_memory and query_facet is not None)
        cache_key = (
            tool_name, query, threshold, max_results, workspace_ids,
            local_workspace_ids, foreign_floor,
        )
        # Query-time memory federation reads the mutable store, so it bypasses
        # the corpus result cache even though retrieval itself is non-mutating.
        cacheable = not federate_memory and as_of_dt is None
        cached, cache_identity = (
            _s._cache_lookup(cache_key)
            if cacheable
            else (None, None)
        )
        expansion_metadata = None
        memory_log_dropped: list[dict] = []
        corpus_log_dropped: list[dict] = []
        memory_log_pipeline: str | None = None
        memory_log_degradation: str | None = None
        corpus_degradation_reason: str | None = None
        dense_truncation = None
        if cached is not None:
            body, hits, results = cached
            expansion_metadata = getattr(results, 'expansion_metadata', None)
            memory_items: list[dict] = []
            memory_degradation_reason = None
            cache_hit = True
            # No retrieval ran, so this response makes no fresh completeness
            # claim; the cached body still carries the caveat it was built with.
            _s._profile_recall('cache_hit')
        else:
            _s._profile_recall('cache_miss')
            t = time.perf_counter()
            q, corpus_degradation_reason = _embed_query_or_degrade(query)
            _s._profile_recall('query_embed', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            memory_items: list[dict] = []
            memory_degradation_reason: str | None = None
            if not federate_memory:
                # Corpus-only recall: no second channel to fuse with, so the
                # ordinary single-channel path is already one rerank pass.
                results = _s._search_corpus_by_facets(
                    query, q,
                    reconstitute=reconstitute,
                    top_k=max_results,
                    top_n=min(max(max_results * 5, 50), _s._MCP_MAX_RESULTS),
                    dense_threshold=threshold,
                    workspace_ids=workspace_ids,
                    local_workspace_ids=local_workspace_ids,
                    foreign_floor=foreign_floor,
                )
                expansion_metadata = getattr(results, 'expansion_metadata', None)
                _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
            else:
                # Federated recall: corpus and store memory are ranked together
                # in ONE cross-encoder pass, so both channels land on one
                # comparable relevance scale and the caller's `max_results` is a
                # single budget across them rather than a quota each.
                from daecore.retrieval.channel_fusion import apply_fused_budget
                from daecore.retrieval.context_composer import retrieve_memory_context
                results, memory_hits, memory_rank_metadata = _s._search_recall_channels(
                    query, q,
                    reconstitute=reconstitute,
                    budget=max_results,
                    dense_threshold=threshold,
                    workspace_ids=workspace_ids,
                    local_workspace_ids=local_workspace_ids,
                    foreign_floor=foreign_floor,
                    include_candidates=include_candidates,
                    include_dormant=include_dormant,
                )
                expansion_metadata = getattr(results, 'expansion_metadata', None)
                _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
                from daecore.server.search import MEMORY_STORE_UNAVAILABLE
                if memory_hits is MEMORY_STORE_UNAVAILABLE:
                    # The fused pass ranked memory rows but hydration could not
                    # open the store — a store fault, not an empty projection.
                    # Re-trying the open below could succeed and relabel the
                    # outage 'no_memory_index_rows', advising a refresh that
                    # fixes nothing, so the whole channel is reported
                    # unavailable for THIS call instead.
                    memory_degradation_reason = 'memory_store_unavailable'
                    memory_log_degradation = memory_degradation_reason
                    memory_store = None
                    memory_hits = None
                else:
                    try:
                        memory_store = _s._get_memory_store()
                    except Exception:  # noqa: BLE001 — corpus survives an unavailable store
                        memory_degradation_reason = 'memory_store_unavailable'
                        memory_log_degradation = memory_degradation_reason
                        memory_store = None
                if memory_store is not None:
                    try:
                        # Retrieval is already done; this applies the
                        # store-side stages only — lifecycle gating against the
                        # live record, pending-projection union, predecessor
                        # hydration. Relevance-only memory federation
                        # (membership-monotone): the memory channel ranks by
                        # relevance like brief, NOT by the content_types stamp
                        # — an off-facet but relevant note still surfaces
                        # (labeled with its type).
                        memory_context = retrieve_memory_context(
                            memory_store,
                            query,
                            limit=max_results,
                            include_candidates=include_candidates,
                            include_dormant=include_dormant,
                            include_superseded=include_superseded,
                            prefetched_hits=memory_hits,
                            prefetched=True,
                        )
                        memory_items = list(memory_context.get('items', []))
                        memory_log_pipeline = memory_context.get('ranking_pipeline')
                        memory_log_degradation = memory_context.get(
                            'degradation_reason',
                        )
                        memory_log_dropped.extend(
                            dict(drop)
                            for drop in memory_context.get('dropped') or []
                            if isinstance(drop, dict)
                        )
                        if memory_context.get('degraded'):
                            memory_degradation_reason = str(
                                memory_context.get('degradation_reason')
                                or 'memory_retrieval_degraded'
                            )
                        for item in memory_items:
                            item.update(
                                memory_rank_metadata.get(
                                    item.get('memory_id'),
                                    {},
                                ),
                            )
                        pre_cut_memory = list(memory_items)
                    except Exception:  # noqa: BLE001 — memory channel must never break corpus recall
                        memory_items = []
                        memory_degradation_reason = 'memory_context_unavailable'
                        memory_log_degradation = memory_degradation_reason
                        pre_cut_memory = []
                else:
                    pre_cut_memory = []
                if q is None and memory_degradation_reason is None:
                    # The embedder outage hit BOTH channels: the fused pass
                    # ranked memory by BM25 alone, and retrieve_memory_context
                    # (prefetched) cannot see that the dense lane was absent.
                    # A channel_status claiming healthy hybrid memory recall
                    # would keep the caller from retrying once the embedder
                    # recovers, so the impairment is stamped here.
                    memory_degradation_reason = _MEMORY_EMBEDDER_DEGRADATION
                    memory_log_degradation = (
                        memory_log_degradation or memory_degradation_reason
                    )
                # One budget across both channels, cut on the shared relevance
                # order. Both channels received candidate and scoring access
                # upstream; neither is owed a delivered result slot.
                pre_cut_corpus = list(results)
                cut = apply_fused_budget(
                    {'corpus': results, 'memory': memory_items},
                    budget=max_results,
                )
                results = cut['corpus']
                memory_items = cut['memory']
                delivered_corpus_ids = {
                    _corpus_row_identity(item)
                    for item in results
                    if _corpus_row_identity(item)
                }
                corpus_log_dropped.extend(
                    {
                        **item,
                        'drop_reason': 'shared_budget',
                    }
                    for item in pre_cut_corpus
                    if (
                        _corpus_row_identity(item)
                        and _corpus_row_identity(item) not in delivered_corpus_ids
                    )
                )
                delivered_after_cut = {
                    item.get('memory_id')
                    for item in memory_items
                    if item.get('memory_id')
                }
                memory_log_dropped.extend(
                    {
                        **item,
                        'drop_reason': 'shared_budget',
                    }
                    for item in pre_cut_memory
                    if (
                        item.get('memory_id')
                        and item.get('memory_id') not in delivered_after_cut
                    )
                )

            # Read after retrieval: the record describes the pool THIS query
            # ran over, on either branch.
            dense_truncation = _dense_pool_degradation()

            as_of_note = ''
            if as_of_dt is not None:
                from daecore.memory.as_of import apply_as_of, resolve_history
                _as_of_store = _s._get_memory_store()
                # Corpus rows pass through apply_as_of (no memory_id). The memory
                # axis additionally pulls in the query's supersession-chain
                # predecessors (relevance-only, no facet gate), so a term that
                # lives only in a retired version still surfaces — and
                # SUPERSEDED-only keeps archived/quarantined records hidden. Only
                # when memory is actually being federated.
                results, _sub_c, _drop_c, _exp_c = apply_as_of(
                    results, as_of_dt, _as_of_store,
                )
                _sub_m = _drop_m = _exp_m = 0
                if federate_memory:
                    pre_as_of_memory = list(memory_items)
                    memory_items, _sub_m, _drop_m, _exp_m = resolve_history(
                        memory_items, query, as_of_dt, _as_of_store,
                        limit=max_results,
                        include_candidates=include_candidates,
                    )
                    delivered_as_of = {
                        item.get('memory_id')
                        for item in memory_items
                        if item.get('memory_id')
                    }
                    memory_log_dropped.extend(
                        {
                            **item,
                            'drop_reason': 'as_of_time_filter',
                        }
                        for item in pre_as_of_memory
                        if (
                            item.get('memory_id')
                            and item.get('memory_id') not in delivered_as_of
                        )
                    )
                as_of_note = (
                    f"\n\n_as_of {as_of}: substituted {_sub_c + _sub_m}, "
                    f"dropped {_drop_c + _drop_m}, expanded {_exp_c + _exp_m} "
                    f"(versions current at that time)._"
                )

            if federate_memory:
                # Evidence ranks describe the final delivered section order,
                # after the shared cut and any historical substitution.
                for rank, result in enumerate(results, start=1):
                    evidence = result.get('evidence')
                    if isinstance(evidence, dict):
                        result['evidence'] = {**evidence, 'rank': rank}
                for rank, item in enumerate(memory_items, start=1):
                    item['rank'] = rank

            t = time.perf_counter()

            from daecore.server.formatting import (
                format_memory_results as _format_memory_results,
            )
            from daecore.server.formatting import (
                format_simple_results as _format_simple_results,
            )
            corpus_parts = _format_simple_results(label, results)
            memory_parts = (
                _format_memory_results('Generated Memory (evidence)', memory_items)
                if memory_items else []
            )
            if corpus_parts or memory_parts:
                body = '\n'.join([*corpus_parts, *memory_parts])
            else:
                no_match_msg = f'No matching {label.lower()} found above threshold.'
                metadata = empty_result_metadata(
                    query=query,
                    corpus_size_in_zone=len(results),
                    warmup=False,
                )
                metadata_block = (
                    "\n\nmetadata: "
                    + json.dumps(metadata, sort_keys=True)
                )
                body = f'{no_match_msg}{metadata_block}'
            if workspace_ids.state == 'unresolved':
                body += (
                    "\n\ncorpus_workspace_unresolved: no request workspace or "
                    "active workspace could be resolved, or the resolved "
                    "workspace is disabled (`daecore enable <workspace>` "
                    "restores it); the corpus channel was empty and the "
                    "global memory channel remained enabled."
                )
            if corpus_degradation_reason is not None:
                body += (
                    "\n\ncorpus_channel_degraded: "
                    f"{corpus_degradation_reason}. The corpus channel ranked "
                    "lexically (BM25) only; semantically-phrased matches that "
                    "share no vocabulary with the query may be missing."
                )
                if foreign_floor is not None:
                    # Global posture was active: with no dense scores the
                    # foreign-relevance floor had nothing to measure, so
                    # cross-workspace rows were admitted ungated rather than
                    # silently collapsing recall to the local workspace.
                    body += (
                        " Cross-workspace rows were admitted WITHOUT their "
                        "dense-relevance floor (no dense scores existed to "
                        "measure them against)."
                    )
            if memory_degradation_reason is not None:
                body += (
                    "\n\nmemory_channel_degraded: "
                    f"{memory_degradation_reason}."
                )
            if dense_truncation is not None:
                body += _dense_pool_note(dense_truncation)
            if as_of_note:
                body = body + as_of_note
            _s._profile_recall('format', (time.perf_counter() - t) * 1000)
            hits = len(results) + len(memory_items)
            # A lexical-only answer must not be cached: it would outlive the
            # outage and serve degraded results as if they were complete.
            if cacheable and corpus_degradation_reason is None:
                _s._cache_put(
                    cache_key,
                    body,
                    hits,
                    results,
                    expected_identity=cache_identity,
                )
            cache_hit = False

        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log_results = [
            _corpus_query_log_row(result, shown='delivered')
            for result in (results or [])
        ]
        delivered_corpus_ids = {
            _corpus_row_identity(result)
            for result in (results or [])
            if _corpus_row_identity(result)
        }
        seen_corpus_dropped: set[str] = set()
        for drop in corpus_log_dropped:
            chunk_id = _corpus_row_identity(drop)
            if (
                not chunk_id
                or chunk_id in delivered_corpus_ids
                or chunk_id in seen_corpus_dropped
            ):
                continue
            seen_corpus_dropped.add(chunk_id)
            query_log_results.append(
                _corpus_query_log_row(
                    drop,
                    shown='computed_only',
                    drop_reason=str(drop.get('drop_reason') or 'not_delivered'),
                ),
            )
        if federate_memory:
            delivered_memory_ids = {
                item.get('memory_id')
                for item in memory_items
                if item.get('memory_id')
            }
            query_log_results.extend(
                _memory_query_log_row(
                    item,
                    pipeline=memory_log_pipeline,
                    degradation_reason=memory_log_degradation,
                    shown='delivered',
                )
                for item in memory_items
            )
            seen_dropped: set[str] = set()
            for drop in memory_log_dropped:
                memory_id = str(drop.get('memory_id') or '')
                if (
                    not memory_id
                    or memory_id in delivered_memory_ids
                    or memory_id in seen_dropped
                ):
                    continue
                seen_dropped.add(memory_id)
                query_log_results.append(
                    _memory_query_log_row(
                        drop,
                        pipeline=memory_log_pipeline,
                        degradation_reason=memory_log_degradation,
                        shown='computed_only',
                        drop_reason=str(
                            drop.get('drop_reason') or 'not_delivered',
                        ),
                    ),
                )
        # One reason per channel, as the taxonomy allows. An unresolved
        # workspace outranks a lexical fallback: it means there was no corpus
        # to rank at all, which is the more actionable fact.
        corpus_status_reason = (
            'corpus_workspace_unresolved'
            if workspace_ids.state == 'unresolved'
            else corpus_degradation_reason
        )
        channel_status = {
            'corpus': {
                'attempted': True,
                'delivered_rows': len(results or []),
                'computed_only_rows': len(seen_corpus_dropped),
                'degraded': bool(corpus_status_reason),
                **(
                    {'degradation_reason': corpus_status_reason}
                    if corpus_status_reason
                    else {}
                ),
                **(
                    {_DENSE_POOL_TRUNCATED: _dense_pool_status(dense_truncation)}
                    if dense_truncation is not None
                    else {}
                ),
            },
            'memory': {
                'attempted': federate_memory,
                'delivered_rows': sum(
                    1
                    for row in query_log_results
                    if row.get('memory_id')
                    and row.get('shown') != 'computed_only'
                ),
                'computed_only_rows': sum(
                    1
                    for row in query_log_results
                    if row.get('memory_id')
                    and row.get('shown') == 'computed_only'
                ),
                'degraded': bool(memory_degradation_reason),
                **(
                    {'degradation_reason': memory_degradation_reason}
                    if memory_degradation_reason
                    else {}
                ),
            },
        }
        query_log.append_recall(
            tool=tool_name,
            query=query,
            results=query_log_results,
            duration_ms=elapsed_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
            expansion=expansion_metadata,
            channel_status=channel_status,
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_info = {
                "corpus_state": workspace_ids.state,
                "workspace_ids": list(workspace_ids.workspace_ids),
                "memory_membership": "installation_global",
            }
            _top_scores = [
                r.get("score") for r in query_log_results
                if r.get("shown") != "computed_only"
                if r.get("score") is not None
            ][:5]
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=_top_scores,
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name,
            body,
            hits,
            elapsed_ms,
            metrics=metrics,
            summary=summary,
            inspect_hint=True,
        )

    intent = _FACET_TOOL_INTENT.get(query_facet, '')
    intent_line = f"{intent}\n\n" if intent else ''
    _tool.__name__ = tool_name
    _tool.__doc__ = (
        f"{intent_line}"
        f"Recall operation for the '{query_facet}' facet. Both channels rank "
        f"on query/content relevance alone; result facets, tier, and "
        f"attention are labels, never membership filters or ranking inputs. "
        f"The corpus channel is workspace-strict by default. The optional "
        f"generated/imported memory channel is separate and always "
        f"installation-global.\n\n"
        f"Args:\n"
        f"    query: a natural-language question.\n"
        f"    threshold: dense-cosine floor in [0,1] (default 0.20).\n"
        f"    max_results: cap on returned hits (default 20).\n"
        f"    include_memory: also surface global generated/imported memory "
        f"from store.enc at query time (default True). False returns only "
        f"the workspace-selected corpus channel.\n"
        f"    include_candidates: include candidate memories (default True). "
        f"False hard-filters candidates from the final result, including "
        f"historical substitutions.\n"
        f"    include_dormant: dormant current memories are searchable by "
        f"default and surface labeled; pass False to exclude them.\n"
        f"    include_superseded: attach a corrected memory winner's retired "
        f"predecessor content (default False; heavier store read).\n"
        f"    as_of: ISO-8601 timestamp for bi-temporal recall — returns the "
        f"version of each memory current at that time (supersession-aware). "
        f"Omit for current state.\n"
        f"    workspaces: corpus-only selector. Omit for the strict active-"
        f"workspace default; use 'all', 'active', or comma-separated "
        f"registered ids/names. It never scopes generated/imported memory."
    )
    return _tool


def _make_timeline_recall_tool():
    """Build the `recall_timeline` tool: a unified date-ordered stream.

    Distinct from `_make_facet_recall_tool` — it routes through
    `_search_timeline_merged` (date windowing + ordering over both surfaces)
    rather than facet filtering, and its signature carries `since`/`until`/`order`
    instead of lifecycle/authority. Merges corpus `corpus_date` hits with memory
    records ordered on their bi-temporal axis (`valid_at`, falling back to
    `observed_at`/`created_at`). Honest degradation — corpus dates stay empty
    until the schema-v10 refresh stamps them, so the stream is memory-only
    against a freshly-built index and fills in corpus dates after refresh.
    """
    tool_name = 'recall_timeline'
    label = 'Timeline'
    query_facet = None

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        since: str | None = None,
        until: str | None = None,
        max_results: int = 20,
        order: str = 'desc',
        include_candidates: bool = True,
        include_dormant: bool = True,
        as_of: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        try:
            query = _s._clamp_query(query)
        except ValueError as e:
            return f"ERROR: {e}"
        max_results = _s._clamp_max_results(max_results)
        order = 'asc' if str(order).lower() == 'asc' else 'desc'
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        as_of_dt = None
        if as_of is not None:
            from daecore.memory.as_of import parse_as_of
            try:
                as_of_dt = parse_as_of(as_of)
            except ValueError as e:
                return f"ERROR: {e}"

        # No result cache: the merged stream reads the mutable memory store
        # (store.enc, or explicit JSONL), which never bumps the index DB mtime the result
        # cache invalidates on — a `remember()` between two identical queries
        # would otherwise serve a stale hit that omits the new record. This
        # mirrors `recall_memory`, the other store-backed tool, which bypasses
        # the cache for the same reason.
        _s._profile_recall('cache_miss')
        t = time.perf_counter()
        q, corpus_degradation_reason = _embed_query_or_degrade(query)
        _s._profile_recall('query_embed', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        corpus_selection, _local_ws, timeline_foreign_floor = _s._resolve_scoping(
            _s._get_config(), None, cwd=request_cwd,
        )
        retrieval_status: dict[str, object] = {}
        if corpus_degradation_reason is not None:
            retrieval_status['corpus_degraded'] = True
            retrieval_status['corpus_degradation_reason'] = corpus_degradation_reason
        results = _s._search_timeline_merged(
            query, q,
            since=since,
            until=until,
            order=order,
            max_results=max_results,
            # Timeline orders by date, not dense affinity; a permissive
            # floor keeps older-but-relevant dated hits in the window.
            dense_threshold=_s._MCP_DEFAULT_THRESHOLD,
            include_candidates=include_candidates,
            include_dormant=include_dormant,
            # Containment resolves from THIS request's cwd, never the shared
            # active pointer another concurrent session may have set.
            request_cwd=request_cwd,
            telemetry_status=retrieval_status,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        # Read after retrieval: the record describes the pool THIS query ran over.
        dense_truncation = _dense_pool_degradation()
        if dense_truncation is not None:
            retrieval_status['corpus_dense_pool_truncated'] = _dense_pool_status(
                dense_truncation,
            )
        as_of_note = ''
        if as_of_dt is not None:
            from daecore.memory.as_of import apply_as_of
            results, _sub, _drop, _exp = apply_as_of(
                results,
                as_of_dt,
                _s._get_memory_store(),
                include_candidates=include_candidates,
            )
            as_of_note = (
                f"\n\n_as_of {as_of}: substituted {_sub}, dropped {_drop}, "
                f"expanded {_exp} (versions current at that time)._"
            )
        t = time.perf_counter()
        from daecore.server.formatting import (
            format_simple_results as _format_simple_results,
        )
        parts = _format_simple_results(label, results)
        if parts:
            body = '\n'.join(parts)
        else:
            no_match_msg = (
                f'No dated {label.lower()} entries found for this query.'
            )
            metadata = empty_result_metadata(
                query=query,
                corpus_size_in_zone=len(results),
                warmup=False,
            )
            metadata_block = (
                "\n\nmetadata: "
                + json.dumps(metadata, sort_keys=True)
            )
            body = f'{no_match_msg}{metadata_block}'
        if as_of_note:
            body = body + as_of_note
        if corpus_selection.state == 'unresolved':
            body += (
                "\n\ncorpus_workspace_unresolved: no request workspace or "
                "active workspace could be resolved; the corpus channel was "
                "empty and the global memory channel remained enabled."
            )
        if corpus_degradation_reason is not None:
            body += (
                "\n\ncorpus_channel_degraded: "
                f"{corpus_degradation_reason}. The corpus channel ranked "
                "lexically (BM25) only; semantically-phrased matches that "
                "share no vocabulary with the query may be missing."
            )
            if timeline_foreign_floor is not None:
                # Same disclosure as the facet-recall path: with no dense
                # scores the foreign floor had nothing to measure against.
                body += (
                    " Cross-workspace rows were admitted WITHOUT their "
                    "dense-relevance floor (no dense scores existed to "
                    "measure them against)."
                )
        if dense_truncation is not None:
            body += _dense_pool_note(dense_truncation)
        _s._profile_recall('format', (time.perf_counter() - t) * 1000)
        hits = len(results)
        cache_hit = False

        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1, found=hits, retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1, found=hits, retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log.append_recall(
            tool=tool_name,
            query=query,
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
            expansion=getattr(results, 'expansion_metadata', None),
            channel_status=_merged_channel_status(
                list(results or []),
                corpus_workspace_unresolved=(
                    corpus_selection.state == 'unresolved'
                ),
                retrieval_status=retrieval_status,
            ),
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_info = {
                "corpus_default": getattr(
                    getattr(_s._get_config(), 'cross_workspace', None),
                    'default', 'active',
                ),
                "memory_membership": "installation_global",
            }
            _top_scores = [
                r.get("score") for r in (results or [])[:5]
                if r.get("score") is not None
            ]
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=_top_scores,
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name, body, hits, elapsed_ms, metrics=metrics, summary=summary,
            inspect_hint=True,
        )

    _tool.__name__ = tool_name
    _tool.__doc__ = (
        "A unified, date-ordered stream for a query: corpus hits dated by each "
        "document's resolved `corpus_date`, merged with generated-memory records "
        "dated on their bi-temporal axis (`valid_at`, then `observed_at`, then "
        "`created_at`).\n\n"
        "Returns only date-bearing items, optionally windowed to [since, until], "
        "sorted by date. Memory items carry a `generated_memory` provenance "
        "marker and `memory_id`; superseded memory records are included at their "
        "`valid_at` because a timeline is historical.\n\n"
        "Corpus is request-workspace strict by default. Store-owned memory is "
        "installation-global and has no workspace membership selector.\n\n"
        "Args:\n"
        "    query: a natural-language question.\n"
        "    since: optional inclusive lower bound, ISO date (YYYY-MM-DD).\n"
        "    until: optional inclusive upper bound, ISO date (YYYY-MM-DD).\n"
        "    max_results: cap on returned items (default 20).\n"
        "    order: 'desc' (newest first, default) or 'asc' (oldest first).\n"
        "    include_candidates: include candidate memories (default True). "
        "False hard-filters candidates from the final stream.\n"
        "    include_dormant: dormant current memories are included by "
        "default; pass False to exclude them.\n"
        "    as_of: ISO-8601 timestamp — reconstruct the stream as believed at "
        "that time (each thread shown at the version current then).\n\n"
        "Honest degradation: corpus items without a stamped `corpus_date` are "
        "absent, so the stream can be memory-only until a complete refresh.\n"
    )
    return _tool


def _make_history_recall_tool():
    """Build the `recall_history` tool: a fixed recency browse.

    Returns the most-recently-modified items across corpus + written + imported
    memory, newest first. No query or embedding; only candidate/dormant
    visibility switches. Derived (shelf-class)
    memory is excluded. Non-mutating: does not bump recall_count on any record.

    Complements recall_timeline (topic bi-temporal evolution, ordered by
    valid_at) and recall_memory (semantic relevance) with the RECENCY axis.
    Against a freshly-built index the result is memory-only; corpus items fill
    in once corpus_date is stamped (schema-v10+ refresh).
    """
    tool_name = 'recall_history'

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        include_candidates: bool = True,
        include_dormant: bool = True,
        ctx: Context | None = None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log
        from daecore.server.formatting import format_history_results

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        # No result cache: reads the mutable canonical memory store
        # directly. A remember() between two calls would otherwise serve a
        # stale hit. Mirrors recall_timeline and recall_memory on this point.
        _s._profile_recall('cache_miss')
        t = time.perf_counter()
        # Containment resolves from THIS request's cwd, never the shared
        # active pointer another concurrent session may have set.
        retrieval_status: dict[str, object] = {}
        results = _s._search_history_merged(
            _s._HISTORY_MAX_RESULTS,
            include_candidates=include_candidates,
            include_dormant=include_dormant,
            request_cwd=request_cwd,
            telemetry_status=retrieval_status,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()

        parts = format_history_results(results)
        if parts:
            body = '\n'.join(parts)
        else:
            no_match_msg = 'No recent activity found (memory store empty or corpus undated).'
            metadata = empty_result_metadata(
                query='',
                corpus_size_in_zone=0,
                warmup=False,
            )
            body = f'{no_match_msg}\n\nmetadata: {json.dumps(metadata, sort_keys=True)}'

        corpus_selection, _local_ws, _foreign_floor = _s._resolve_scoping(
            _s._get_config(), None, cwd=request_cwd,
        )
        if corpus_selection.state == 'unresolved':
            body += (
                "\n\ncorpus_workspace_unresolved: no request workspace or "
                "active workspace could be resolved; the corpus channel was "
                "empty and the global memory channel remained enabled."
            )

        _s._profile_recall('format', (time.perf_counter() - t) * 1000)
        hits = len(results)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1, found=hits, retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1, found=hits, retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log.append_recall(
            tool=tool_name,
            query='',
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=False,
            max_results=_s._HISTORY_MAX_RESULTS,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=None,
            expansion=None,
            channel_status=_merged_channel_status(
                list(results or []),
                corpus_workspace_unresolved=(
                    corpus_selection.state == 'unresolved'
                ),
                retrieval_status=retrieval_status,
            ),
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_info = {
                "corpus_default": getattr(
                    getattr(_s._get_config(), 'cross_workspace', None),
                    'default', 'active',
                ),
                "memory_membership": "installation_global",
            }
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=[],
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name, body, hits, elapsed_ms, metrics=metrics, summary=summary,
            inspect_hint=True,
        )

    _tool.__name__ = tool_name
    _tool.__doc__ = (
        "Fixed recency browse: 'what was just worked on?'\n\n"
        "Returns the most-recently-MODIFIED items across corpus + written + "
        "imported memory, newest first (up to 25 items). No query or embedding.\n"
        "Pass `include_candidates=False` to hard-filter candidate memories.\n"
        "Dormant current memories are included by default; pass "
        "`include_dormant=False` to exclude them.\n\n"
        "Ordering signal:\n"
        "  - Memory records: ordered by updated_at (true wall-clock write time).\n"
        "  - Corpus docs: ordered by corpus_date (frontmatter/git-commit date).\n\n"
        "Derived (shelf-class) memory is excluded. Non-mutating: does not bump "
        "recall_count on any record.\n\n"
        "Complements recall_timeline (topic bi-temporal evolution ordered by "
        "valid_at) and recall_memory (semantic relevance) with the RECENCY axis.\n\n"
        "Honest degradation: corpus items appear only when `corpus_date` is "
        "stamped; otherwise the result can be memory-only."
    )
    return _tool


def _register_facet_recall_tools():
    """Register the fixed recall tools: facet-aware + timeline + history.

    The entire public recall surface is fixed here — no per-source
    `recall_<name>` tools are ever registered. Ingestion is unchanged; sources
    are still parsed, indexed, and facet-stamped; agents reach them through
    these tools.
    """
    # (tool_name, content_types, reconstitute) — content_types is the single
    # routing axis, matched by set-membership. recall_risks (set ∋ trap) is
    # the unified trap recall: a resolved error and a generalized lesson are
    # both risk evidence, and reconstitution of multi-chunk error entries is a
    # property of how the source was parsed
    # (only bullet-errors entries split into sibling chunks), so it runs for
    # recall_risks and is a no-op on hits without siblings.
    _tool_specs = [
        ('recall_decisions',   ['decision'], False),
        ('recall_constraints', ['constraint'], False),
        ('recall_mechanism',   ['mechanism'], False),
        ('recall_procedure',   ['procedure'], False),
        ('recall_risks',       ['trap'], True),
    ]
    for name, types_, reconstitute in _tool_specs:
        tool_fn = _make_facet_recall_tool(
            name, types_, reconstitute=reconstitute,
        )
        mcp.tool(name=name)(tool_fn)

    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())
    mcp.tool(name='recall_history')(_make_history_recall_tool())


# Register all fixed recall tools immediately on import. The parent module
# (mcp + config) is fully initialized before this module is imported.

_register_facet_recall_tools()
