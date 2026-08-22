"""The public relevance-recall surface: `recall`, `recall_timeline`,
`recall_history`.

One relevance front door. `recall` ranks eligible source projections and owned
memory in ONE fused pass over one shared relevance order, composes the result
through the retrieval-closed Composer, and returns one canonical packet.
`focus` selects presentation only. `recall_timeline` answers topic chronology
and `recall_history` answers recent continuity, because chronology and recency
are different operations rather than presentation modes.

Shared retrieval helpers are accessed via the parent module so
patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import json
import sys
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
        'reason': reason,
    }
    if reason == 'no_workspaces_absorbed':
        result['hint'] = 'No workspaces absorbed — run `daecore absorb <path>`, then `daecore refresh`.'
    return result


_CORPUS_EMBEDDER_DEGRADATION = 'corpus_embedder_unavailable'
_MEMORY_EMBEDDER_DEGRADATION = 'memory_embedder_unavailable'
_DENSE_POOL_TRUNCATED = 'dense_pool_truncated'
_RERANK_DEGRADED = 'rerank_degraded'


def _rerank_degradation_record():
    """The searcher's live rerank degradation, or None.

    None also covers the DESIGNED fusion-only posture (a profile with no
    rerank realization) — only a realization that should serve but failed
    marks the response. Never raises, for the same reason as the dense
    caveat.
    """
    import daecore.server as _s

    try:
        return getattr(_s._get_searcher(), 'rerank_degradation', None)
    except Exception:  # noqa: BLE001 — a caveat must never break a recall
        return None


def _dense_pool_degradation():
    """The searcher's dense-pool truncation record for THIS process, or None.

    A COMPLETENESS caveat, not a validity one, which is why it is reported
    separately from ``degradation_reason`` instead of becoming its value:
    the served rows are real and correctly ranked, only the pool the
    structural filters ran over was cut short of the requested depth.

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
    unavailable component. The reason is surfaced to the caller rather
    than swallowed; a silently lexical answer misrepresents its own quality.

    ``ModelStagingInProgress`` re-raises: it is not an outage — the bundle is
    downloading and will answer shortly — and the tool runtime maps exactly
    this exception to the structured retryable refusal (retry_after_sec).
    """
    import daecore.server as _s
    from daecore.inference.model.registry import ModelStagingInProgress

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
        'section_path': None,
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
    """Query-log projection for one corpus-channel disposition.

    `memory_id` is cleared to None. The composer publishes ONE uniform
    inspection reference under that name — `inspect_memory` accepts either
    kind — but in the query log `memory_id` means "this row came from the
    memory channel", and the reader classifies on it. Copying the composer's
    reference through would tag every corpus atom as memory, and the channel
    counts would then contradict `channel_status`, which makes the record
    invalid and silently discards the whole recall entry. None, not '', is
    what a corpus row has always carried here.
    """
    row = {**item, 'shown': shown, 'memory_id': None}
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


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


@mcp.tool()
@mcp_tool_guard('recall', breach_check=True)
def recall(
    query: str,
    focus: str = 'general',
    max_results: int = 20,
    as_of: str | None = None,
    ctx: Context | None = None,
) -> str:
    """Recall relevant evidence across source documents and owned memory.

    **Intent it answers:** what does this workspace already know that bears on
    this question? One relevance-ranked packet over eligible source
    projections and Daecore-owned memory, ranked together in one pass on one
    shared relevance order.

    **Does not write memory:** `recall` is retrieval-only. To record a durable
    insight for future sessions, call `remember(content)` instead.

    **Focus is presentation intent, not a filter.** It selects headings and
    cue emphasis; it never changes the query sent to retrieval, the
    candidates, the scores, the order, the delivered identities, or the
    evidence excerpts. The same query returns the same evidence under every
    focus.

    Dormant owned memory is always eligible — dormancy means outside the
    active working set, never erased or unsearchable — and surfacing it
    grants no lifecycle credit. Source projections and owned memory share one
    relevance pool and one returned-item cap; neither channel is owed a slot.

    Args:
        query: a natural-language question. State the real information need in
            task vocabulary; dense retrieval works best on question shapes.
        focus: presentation profile — one of `general` (default), `rationale`,
            `requirements`, `behavior`, `steps`, `failures`.
        max_results: cap on returned items (default 20). This is the item cap
            only; the packet's evidence budget is a separate internal bound.
        as_of: ISO-8601 timestamp for a bi-temporal read of owned-memory
            correction history. It does not reconstruct old source bytes; a
            source projection is eligible only when its current projection
            supports that time, and the packet carries a coverage caveat
            otherwise. Omit for current state.
    """
    import daecore.server as _s
    from daecore.observability import query_log
    from daecore.retrieval.context_composer import (
        DEFAULT_FOCUS,
        FOCUS_VALUES,
        compose_context_bundle,
        render_context_bundle,
        retrieve_memory_context,
        sealed_exclusion_note,
    )

    _s._check_mcp_rate_limit('recall', ctx)
    t0 = time.perf_counter()
    from daecore.time_utils import utc_now

    operation_now = utc_now()
    try:
        query = _s._clamp_query(query)
    except ValueError as e:
        return f"ERROR: {e}"
    resolved_focus = str(focus or DEFAULT_FOCUS).strip().lower()
    if resolved_focus not in FOCUS_VALUES:
        return (
            f"ERROR: focus must be one of {', '.join(sorted(FOCUS_VALUES))}"
        )
    # Compare the RESOLVED focus, not the raw argument. The routing report's
    # headline `focus_share` is built from this flag alone, and comparing raw
    # text gets it wrong in both directions: `"General"` and `" general "`
    # resolve to the default yet would read as declared intent, while a caller
    # who deliberately typed `"general"` would read as having declared none.
    focus_explicit = focus is not None and resolved_focus != DEFAULT_FOCUS
    max_results = _s._clamp_max_results(max_results, default=20)
    config = _s._get_config()
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    request_cwd = _s._extract_request_cwd(ctx)

    as_of_dt = None
    if as_of is not None:
        from daecore.memory.as_of import parse_as_of
        try:
            as_of_dt = parse_as_of(as_of)
        except ValueError as e:
            return f"ERROR: {e}"

    q, embedder_degradation = _embed_query_or_degrade(query)
    corpus_selection, _local_ws, _foreign_floor = _s._resolve_scoping(
        config, None, cwd=request_cwd,
    )
    corpus_results, memory_hits, memory_rank_metadata = _s._search_recall_channels(
        query,
        q,
        budget=max_results,
        dense_threshold=_s._MCP_DEFAULT_THRESHOLD,
        cwd=request_cwd,
    )
    # Capture before an as-of transform replaces the list subclass. Both are
    # candidate-pool disclosures, independent of which current rows survive a
    # historical projection: the expansion decision was made by the fused pass
    # that produced this pool, so reading it off the post-transform plain list
    # would report every as-of recall as having done no expansion.
    sealed_excluded_count = int(
        getattr(corpus_results, 'sealed_excluded_count', 0),
    )
    expansion_metadata = getattr(corpus_results, 'expansion_metadata', None)
    dense_truncation = _dense_pool_degradation()
    rerank_degraded = _rerank_degradation_record()
    from daecore.server.search import MEMORY_STORE_UNAVAILABLE
    if memory_hits is MEMORY_STORE_UNAVAILABLE:
        # The fused pass ranked memory rows but hydration could not open the
        # store — a store fault, not an empty projection. Re-trying the open
        # could succeed and relabel the outage `no_memory_index_rows`, an
        # actionable-looking claim that is false, so the channel is reported
        # unavailable for THIS call instead.
        memory_context = {
            'items': [],
            'ranking_pipeline': None,
            'score_kind': None,
            'degraded': True,
            'degradation_reason': 'memory_store_unavailable',
            'dropped': [],
            'filtered_total': 1,
            'filtered_reasons': {
                'memory_store_unavailable': (
                    'the store could not be opened to hydrate ranked memory rows'
                ),
            },
        }
    else:
        # Two distinct faults, two distinct reasons: the store would not open,
        # or memory retrieval itself raised. Collapsing them sends the operator
        # to the wrong check. In both cases the exception text stays OUT of the
        # packet — a raw message carries paths, lock names, and driver detail,
        # and the body is agent-visible context, not a log.
        def _memory_unavailable(reason: str, detail: str, exc: Exception) -> dict:
            print(
                f'daecore: recall memory channel {reason} '
                f'({exc.__class__.__name__}: {exc}); the source channel served',
                file=sys.stderr,
            )
            return {
                'items': [],
                'ranking_pipeline': None,
                'score_kind': None,
                'degraded': True,
                'degradation_reason': reason,
                'dropped': [],
                'filtered_total': 1,
                'filtered_reasons': {reason: detail},
            }

        memory_context = None
        try:
            memory_store = _s._get_memory_store()
        except Exception as exc:  # noqa: BLE001 — corpus survives a broken store
            memory_context = _memory_unavailable(
                'memory_store_unavailable',
                'the store could not be opened; see the server log',
                exc,
            )
        if memory_context is None:
            try:
                memory_context = retrieve_memory_context(
                    memory_store,
                    query,
                    limit=max_results,
                    prefetched_hits=memory_hits,
                    prefetched=True,
                    now=operation_now,
                )
                for item in memory_context.get('items') or []:
                    item.update(
                        memory_rank_metadata.get(item.get('memory_id'), {}),
                    )
            except Exception as exc:  # noqa: BLE001 — the corpus still answers
                memory_context = _memory_unavailable(
                    'memory_context_unavailable',
                    'memory retrieval raised; see the server log',
                    exc,
                )
    if q is None and not memory_context.get('degraded'):
        # The embedder outage hit BOTH channels: the prefetched memory hits
        # were ranked by BM25 alone, and retrieve_memory_context (prefetched)
        # cannot see that the dense lane was absent. A packet claiming healthy
        # hybrid memory recall would stop the caller retrying after recovery.
        memory_context['degraded'] = True
        memory_context['degradation_reason'] = _MEMORY_EMBEDDER_DEGRADATION

    as_of_status = None
    if as_of_dt is not None:
        try:
            from daecore.memory.as_of import apply_as_of, resolve_history
            _as_of_store = _s._get_memory_store()
            corpus_results, _sub_c, _drop_c, _exp_c = apply_as_of(
                corpus_results,
                as_of_dt,
                _as_of_store,
                now=operation_now,
            )
            _hist_items, _sub_m, _drop_m, _exp_m = resolve_history(
                memory_context.get('items', []), query, as_of_dt, _as_of_store,
                limit=max_results,
                now=operation_now,
            )
            memory_context['items'] = _hist_items
            as_of_status = {
                'requested': as_of,
                'applied': True,
                'substituted': _sub_c + _sub_m,
                'dropped': _drop_c + _drop_m,
                'expanded': _exp_c + _exp_m,
                # Source projections are current bytes: an `as_of` read never
                # reconstructs retired source text, so corpus coverage at that
                # time is bounded by what the current projection supports.
                'source_coverage_caveat': (
                    'source projections are current-state only; retired source '
                    'bytes are never reconstructed'
                ),
            }
        except Exception:  # noqa: BLE001 — a historical view needs the store
            as_of_status = {
                'requested': as_of,
                'applied': False,
                'reason': 'memory_store_unavailable',
            }

    bundle = compose_context_bundle(
        query,
        corpus_results,
        memory_context,
        max_results=max_results,
        focus=resolved_focus,
        now=operation_now,
    )
    bundle['sealed_chunks_excluded'] = sealed_excluded_count
    if corpus_selection.state == 'unresolved':
        bundle['corpus_workspace_unresolved'] = True
    if dense_truncation is not None:
        bundle[_DENSE_POOL_TRUNCATED] = _dense_pool_status(dense_truncation)
    if rerank_degraded is not None:
        bundle[_RERANK_DEGRADED] = {
            'code': str(getattr(rerank_degraded, 'code', _RERANK_DEGRADED)),
            'reason': str(getattr(rerank_degraded, 'reason', '')),
        }
    if embedder_degradation is not None:
        bundle[_CORPUS_EMBEDDER_DEGRADATION] = True
    if as_of_status is not None:
        bundle['as_of'] = as_of_status

    delivered = list(bundle['items'])
    if delivered:
        body = render_context_bundle(bundle)
    else:
        metadata = empty_result_metadata(
            query=query,
            corpus_size_in_zone=len(corpus_results),
            warmup=False,
        )
        body = (
            'No relevant evidence was returned for this query.'
            '\n\nmetadata: ' + json.dumps(metadata, sort_keys=True)
        )
        if sealed_excluded_count:
            # The rendered packet carries this in its caveats; an empty reply
            # has no packet, and this is exactly where it changes the reading.
            body += '\n\n' + sealed_exclusion_note(sealed_excluded_count)
    if corpus_selection.state == 'unresolved':
        body += (
            "\n\ncorpus_workspace_unresolved: no request workspace or "
            "active workspace could be resolved, or the resolved "
            "workspace is disabled (`daecore enable <workspace>` "
            "restores it); the source channel was empty and the "
            "global memory channel remained enabled."
        )
    if embedder_degradation is not None:
        body += (
            '\n\ncorpus_embedder_unavailable: the query embedder could not '
            'run, so both channels were ranked lexically (BM25). The results '
            'shown are valid but semantic matches may be missing; retry after '
            'the embedder recovers.'
        )
    if memory_context.get('degraded'):
        body += (
            "\n\nmemory_channel_degraded: "
            f"{memory_context.get('degradation_reason')}."
        )
    if dense_truncation is not None:
        body += _dense_pool_note(dense_truncation)
    if rerank_degraded is not None:
        body += (
            f'\n\n{getattr(rerank_degraded, "message", _RERANK_DEGRADED)} '
            'The results shown are valid hybrid-fusion rankings.'
        )
    if as_of_status is not None:
        if as_of_status.get('applied'):
            body += (
                f"\n\n_as_of {as_of}: substituted {as_of_status['substituted']}, "
                f"dropped {as_of_status['dropped']}, expanded "
                f"{as_of_status['expanded']} (owned-memory versions current at "
                "that time; source projections remain current-state)._"
            )
        else:
            body += (
                f"\n\n_as_of {as_of}: could not be applied (memory store "
                "unavailable); showing current state._"
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    hits = len(delivered)
    delivered_ids = {
        str(item.get('memory_id') or '') for item in delivered
    }
    log_results = []
    for rank, item in enumerate(delivered, start=1):
        row = (
            _corpus_query_log_row(item, shown='delivered')
            if item.get('channel') == 'corpus'
            else _memory_query_log_row(
                item,
                pipeline=memory_context.get('ranking_pipeline'),
                degradation_reason=memory_context.get('degradation_reason'),
                shown='delivered',
            )
        )
        # The DELIVERED position, restamped here rather than carried from the
        # over-fetch pool: a rank the caller never saw is not a rank, and the
        # same restamping is what keeps lifecycle credit honest.
        row['rank'] = rank
        log_results.append(row)
        # A stitched unit is delivered as ONE atom, so its absorbed siblings
        # have no row of their own. Without this they reach the log through
        # neither `delivered` nor `omitted` and the corpus channel silently
        # undercounts: a chunk retrieval genuinely returned would be recorded
        # nowhere. `computed_only` is the honest disposition — the caller
        # received the text, not a row — and `drop_reason` says which.
        for fragment in item.get('fragments') or []:
            fragment_id = str(fragment.get('chunk_id') or '')
            if not fragment_id or fragment_id in delivered_ids:
                continue
            log_results.append({
                'chunk_id': fragment_id,
                'memory_id': None,
                'source': item.get('source') or 'corpus',
                'source_path': item.get('source_path') or '',
                'shown': 'computed_only',
                'drop_reason': 'stitched_into_sibling',
            })
    for reference in bundle.get('omitted') or []:
        identity = str(reference.get('memory_id') or reference.get('chunk_id') or '')
        if not identity or identity in delivered_ids:
            continue
        log_results.append({
            'chunk_id': identity,
            'memory_id': identity if reference.get('channel') == 'generated_memory' else None,
            'source': reference.get('channel') or 'corpus',
            'shown': 'computed_only',
            'drop_reason': str(reference.get('reason') or 'not_delivered'),
        })
    for drop in memory_context.get('dropped') or []:
        if not isinstance(drop, dict):
            continue
        identity = str(drop.get('memory_id') or '')
        if not identity or identity in delivered_ids:
            continue
        log_results.append(_memory_query_log_row(
            drop,
            pipeline=memory_context.get('ranking_pipeline'),
            degradation_reason=memory_context.get('degradation_reason'),
            shown='computed_only',
            drop_reason=str(drop.get('drop_reason') or 'not_delivered'),
        ))
    corpus_status_reason = (
        'corpus_workspace_unresolved'
        if corpus_selection.state == 'unresolved'
        else embedder_degradation
    )
    memory_delivered = sum(
        1 for item in delivered if item.get('channel') == 'generated_memory'
    )
    query_log.append_recall(
        tool='recall',
        query=query,
        results=log_results,
        duration_ms=elapsed_ms,
        max_results=max_results,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
        recall_focus=resolved_focus,
        focus_explicit=bool(focus_explicit),
        strict_role_inventory=dict(bundle.get('strict_role_inventory') or {}),
        inspection_hint_reasons=sorted(
            {str(hint['reason']) for hint in bundle.get('inspection_hints') or []}
        ),
        # The adaptive top-k decision this call actually made; the per-trigger
        # kill rules are adjudicated against it, so an unlogged expansion is an
        # expansion nobody can evaluate.
        expansion=expansion_metadata,
        channel_status={
            'corpus': {
                'attempted': True,
                'delivered_rows': hits - memory_delivered,
                'computed_only_rows': sum(
                    1 for row in log_results
                    if row.get('shown') == 'computed_only'
                    and not row.get('memory_id')
                ),
                'degraded': bool(corpus_status_reason),
                **(
                    {'degradation_reason': str(corpus_status_reason)}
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
                'attempted': True,
                'delivered_rows': memory_delivered,
                'computed_only_rows': sum(
                    1 for row in log_results
                    if row.get('shown') == 'computed_only' and row.get('memory_id')
                ),
                'degraded': bool(memory_context.get('degraded')),
                **(
                    {
                        'degradation_reason': str(
                            memory_context.get('degradation_reason')
                        )
                    }
                    if memory_context.get('degradation_reason')
                    else {}
                ),
            },
        },
    )
    try:
        from daecore.observability.event_log import append_mcp_event
        append_mcp_event(
            'read_audit',
            'info',
            tool='recall',
            records_read=hits,
            scores=[
                item.get('score') for item in delivered[:5]
                if item.get('score') is not None
            ],
            scope={
                'corpus_state': corpus_selection.state,
                'workspace_ids': list(corpus_selection.workspace_ids),
                'memory_membership': 'installation_global',
                'recall_focus': resolved_focus,
            },
            requester=agent_runtime or 'unknown',
            duration_ms=round(elapsed_ms, 1),
        )
    except Exception:  # noqa: BLE001 — audit must never break recall
        pass
    summary = _s._format_retrieval_summary(
        sources_searched=len(_s._configured_source_entries(config)),
        found=hits,
        retrieved=hits,
        retrieved_label=('context item', 'context items'),
    )
    metrics = _s._format_retrieval_metrics(
        sources_searched=len(_s._configured_source_entries(config)),
        found=hits,
        retrieved=hits,
        retrieved_label=('context item', 'context items'),
    )
    response = _s._wrap_with_banner(
        'recall',
        body,
        hits,
        elapsed_ms,
        count_label=('context item', 'context items'),
        metrics=metrics,
        summary=summary,
    )
    # A receipt is minted against the EXACT text the caller receives, so it is
    # the last thing built. An as-of read is excluded: credit belongs to
    # current-state delivery, and a historical projection is a different
    # claim about the record than the one its lifecycle tracks.
    return _attach_delivery_receipt(
        response,
        tool='recall',
        bundle=bundle,
        ctx=ctx,
        requester=agent_runtime,
        retrieval_identity=memory_context.get('ranking_pipeline'),
        eligible=bool(delivered) and as_of_dt is None,
    )


def _attach_delivery_receipt(
    response: str,
    *,
    tool: str,
    bundle,
    ctx,
    requester: str | None,
    retrieval_identity: str | None,
    eligible: bool,
):
    """Mint and attach a delivery receipt for ``response``, if one is due.

    Fail-soft in every direction: an unattested episode, a missing key, a
    locked store, or a full outstanding set all mean the caller gets its
    evidence with no receipt attached. Nothing here can turn a successful
    recall into an error.

    Each refusal is recorded with its reason. A delivery that earns nothing
    because no receipt was ISSUED and one that earns nothing because no
    acknowledgement arrived look identical downstream otherwise, and they
    call for opposite fixes.
    """
    if not eligible:
        return response
    disposition = 'unavailable'
    try:
        import daecore.server as _s
        from daecore.server import delivery
        from daecore.server.attribution import relay_episode

        episode = relay_episode(ctx)
        if not episode:
            disposition = 'no_attested_episode'
            return response
        epoch = delivery.current_epoch(_s._get_memory_store())
        if epoch is None:
            disposition = 'no_epoch'
            return response
        issued = delivery.issue_receipt(
            bundle=bundle,
            body=response,
            episode=episode,
            requester=requester,
            retrieval_identity=retrieval_identity,
            epoch=epoch,
        )
        if not issued:
            disposition = 'refused'
            return response
        result = delivery.attach_receipt(response, issued['token'])
        # `attach_receipt` swallows its own failures and hands back the bare
        # body, so a refusal to construct the result is silent here. Reporting
        # `issued` on that path would send an operator to the acknowledgement
        # relay when the token never reached the wire at all — the exact
        # confusion the per-disposition record exists to prevent.
        disposition = 'issued' if result is not response else 'attach_failed'
        return result
    except Exception:  # noqa: BLE001 — a receipt must never cost the response
        disposition = 'error'
        return response
    finally:
        _record_receipt_disposition(
            tool=tool,
            disposition=disposition,
            delivered_rows=len(bundle.get('items') or []),
            requester=requester,
        )


def _record_receipt_disposition(
    *, tool: str, disposition: str, delivered_rows: int, requester: str | None,
) -> None:
    """Log why this delivery did or did not get a receipt. Never raises."""
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'delivery_receipt',
            'info' if disposition == 'issued' else 'warn',
            tool=tool,
            disposition=disposition,
            delivered_rows=int(delivered_rows),
            requester=requester or 'unknown',
        )
    except Exception:  # noqa: BLE001 — telemetry never breaks a response
        pass


def _make_timeline_recall_tool():
    """Build the `recall_timeline` tool: a unified date-ordered stream.

    Distinct from `recall` — it routes through `_search_timeline_merged`
    (date windowing + ordering over both surfaces) rather than relevance
    composition, and its signature carries `since`/`until`/`order`. Merges
    corpus `corpus_date` hits with memory records ordered on their
    bi-temporal axis (`valid_at`, falling back to `observed_at`/`created_at`).
    """
    tool_name = 'recall_timeline'
    label = 'Timeline'

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        since: str | None = None,
        until: str | None = None,
        max_results: int = 20,
        order: str = 'desc',
        as_of: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        from daecore.time_utils import utc_now

        operation_now = utc_now()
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

        # Do not add a result cache here. This stream reads the mutable memory
        # store, whose writes never bump the index-DB mtime any index-keyed
        # invalidation would watch: a `remember()` landing between two
        # identical queries would be served a stale hit that omits the new
        # record, defeating the pending-projection read-your-write guarantee.
        # A cache would also skip receipt issuance, and receipts are the only
        # automatic lifecycle-credit path.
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
            # Containment resolves from THIS request's cwd, never the shared
            # active pointer another concurrent session may have set.
            request_cwd=request_cwd,
            telemetry_status=retrieval_status,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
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
                now=operation_now,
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
            metadata = empty_result_metadata(
                query=query,
                corpus_size_in_zone=len(results),
                warmup=False,
            )
            body = (
                f'No dated {label.lower()} entries found for this query.'
                '\n\nmetadata: ' + json.dumps(metadata, sort_keys=True)
            )
        if as_of_note:
            body = body + as_of_note
        if corpus_selection.state == 'unresolved':
            body += (
                "\n\ncorpus_workspace_unresolved: no request workspace or "
                "active workspace could be resolved; the source channel was "
                "empty and the global memory channel remained enabled."
            )
        if corpus_degradation_reason is not None:
            body += (
                "\n\ncorpus_channel_degraded: "
                f"{corpus_degradation_reason}. The source channel ranked "
                "lexically (BM25) only; semantically-phrased matches that "
                "share no vocabulary with the query may be missing."
            )
            if timeline_foreign_floor is not None:
                body += (
                    " Cross-workspace rows were admitted WITHOUT their "
                    "dense-relevance floor (no dense scores existed to "
                    "measure them against)."
                )
        if dense_truncation is not None:
            body += _dense_pool_note(dense_truncation)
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
            query=query,
            results=results or [],
            duration_ms=elapsed_ms,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            expansion=retrieval_status.get('expansion'),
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
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=[
                    r.get("score") for r in (results or [])[:5]
                    if r.get("score") is not None
                ],
                scope={"memory_membership": "installation_global"},
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        response = _s._wrap_with_banner(
            tool_name, body, hits, elapsed_ms, metrics=metrics, summary=summary,
            inspect_hint=True,
        )
        # A timeline hit is a real delivery of an exact revision, so it earns
        # credit on the same terms recall does. The ordering axis is date
        # rather than relevance, which changes WHICH revisions reach the top
        # five — not whether reaching them counts as being delivered.
        return _attach_delivery_receipt(
            response,
            tool=tool_name,
            bundle={
                'query': query,
                'focus': None,
                'items': list(results or []),
            },
            ctx=ctx,
            requester=agent_runtime,
            retrieval_identity='generated_memory_timeline',
            eligible=bool(results) and as_of_dt is None,
        )

    _tool.__name__ = tool_name
    _tool.__doc__ = (
        "A unified, date-ordered stream for a query: source hits dated by each "
        "document's resolved `corpus_date`, merged with owned-memory records "
        "dated on their bi-temporal axis (`valid_at`, then `observed_at`, then "
        "`created_at`).\n\n"
        "Chronology is a different operation from relevance recall, which is "
        "why it is a separate tool rather than a `recall` focus. Returns only "
        "date-bearing items, optionally windowed to [since, until], sorted by "
        "date. Memory items carry a `generated_memory` provenance marker and "
        "`memory_id`; superseded memory records are included at their "
        "`valid_at` because a timeline is historical.\n\n"
        "Source content is request-workspace strict by default. Owned memory "
        "is installation-global and has no workspace membership selector.\n\n"
        "Args:\n"
        "    query: a natural-language question.\n"
        "    since: optional inclusive lower bound, ISO date (YYYY-MM-DD).\n"
        "    until: optional inclusive upper bound, ISO date (YYYY-MM-DD).\n"
        "    max_results: cap on returned items (default 20).\n"
        "    order: 'desc' (newest first, default) or 'asc' (oldest first).\n"
        "    as_of: ISO-8601 timestamp — reconstruct the stream as believed at "
        "that time (each owned-memory thread shown at the version current "
        "then; source projections remain current-state).\n\n"
        "Honest degradation: source items without a stamped `corpus_date` are "
        "absent, so the stream can be memory-only until a complete refresh.\n"
    )
    return _tool


def _make_history_recall_tool():
    """Build the `recall_history` tool: a fixed recency browse.

    Returns the most-recently-modified items across source documents and
    owned/imported memory, newest first. No query or embedding. Non-mutating:
    it records no delivery, query, or lifecycle credit.
    """
    tool_name = 'recall_history'

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        ctx: Context | None = None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log
        from daecore.server.formatting import format_history_results

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        # Do not add a result cache here either: this reads the mutable
        # canonical memory store directly, so no index-keyed invalidation can
        # see its writes.
        t = time.perf_counter()
        retrieval_status: dict[str, object] = {}
        results = _s._search_history_merged(
            _s._HISTORY_MAX_RESULTS,
            request_cwd=request_cwd,
            telemetry_status=retrieval_status,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()

        parts = format_history_results(results)
        if parts:
            body = '\n'.join(parts)
        else:
            metadata = empty_result_metadata(
                query='',
                corpus_size_in_zone=0,
                warmup=False,
            )
            body = (
                'No recent activity found (memory store empty or sources '
                'undated).\n\nmetadata: '
                + json.dumps(metadata, sort_keys=True)
            )

        corpus_selection, _local_ws, _foreign_floor = _s._resolve_scoping(
            _s._get_config(), None, cwd=request_cwd,
        )
        if corpus_selection.state == 'unresolved':
            body += (
                "\n\ncorpus_workspace_unresolved: no request workspace or "
                "active workspace could be resolved; the source channel was "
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
            max_results=_s._HISTORY_MAX_RESULTS,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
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
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=[],
                scope={"memory_membership": "installation_global"},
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
        "Returns the most-recently-MODIFIED items across source documents and "
        "owned/imported memory, newest first (up to 25 items). No query or "
        "embedding — recency is a different operation from relevance, which is "
        "why it is a separate tool rather than a `recall` focus.\n\n"
        "Ordering signal:\n"
        "  - Memory records: ordered by updated_at (true wall-clock write time).\n"
        "  - Source docs: ordered by corpus_date (frontmatter/git-commit date).\n\n"
        "Non-mutating: records no delivery, query, or lifecycle credit.\n\n"
        "Honest degradation: source items appear only when `corpus_date` is "
        "stamped; otherwise the result can be memory-only."
    )
    return _tool


def _register_recall_tools() -> None:
    """Register the fixed recall surface: timeline + history.

    `recall` registers itself through its own decorator above.
    """
    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())
    mcp.tool(name='recall_history')(_make_history_recall_tool())


# Register the fixed recall tools immediately on import. The parent module
# (mcp + config) is fully initialized before this module is imported.

_register_recall_tools()
