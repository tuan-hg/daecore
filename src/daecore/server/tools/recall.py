"""The public relevance-recall surface: `recall`, `recall_timeline`,
`recent_context`.

One relevance front door. `recall` ranks eligible source projections and owned
memory in ONE fused pass over one shared relevance order, composes the result
through the retrieval-closed Composer, and returns one canonical packet.
`focus` selects presentation only. `recall_timeline` answers topic chronology
and `recent_context` answers recent continuity, because chronology and recency
are different operations rather than presentation modes.

Shared retrieval helpers are accessed via the parent module so
patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import json
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.attribution import telemetry_client_id
from daecore.server.packets import (
    ActivityPacket,
    RecallPacket,
    TimelinePacket,
    activity_packet,
    chronology_result,
    recall_error_packet,
    recall_packet,
    timeline_packet,
    tool_result,
)
from daecore.server.search.degradation import (
    CORPUS_EMBEDDER_UNAVAILABLE as _CORPUS_EMBEDDER_DEGRADATION,
)
from daecore.server.search.degradation import (
    RERANK_DEGRADED as _RERANK_DEGRADED,
)
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.workspace.registry import load_registry  # module-level so tests can patch it

# Codes a caller can act on by retrying (after restarting without a cursor,
# or once the busy reader frees up); validation and refusals are final.
_RETRYABLE_CODES = frozenset({'cursor_stale', 'retrieval_busy', 'activity_changed'})


def _recall_error(code: str, message: str, *, started: float, retryable: bool = False, text: str | None = None):
    """An error result: unchanged readable text, ``isError`` set, a schema-valid packet."""
    elapsed = (time.perf_counter() - started) * 1000
    return tool_result(f'ERROR: {code}: {message}' if text is None else text,
                       recall_error_packet(code, message, retryable=retryable, duration_ms=elapsed))


def _invalid_request(message: str, *, started: float):
    """Local argument validation keeps its bare ``ERROR: message`` text."""
    return _recall_error('invalid_request', message, started=started, text=f'ERROR: {message}')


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


@mcp.tool()
@mcp_tool_guard('recall', breach_check=True, content_readiness=True)
def recall(
    query: str,
    focus: str = 'general',
    workspaces: str | list[str] = 'current',
    as_of: str | None = None,
    ctx: Context | None = None,
) -> RecallPacket:
    """Find prior evidence that could affect a question arising during the work.

    Use for relevant decisions, constraints, mechanisms, procedures, or lessons,
    including a new problem midway through a task. Ask before requesting that
    the user reconstruct a past decision. Reuse evidence already available;
    skip trivial tasks and follow-ups it already answers.

    Results rank eligible source documents and memory together. Nothing is
    remembered by this read; use `remember` for a settled reusable insight.
    For dated topic history use `recall_timeline`; for what changed recently
    use `recent_context`; for detail behind a known ID use `inspect_memory`.

    Choose options only when the question needs them. A different focus does
    not find different evidence. An empty result is not proof of global absence
    and is not a reason by itself to search other projects. Dormant memory
    remains searchable; age and return-credit labels do not establish truth.

    Args:
        query: one short natural-language evidence question, such as "Why was
            this retry limit chosen?" Include a known condition when it matters;
            avoid speculative alternatives or a long list of related terms.
        focus: `general` by default. `decision`, `constraint`, `mechanism`,
            `procedure`, or `trap` changes headings and cues only, never
            eligibility, ranking, identities, or excerpts. Do not retry the
            same query under different focuses to seek more evidence.
        workspaces: `current`, `all`, or a nonempty list of exact public workspace names.
            Keep `current` unless the task gives a reason to broaden source
            scope; prefer named projects when known. Corpus scope never filters
            installation-global memory. An unresolved
            current workspace returns global memory with a notice; invalid named
            workspaces fail explicitly.
        as_of: optional ISO-8601 time for a question about an earlier state.
            Resolves retained history of the evidence selected by today's
            search; it does not rerun search over a past corpus or reconstruct
            old source bytes. Unsupported periods are disclosed as gaps.
            Omit for current evidence; use the timeline for dated browsing.
    """
    import daecore.server as _s
    from daecore.observability import query_log
    from daecore.retrieval.context_composer import (
        DEFAULT_FOCUS,
        FOCUS_VALUES,
        compose_context_bundle,
        render_context_bundle,
    )

    t0 = time.perf_counter()
    from daecore.time_utils import utc_now

    operation_now = utc_now()
    try:
        query = _s._clamp_query(query)
    except ValueError as e:
        return _invalid_request(str(e), started=t0)
    resolved_focus = str(focus or DEFAULT_FOCUS).strip().lower()
    if resolved_focus not in FOCUS_VALUES:
        return _invalid_request(f"focus must be one of {', '.join(sorted(FOCUS_VALUES))}", started=t0)
    # Compare the RESOLVED focus, not the raw argument. The routing report's
    # headline `focus_share` is built from this flag alone, and comparing raw
    # text gets it wrong in both directions: `"General"` and `" general "`
    # resolve to the default yet would read as declared intent, while a caller
    # who deliberately typed `"general"` would read as having declared none.
    focus_explicit = focus is not None and resolved_focus != DEFAULT_FOCUS
    config = _s._get_config()
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    request_cwd = _s._extract_request_cwd(ctx)

    as_of_dt = None
    if as_of is not None:
        from daecore.memory.as_of import parse_as_of
        try:
            as_of_dt = parse_as_of(as_of)
        except ValueError as e:
            return _invalid_request(str(e), started=t0)

    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.search.service import execute_search

    try:
        request = RetrievalRequest.search(query, workspaces=workspaces, focus=resolved_focus, cwd=request_cwd)
    except ValueError as e:
        return _invalid_request(str(e), started=t0)
    execution = execute_search(request, focus=resolved_focus)
    if not execution.response.ok:
        return _recall_error(str(execution.response.code), str(execution.response.error), started=t0,
                             retryable=bool(execution.response.retryable))
    query = execution.query or query
    operation_now = execution.operation_now or operation_now
    bundle = execution.bundle
    if bundle is None:
        raise RuntimeError('recall execution produced no composed packet')
    as_of_status = None
    if as_of_dt is not None:
        from daecore.memory.as_of import HistoricalContextTooLarge, resolve_selected_as_of
        from daecore.memory.backend_errors import (
            MemoryQueryChanged,
            MemoryStoreIntegrityError,
            MemoryStoreReadError,
        )
        from daecore.memory.store import StoreNotProvisionedError
        from daecore.retrieval.context_composer import CompositionBudgetExceeded
        from daecore.storage.encrypted import DB_ERRORS, EncryptedDbUnavailable
        from daecore.storage.read_pool import ReadPoolUnavailable

        try:
            selected, outside = resolve_selected_as_of(
                execution.selected_items, as_of_dt,
                lambda: _s._get_memory_store(prepare=False), now=operation_now,
            )
            bundle = compose_context_bundle(
                query, selected,
                selection={**bundle['selection'], 'depth': len(selected), 'status': 'historical',
                           'estimated_precision': None, 'calibration_id': None},
                memory_context={**(execution.memory_context or {}), 'pending': []},
                focus=resolved_focus, now=operation_now,
            )
            bundle['historical_gaps'] = outside
            as_of_status = {'requested': as_of, 'applied': True, 'substituted': len(selected),
                            'out_of_period': sum(item['reason'] == 'out_of_period' for item in outside)}
        except (MemoryQueryChanged, ReadPoolUnavailable, HistoricalContextTooLarge, CompositionBudgetExceeded,
                MemoryStoreIntegrityError, MemoryStoreReadError, StoreNotProvisionedError,
                EncryptedDbUnavailable, OSError, *DB_ERRORS) as exc:
            if isinstance(exc, MemoryQueryChanged):
                # The earlier current selection may now include erased or retired
                # evidence. Re-read current state before serving a history fallback.
                execution = execute_search(request, focus=resolved_focus)
                if not execution.response.ok:
                    return _recall_error(str(execution.response.code), str(execution.response.error), started=t0,
                                         retryable=bool(execution.response.retryable))
                bundle = execution.bundle
                if bundle is None:
                    raise RuntimeError('current recall retry produced no composed packet') from exc
                reason = 'historical_changed'
            elif isinstance(exc, ReadPoolUnavailable):
                reason = 'historical_busy'
            elif isinstance(exc, HistoricalContextTooLarge | CompositionBudgetExceeded):
                reason = 'historical_too_large'
            else:
                reason = 'historical_unavailable'
            as_of_status = {'requested': as_of, 'applied': False, 'reason': reason}

    operation_now = execution.operation_now or operation_now
    corpus_selection = execution.corpus_selection
    corpus_results = execution.corpus_results or []
    memory_context = execution.memory_context or {}
    sealed_excluded_count = execution.sealed_excluded_count
    rerank_degraded = execution.rerank_degradation
    embedder_degradation = execution.embedder_degradation
    response_channels = execution.response.channels or {}
    bundle['sealed_chunks_excluded'] = sealed_excluded_count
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
    body = render_context_bundle(bundle)
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

    for notice in execution.response.notices:
        if notice['code'] in {CORPUS_UNRESOLVED_CODE, 'calibration_rejected'}:
            body += '\n\n' + notice['message']
    if not delivered:
        metadata = empty_result_metadata(
            query=query, corpus_size_in_zone=len(corpus_results), warmup=False,
        )
        body += '\n\nmetadata: ' + json.dumps(metadata, sort_keys=True)
    if embedder_degradation is not None:
        body += (
            f'\n\n{embedder_degradation}: the query embedder could not '
            'run, so available evidence was ranked lexically (BM25). The results '
            'shown are valid but semantic matches may be missing; retry after '
            'the embedder recovers.'
        )
    if memory_context.get('degraded'):
        body += (
            "\n\nmemory_channel_degraded: "
            f"{memory_context.get('degradation_reason')}."
        )
    if rerank_degraded is not None:
        body += (
            f'\n\n{getattr(rerank_degraded, "message", _RERANK_DEGRADED)} '
            'The results shown are valid hybrid-fusion rankings.'
        )
    if as_of_status is not None:
        if as_of_status['applied']:
            body += (f"\n\nAs of {as_of}: {as_of_status['substituted']} selected slots resolved; "
                     f"{as_of_status['out_of_period']} outside the period. "
                     'Order is inherited from current relevance; historical items earn no lifecycle credit.')
        else:
            body += (f"\n\nHistorical context unavailable ({as_of_status['reason']}); showing current evidence. "
                     'This request earns no lifecycle credit.')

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
        # The returned position, restamped here rather than carried from the
        # over-fetch pool: a rank the caller never saw is not a rank, and the
        # same restamping is what keeps lifecycle credit honest.
        row['rank'] = rank
        log_results.append(row)
    accounted = set(delivered_ids)
    for channel, candidates in (('corpus', corpus_results), ('memory', memory_context.get('items') or [])):
        for item in candidates:
            identity = str(item.get('memory_id') or item.get('chunk_id') or '')
            if not identity or identity in accounted:
                continue
            accounted.add(identity)
            if channel == 'corpus':
                row = _corpus_query_log_row(item, shown='computed_only', drop_reason='outside_returned_prefix')
            else:
                row = _memory_query_log_row(
                    item, pipeline=memory_context.get('ranking_pipeline'),
                    degradation_reason=memory_context.get('degradation_reason'),
                    shown='computed_only', drop_reason='outside_returned_prefix',
                )
            row.pop('rank', None)
            log_results.append(row)
    for drop in memory_context.get('dropped') or []:
        if not isinstance(drop, dict):
            continue
        identity = str(drop.get('memory_id') or '')
        if not identity or identity in accounted:
            continue
        accounted.add(identity)
        log_results.append(_memory_query_log_row(
            drop,
            pipeline=memory_context.get('ranking_pipeline'),
            degradation_reason=memory_context.get('degradation_reason'),
            shown='computed_only',
            drop_reason=str(drop.get('drop_reason') or 'not_delivered'),
        ))
    corpus_channel_state = response_channels.get('corpus') or {}
    memory_channel_state = response_channels.get('memory') or {}
    memory_delivered = sum(
        1 for item in delivered if item.get('channel') == 'generated_memory'
    )
    query_log.append_recall(
        tool='recall',
        query=query,
        results=log_results,
        duration_ms=elapsed_ms,
        max_results=len(bundle['items']),
        agent_runtime=agent_runtime,
        agent_session=agent_session,
        recall_focus=resolved_focus,
        focus_explicit=bool(focus_explicit),
        strict_role_inventory=dict(bundle.get('strict_role_inventory') or {}),
        inspection_hint_reasons=sorted(
            {str(hint['reason']) for hint in bundle.get('inspection_hints') or []}
        ),
        channel_status={
            'corpus': {
                'attempted': True,
                'delivered_rows': hits - memory_delivered,
                'computed_only_rows': sum(
                    1 for row in log_results
                    if row.get('shown') == 'computed_only'
                    and not row.get('memory_id')
                ),
                'degraded': bool(corpus_channel_state.get('degraded')),
                **(
                    {'degradation_reason': str(corpus_channel_state['reason'])}
                    if corpus_channel_state.get('reason')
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
                'degraded': bool(memory_channel_state.get('degraded')),
                **(
                    {
                        'degradation_reason': str(
                            memory_channel_state.get('reason')
                        )
                    }
                    if memory_channel_state.get('reason')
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
            client_id=telemetry_client_id(agent_runtime, agent_session),
            degraded=bool(memory_channel_state.get('degraded')),
            degradation_reason=(
                str(memory_channel_state.get('reason'))
                if memory_channel_state.get('reason') else None
            ),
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
    from daecore.observability.rolling import record_recall
    from daecore.server.return_credit import prepare_return

    packet = recall_packet(
        execution=execution, bundle=bundle, focus=resolved_focus, workspaces=workspaces,
        as_of_status=as_of_status, duration_ms=elapsed_ms, stages=execution.stages,
    )
    try:
        record_recall(state=packet['outcome'], selection=str(bundle['selection']['status']),
                      depth=hits, duration_ms=elapsed_ms, stages={
                          name: value for name, value in (execution.stages or {}).items()
                          if name.endswith('_ms')})
    except Exception:  # noqa: BLE001 - a counter never breaks recall
        pass
    request_context = getattr(ctx, 'request_context', None)
    response = prepare_return(
        response, bundle=bundle,
        request=getattr(request_context, 'request', None),
        request_id=getattr(request_context, 'request_id', None),
        requester=agent_runtime,
        retrieval_identity=(execution.response.ranking or {}).get('identity'),
        eligible=(bool(delivered) and as_of_dt is None
                  and bundle['selection']['status'] == 'confident'),
    )
    return tool_result(response, packet)



def _make_timeline_recall_tool():
    """Build chronological keyword pagination independently of relevance recall."""
    @mcp_tool_guard('recall_timeline', breach_check=True, content_readiness=True)
    def _tool(
        query: str,
        from_date: str | None = None,
        to_date: str | None = None,
        direction: str = 'oldest_first',
        cursor: str | None = None,
        workspaces: str | list[str] = 'current',
        ctx: Context | None = None,
    ) -> TimelinePacket:
        import dataclasses

        import daecore.server as server
        from daecore.memory.native_import import consent_state
        from daecore.server.scoping import _load_registry_or_none
        from daecore.server.search.timeline import TimelineError, timeline_page

        started = time.perf_counter()

        def failed(code: str, message: str):
            return chronology_result(timeline_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                               code=code, error=message, retryable=code in _RETRYABLE_CODES))

        try:
            cwd = server._extract_request_cwd(ctx)
            config = server._get_config()
            selection = server._resolve_workspace_ids(config, workspaces, cwd=cwd)

            def policy_snapshot():
                registry = _load_registry_or_none()
                if registry is None:
                    raise TimelineError('timeline_unavailable', 'the workspace registry could not be read')
                if server._resolve_workspace_ids(config, workspaces, cwd=cwd) != selection:
                    raise TimelineError('cursor_stale', 'workspace access changed; restart without a cursor')
                return {'registry': dataclasses.asdict(registry), 'consent': consent_state()}

            store = server._get_memory_store(prepare=False)
            page = timeline_page(
                query, searcher=server._get_searcher(allow_build=False), memory_backend=store.backend if store else None,
                selection=selection, policy_snapshot=policy_snapshot, from_date=from_date,
                to_date=to_date, direction=direction, cursor=cursor,
            )
        except TimelineError as exc:
            return failed(exc.code, str(exc))
        except ValueError as exc:
            return failed('invalid_request', str(exc))
        except Exception:
            # Do not mislabel unavailable/corrupt storage as an empty timeline
            # or as a transient cursor race. Doctor owns storage diagnostics.
            return failed('timeline_unavailable', 'timeline storage could not be read; run daecore doctor')
        try:
            from daecore.observability.event_log import append_mcp_event

            append_mcp_event('read_audit', 'info', tool='recall_timeline',
                             records_read=len(page['items']),
                             duration_ms=round((time.perf_counter() - started) * 1000, 1))
        except Exception:  # telemetry cannot break a successful read
            pass
        # Chronological delivery has no relevance probability or memory credit.
        return chronology_result(timeline_packet(page, duration_ms=(time.perf_counter() - started) * 1000), page['items'])

    _tool.__name__ = 'recall_timeline'
    _tool.__doc__ = """Trace when a topic appeared or changed in documents and memory.

    Use when dates and sequence answer the question. For the most relevant
    explanation use recall; for recent changes without a topic use recent_context.
    Matching uses any whole-word query keyword, ignoring case and accents,
    not model similarity. Metadata dates determine the order. Each result
    declares its time_basis and time_precision; a date mentioned in prose need
    not be the timeline_at date used for ordering. Retained revisions include
    validity bounds.

    Args:
        query: a few distinctive topic words, such as "retry limit". Any word
            can match, so a long natural-language question can add noise.
            At most 32 distinct keywords are accepted.
        from_date: optional inclusive YYYY-MM-DD lower date bound.
        to_date: optional inclusive YYYY-MM-DD upper date bound. Omit either
            bound when the question does not require it.
        direction: oldest_first by default for the sequence of events;
            newest_first when the latest matching entries matter first.
        cursor: returned continuation for the next page of up to 20 entries.
            Omit initially; keep all other arguments unchanged when continuing.
            A short or empty page may still have a cursor. Continue only if
            the question needs more; after cursor_stale restart without it.
        workspaces: current by default, all, or a nonempty list of exact enabled
            public workspace names. Broaden source scope only for a task-related
            reason. Owned and imported memory remains installation-global.

    Read-only. Chronological returns do not earn memory lifecycle credit.
    """
    return _tool


def _make_recent_context_tool():
    """Build a queryless view of current source and memory activity."""
    @mcp_tool_guard('recent_context', breach_check=True)
    def _tool(ctx: Context | None = None) -> ActivityPacket:
        import dataclasses

        import daecore.server as server
        from daecore.memory.native_import import consent_state
        from daecore.server.scoping import CorpusWorkspaceSelection, _load_registry_or_none
        from daecore.server.search.recent_context import ActivityChanged, recent_context_snapshot
        from daecore.storage import EmbedderMismatchError, SchemaMismatchError
        from daecore.storage.encrypted import DB_ERRORS, EncryptedDbUnavailable
        from daecore.storage.read_pool import ReadPoolUnavailable

        started = time.perf_counter()

        def failed(code: str, message: str):
            return chronology_result(activity_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                               code=code, error=message, retryable=code in _RETRYABLE_CODES))

        try:
            cwd = server._extract_request_cwd(ctx)
            scope = server._resolve_request_workspace(cwd)
            selection = (CorpusWorkspaceSelection.pinned(scope.workspace_id) if scope.resolved
                         else CorpusWorkspaceSelection.unresolved(scope.reason, scope.display_name))

            def policy_snapshot():
                if server._resolve_request_workspace(cwd) != scope:
                    raise ActivityChanged('workspace access changed; retry the request')
                registry = _load_registry_or_none()
                return {'registry': dataclasses.asdict(registry) if registry is not None else None,
                        'consent': consent_state()}

            store = server._get_memory_store(prepare=False)
            searcher = None
            if selection.workspace_ids:
                try:
                    searcher = server._get_searcher(allow_build=False)
                except (OSError, EncryptedDbUnavailable, SchemaMismatchError, EmbedderMismatchError, *DB_ERRORS):
                    # Current activity can still read canonical memory when
                    # the independently derived corpus index cannot be opened.
                    pass
            page = recent_context_snapshot(
                searcher=searcher,
                memory_backend=store.backend if store else None,
                selection=selection, policy_snapshot=policy_snapshot,
            )
        except ActivityChanged as exc:
            return failed('activity_changed', str(exc))
        except ReadPoolUnavailable as exc:
            return failed('retrieval_busy', str(exc))
        except Exception:
            return failed('activity_unavailable', 'recent activity could not be read; run daecore doctor')
        try:
            from daecore.observability.event_log import append_mcp_event

            append_mcp_event('read_audit', 'info', tool='recent_context',
                             records_read=len(page['items']),
                             duration_ms=round((time.perf_counter() - started) * 1000, 1))
        except Exception:  # telemetry cannot break a successful read
            pass
        return chronology_result(activity_packet(page, duration_ms=(time.perf_counter() - started) * 1000), page['items'])

    _tool.__name__ = 'recent_context'
    _tool.__doc__ = """See what changed recently when that is a real gap in the task.

    Takes no arguments. Returns up to 10 recent changes to current source
    documents and owned or imported memory, newest first. Use for a question
    such as "What changed since the last discussion?", while checking the
    returned dates: this is a bounded recent view, not a complete since-date
    history. Do not call routinely at session start or after every message.

    Sources come only from the request workspace; memory is installation-global.
    Each source change appears once even when it changes many passages.
    Unchanged rebuilds and recall activity do not move older content here.
    Entries show actual change time, activity kind, a bounded excerpt, and an
    exact inspection reference. Deleted, retired, held, or disabled material
    is excluded. An unresolved workspace returns global memory with an explicit
    corpus_workspace_unresolved notice.

    Use recall_timeline to explore older dated material by keyword, recall for
    relevance, or inspect_memory if an entry needs more detail. No model inference
    or memory write; this read earns no lifecycle credit.
    """
    return _tool


def _register_recall_tools() -> None:
    """Register the fixed recall surface: timeline + recent context.

    `recall` registers itself through its own decorator above.
    """
    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())
    mcp.tool(name='recent_context')(_make_recent_context_tool())


# Register the fixed recall tools immediately on import. The parent module
# (mcp + config) is fully initialized before this module is imported.

_register_recall_tools()
