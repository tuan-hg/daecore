"""The public relevance-recall surface: `recall`, `timeline`,
`recent_context`.

One relevance front door. `recall` ranks eligible source projections and owned
memory in ONE fused pass over one shared relevance order, composes the result
through the retrieval-closed Composer, and returns one canonical packet.
`focus` selects presentation only. `timeline` answers topic chronology
and `recent_context` answers recent continuity, because chronology and recency
are different operations rather than presentation modes.

Shared retrieval helpers are accessed via the parent module so
patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import time

from mcp.server.mcpserver import Context

from daecore.server.application import mcp

# mcp is bound before tools is imported
from daecore.server.attribution import extract_agent_attribution, telemetry_client_id
from daecore.server.attribution import request_cwd as extract_request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.packets import (
    ActivityPacket,
    PendingToolResult,
    RecallPacket,
    TimelinePacket,
    activity_packet,
    recall_error_packet,
    recall_packet,
    timeline_packet,
)
from daecore.server.scoping import resolve_request_workspace, resolve_workspace_selection
from daecore.server.search.clamps import validate_query
from daecore.server.tool_runtime import mcp_tool_guard

# Codes a caller can act on by retrying (after restarting without a cursor,
# or once the busy reader frees up); validation and refusals are final.
_RETRYABLE_CODES = frozenset({'cursor_stale', 'retrieval_busy', 'activity_changed'})


def _recall_error(code: str, message: str, *, started: float, retryable: bool = False):
    """A typed error package with ``isError`` set."""
    elapsed = (time.perf_counter() - started) * 1000
    return PendingToolResult(recall_error_packet(code, message, retryable=retryable, duration_ms=elapsed))


def _invalid_request(message: str, *, started: float):
    """Local validation uses the same error package as execution failures."""
    return _recall_error('invalid_request', message, started=started)


def _mark_support(bundle: dict, *, workspaces, cwd) -> list[dict]:
    """Flag each returned memory whose cited support changed, is gone or
    probably moved, name each item's connections, and add the hint
    explaining them; ranking and excerpts stay as they are. Returns the notice
    saying the flags could not be read, if they could not."""
    import logging

    from daecore.retrieval.presentation import evidence_kind, evidence_reference
    from daecore.server.notices import tool_notice
    from daecore.server.search.links import LINKS_HINT, SUPPORT_HINT, reader_access, recall_support

    if not bundle['items']:
        return []
    try:
        access, _notices = reader_access(workspaces, cwd=cwd)
        searcher = get_context().searcher(allow_build=False)
        if searcher is None:
            return [tool_notice('link_support_unavailable')]
        flags, connections = recall_support(
            [evidence_reference(atom) for atom in bundle['items']], searcher=searcher,
            get_store=lambda: get_context().memory_store(prepare=False), access=access,
        )
    except Exception:  # noqa: BLE001 - the served evidence stands; the notice says what is missing
        logging.getLogger(__name__).exception('recall support flags could not be read')
        return [tool_notice('link_support_unavailable')]
    for atom in bundle['items']:
        reference = evidence_reference(atom)
        flag = flags.get(reference)
        if flag is not None:
            atom['presentation']['support'] = flag
        held = connections.get(reference)
        if held:
            # A passage's connections are its file's; the key says so.
            atom['presentation']['file_links' if evidence_kind(reference) == 'corpus' else 'links'] = held
    hints = ([LINKS_HINT] if connections else []) + ([SUPPORT_HINT.strip()] if flags else [])
    if hints:
        bundle['links_hint'] = ' '.join(hints)
    return []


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
    """A corpus occurrence has no canonical-memory ID in the query log."""
    row = {**item, 'shown': shown, 'memory_id': None}
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


@mcp.tool(structured_output=False)
@mcp_tool_guard('recall', breach_check=True, content_readiness=True)
def recall(
    query: str,
    focus: str | None = None,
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
    For dated topic history use `timeline`; for what changed recently
    use `recent_context`; for detail behind a known ID use `inspect`.

    Choose options only when the question needs them. A different focus does
    not find different evidence. An empty result is not proof of global absence
    and is not a reason by itself to search other projects. Dormant memory
    remains searchable; age and return-credit labels do not establish truth.

    Source excerpts are indexed snapshots, not live source reads. When currency
    or conflicting evidence matters, read the actual source with the host's file,
    browser or connector tools. Use `inspect(id)` only if more location or indexed
    context is needed; inspecting the same snapshot does not verify freshness.
    A `corp_` claim is corrected at its source, within existing task authority.
    If the source already changed, rely on its current content; sync indexes it
    automatically. If repair is blocked, report the conflict and blocker instead
    of relying on the disputed claim or claiming a correction succeeded.
    A memory whose cited evidence changed, is gone or probably moved carries
    a `support` flag; `links_hint` says how to check and repair it.

    Args:
        query: one short natural-language evidence question, such as "Why was
            this retry limit chosen?" Include a known condition when it matters;
            avoid speculative alternatives or a long list of related terms.
        focus: `general` when omitted, null, or blank. `decision`, `constraint`, `mechanism`,
            `procedure`, or `trap` adds a reading map and relevant facts.
            Strong labels use the classifier's contract thresholds; broad
            coverage uses its recall-leaning stamp. Coverage describes labels,
            not answer completeness. It never changes ranking or excerpts;
            do not repeat the same query under different focuses to get more.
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

    from daecore.observability import query_log
    from daecore.retrieval.context_composer import (
        DEFAULT_FOCUS,
        FOCUS_VALUES,
        compose_context_bundle,
    )

    t0 = time.perf_counter()
    from daecore.time_utils import utc_now

    operation_now = utc_now()
    try:
        query = validate_query(query)
    except ValueError as e:
        return _invalid_request(str(e), started=t0)
    if focus is not None and not isinstance(focus, str):
        return _invalid_request('focus must be a string or null', started=t0)
    # Omitted, null, empty and whitespace-only focus all mean the default;
    # any other text must name a known focus exactly.
    resolved_focus = (focus or '').strip().lower() or DEFAULT_FOCUS
    if resolved_focus not in FOCUS_VALUES:
        return _invalid_request(f"focus must be one of {', '.join(sorted(FOCUS_VALUES))}", started=t0)
    # Compare the RESOLVED focus, not the raw argument. The routing report's
    # headline `focus_share` is built from this flag alone, and comparing raw
    # text gets it wrong in both directions: `"General"` and `" general "`
    # resolve to the default yet would read as declared intent, while a caller
    # who deliberately typed `"general"` would read as having declared none.
    focus_explicit = resolved_focus != DEFAULT_FOCUS
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    request_cwd = extract_request_cwd(ctx)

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
        from daecore.memory.as_of import (
            HistoricalContextTooLarge,
            HistoricalContextUnavailable,
            resolve_selected_as_of,
        )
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
                lambda: get_context().memory_store(prepare=False), now=operation_now,
            )
            bundle = compose_context_bundle(
                query, selected,
                selection={**bundle['selection'], 'depth': len(selected), 'status': 'historical',
                           'estimated_precision': None, 'calibration_id': None},
                memory_context={**(execution.memory_context or {}), 'pending': []},
                focus=resolved_focus,
            )
            bundle['historical_gaps'] = outside
            # Count omitted selection slots, not provenance gaps: a coalesced
            # slot can retain a healthy version while disclosing another
            # unreadable contributor in `historical_gaps`.
            as_of_status = {'requested': as_of, 'applied': True, 'substituted': len(selected),
                            'omitted': len(execution.selected_items) - len(selected),
                            'out_of_period': sum(item['reason'] == 'out_of_period' for item in outside)}
        except (MemoryQueryChanged, ReadPoolUnavailable, HistoricalContextTooLarge, HistoricalContextUnavailable,
                CompositionBudgetExceeded,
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

    corpus_selection = execution.corpus_selection
    corpus_results = execution.corpus_results or []
    memory_context = execution.memory_context or {}
    response_channels = execution.response.channels or {}

    from daecore.retrieval.context_composer import CompositionBudgetExceeded

    # Change awareness describes the present, so a question about an earlier
    # state carries no flags, even when its history could not be served.
    support_notices = _mark_support(bundle, workspaces=workspaces, cwd=request_cwd) if as_of_dt is None else []
    try:
        packet = recall_packet(
            response=execution.response, bundle=bundle, as_of_status=as_of_status,
            index_building=not bundle['items'] and get_context().index_build_in_progress(),
            duration_ms=(time.perf_counter() - t0) * 1000, notices=support_notices,
        )
    except CompositionBudgetExceeded:
        return _recall_error('composition_failed', 'Required recall notices exceed the response budget.', started=t0)

    delivered = list(bundle['items'])
    hits = len(delivered)
    from daecore.retrieval.presentation import evidence_reference

    delivered_ids = {evidence_reference(item) for item in delivered}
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
    elapsed_ms = (time.perf_counter() - t0) * 1000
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
        strict_role_inventory={role: len(ranks) for role, ranks in bundle['focus_map'].items() if role != 'corrected'},
        inspection_hint_reasons=(['correction_lineage'] if bundle['focus_map'].get('corrected') else []),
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
    from daecore.observability.rolling import record_recall
    from daecore.server.return_credit import prepare_return

    packet['duration_ms'] = round(elapsed_ms, 1)
    try:
        record_recall(state=packet['outcome'], selection=str(bundle['selection']['status']),
                      depth=hits, duration_ms=elapsed_ms, stages={
                          name: value for name, value in (execution.stages or {}).items()
                          if name.endswith('_ms')})
    except Exception:  # noqa: BLE001 - a counter never breaks recall
        pass
    request_context = getattr(ctx, 'request_context', None)
    result = PendingToolResult(packet)
    prepare_return(
        result, bundle=bundle,
        request=getattr(request_context, 'request', None),
        request_id=getattr(request_context, 'request_id', None),
        requester=agent_runtime,
        retrieval_identity=(execution.response.ranking or {}).get('identity'),
        eligible=(bool(delivered) and as_of_dt is None
                  and bundle['selection']['status'] == 'confident'),
    )
    return result


def _make_timeline_recall_tool():
    """Build dated word pagination independently of relevance recall."""
    @mcp_tool_guard('timeline', breach_check=True, content_readiness=True)
    def _tool(
        query: str,
        from_date: str | None = None,
        to_date: str | None = None,
        direction: str = 'oldest_first',
        match: str = 'all',
        cursor: str | None = None,
        workspaces: str | list[str] = 'current',
        ctx: Context | None = None,
    ) -> TimelinePacket:
        import dataclasses

        from daecore.memory.native_import import consent_state
        from daecore.server.scoping import _load_registry_or_none
        from daecore.server.search.timeline import PageError, timeline_page

        started = time.perf_counter()

        def failed(code: str, message: str):
            return PendingToolResult(timeline_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                               code=code, error=message, retryable=code in _RETRYABLE_CODES))

        try:
            cwd = extract_request_cwd(ctx)
            selection = resolve_workspace_selection(workspaces, cwd=cwd)

            def policy_snapshot():
                registry = _load_registry_or_none()
                if registry is None:
                    raise PageError('timeline_unavailable', 'the workspace registry could not be read')
                if resolve_workspace_selection(workspaces, cwd=cwd) != selection:
                    raise PageError('cursor_stale', 'workspace access changed; restart without a cursor')
                return {'registry': dataclasses.asdict(registry), 'consent': consent_state()}

            store = get_context().memory_store(prepare=False)
            page = timeline_page(
                query, searcher=get_context().searcher(allow_build=False), memory_backend=store.backend if store else None,
                selection=selection, policy_snapshot=policy_snapshot, from_date=from_date,
                to_date=to_date, direction=direction, match=match, cursor=cursor,
            )
        except PageError as exc:
            return failed(exc.code, str(exc))
        except ValueError as exc:
            return failed('invalid_request', str(exc))
        except Exception:
            # Do not mislabel unavailable/corrupt storage as an empty timeline
            # or as a transient cursor race. Doctor owns storage diagnostics.
            return failed('timeline_unavailable', 'timeline storage could not be read; run daecore doctor')
        try:
            from daecore.observability.event_log import append_mcp_event

            append_mcp_event('read_audit', 'info', tool='timeline',
                             records_read=len(page['items']),
                             duration_ms=round((time.perf_counter() - started) * 1000, 1))
        except Exception:  # telemetry cannot break a successful read
            pass
        # Chronological delivery has no relevance probability or memory credit.
        return PendingToolResult(timeline_packet(page, duration_ms=(time.perf_counter() - started) * 1000))

    _tool.__name__ = 'timeline'
    _tool.__doc__ = """Trace when a topic appeared or changed in documents and memory.

    Use when dates and sequence answer the question. For the most relevant
    explanation use recall; for recent changes without a topic use recent_context.
    Words are matched exactly, ignoring case and accents, not by model
    similarity. Metadata dates determine the order. Each result
    declares its time_basis and time_precision; a date mentioned in prose need
    not be the timeline_at date used for ordering. Retained revisions include
    validity bounds.

    Args:
        query: a few distinctive topic words, such as "retry limit".
            At most 32 distinct words are accepted.
        from_date: optional inclusive YYYY-MM-DD lower date bound.
        to_date: optional inclusive YYYY-MM-DD upper date bound. Omit either
            bound when the question does not require it.
        direction: oldest_first by default for the sequence of events;
            newest_first when the latest matching entries matter first.
        match: `all` by default, every query word somewhere in the entry;
            `phrase` for those words in that order, which is the sharpest
            and the right choice for a name or a quoted term; `any` for one
            word or more, which widens a search that found too little and
            adds noise when a common word is in the query.
        cursor: returned continuation for the next page of up to 20 entries.
            Omit initially; keep all other arguments unchanged when continuing.
            A short or empty page may still have a cursor, so continue rather
            than reading one as the end. Continue only if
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
    def _tool(cursor: str | None = None, ctx: Context | None = None) -> ActivityPacket:
        import dataclasses

        from daecore.memory.native_import import consent_state
        from daecore.server.scoping import CorpusWorkspaceSelection, _load_registry_or_none
        from daecore.server.search.pagination import PageError
        from daecore.server.search.recent_context import ActivityChanged, recent_context_snapshot
        from daecore.storage import EmbedderMismatchError, SchemaMismatchError
        from daecore.storage.encrypted import DB_ERRORS, EncryptedDbUnavailable
        from daecore.storage.read_pool import ReadPoolUnavailable

        started = time.perf_counter()

        def failed(code: str, message: str):
            return PendingToolResult(activity_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                               code=code, error=message, retryable=code in _RETRYABLE_CODES))

        try:
            cwd = extract_request_cwd(ctx)
            scope = resolve_request_workspace(cwd)
            selection = (CorpusWorkspaceSelection.pinned(scope.workspace_id) if scope.resolved
                         else CorpusWorkspaceSelection.unresolved(scope.reason, scope.display_name))

            def policy_snapshot():
                if resolve_request_workspace(cwd) != scope:
                    raise ActivityChanged('workspace access changed; retry the request')
                registry = _load_registry_or_none()
                return {'registry': dataclasses.asdict(registry) if registry is not None else None,
                        'consent': consent_state()}

            store = get_context().memory_store(prepare=False)
            searcher = None
            if selection.workspace_ids:
                try:
                    searcher = get_context().searcher(allow_build=False)
                except (OSError, EncryptedDbUnavailable, SchemaMismatchError, EmbedderMismatchError, *DB_ERRORS):
                    # Current activity can still read canonical memory when
                    # the independently derived corpus index cannot be opened.
                    pass
            page = recent_context_snapshot(
                searcher=searcher,
                memory_backend=store.backend if store else None,
                selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
            )
        except PageError as exc:
            return failed(exc.code, str(exc))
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
        return PendingToolResult(activity_packet(page, duration_ms=(time.perf_counter() - started) * 1000))

    _tool.__name__ = 'recent_context'
    _tool.__doc__ = """See what changed recently when that is a real gap in the task.

    Returns up to 10 recent changes to current source documents and owned or
    imported memory, newest first. Use for a question such as "What changed
    since the last discussion?". Do not call routinely at session start or
    after every message.

    Sources come only from the request workspace; memory is installation-global.
    Each source document and each imported file appears once, on every page,
    however many passages or records it changed.
    Unchanged rebuilds and recall activity do not move older content here.
    Entries show the actual change instant, activity kind, a bounded excerpt,
    and an exact inspection reference. Deleted, retired, held, or disabled material
    is excluded. An unresolved workspace returns global memory with an explicit
    corpus_workspace_unresolved notice.

    Args:
        cursor: the continuation an earlier page returned, for the next 10
            older changes. Omit it first; continue only when the first page
            did not reach far enough back, since the dates it returned show
            how much ground it covered. A change to the sources, the memory
            activity or workspace access retires the continuation, and the
            answer says to start again without it.
            Unreadable positions advance the page with a notice. A short or
            empty page can still have a cursor; continue it to reach older changes.

    Use timeline to explore older dated material by keyword, recall for
    relevance, or inspect if an entry needs more detail. No model inference
    or memory write; this read earns no lifecycle credit.
    """
    return _tool


def _register_recall_tools() -> None:
    """Register the fixed recall surface: timeline + recent context.

    `recall` registers itself through its own decorator above.
    """
    mcp.tool(name='timeline', structured_output=False)(_make_timeline_recall_tool())
    mcp.tool(name='recent_context', structured_output=False)(_make_recent_context_tool())


# Register the fixed recall tools immediately on import. The parent module
# (mcp + config) is fully initialized before this module is imported.

_register_recall_tools()
