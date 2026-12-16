"""Compact MCP health: current serving facts, not a second Doctor report."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import exception_text, read_posture
from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness
from daecore.memory.review_queues import ReviewQueue
from daecore.server._utils import _memory_health_block
from daecore.server.attribution import is_agent_host
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice
from daecore.server.packets import HealthPacket, PendingToolResult, envelope
from daecore.server.reads.pagination import PageError, decode_cursor, encode_cursor
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)
# The blocks a request adds to the service diagnosis: the two review queues and the operator's figures.
HealthBlock = Literal['citations', 'code_references', 'telemetry']
# The operator's figures, computed only when `telemetry` is asked for.
TELEMETRY = ('performance', 'faults', 'storage', 'capacity', 'index', 'recall_returns')
# Memories each review queue shows; the reply's `next` lists the whole queue.
QUEUE_SHOWN = 5


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


# The reply shows only what can change what its reader does next. A duration is in whole milliseconds and is
# left out when it rounds to 0 ms. A problem count appears only when it is nonzero, and a count that could not
# be read stays null. Totals, such as current memories, always appear, because a zero there is a diagnosis.
def _ms(value) -> int | None:
    return None if value is None else round(value)


def _percentiles(figures: dict) -> dict:
    return {key: ms for key in ('p50_ms', 'p95_ms') if (ms := _ms(figures.get(key)))}


def _nonzero(counts: dict, keys) -> dict:
    return {key: counts[key] for key in keys if key in counts and counts[key] != 0}


def _besides(counts: dict, usual) -> dict:
    """The counts other than the usual outcome, which the total already covers."""
    return {key: value for key, value in counts.items() if key not in usual}


def _queue_block(queue, path, *, offset):
    from daecore.memory.review_queues import citation_queue, code_reference_queue

    context = get_context()
    options = {'config': context.config(), 'offset': offset, 'limit': QUEUE_SHOWN}
    with context.inspection_store() as store:
        if queue == 'citations':
            page = citation_queue(store, path, **options)
            counts = page.counts
            block = {'needs_rechecking': counts['needs_rechecking'],
                     **_nonzero(counts, ('gone', 'changed', 'moved', 'unresolved', 'pending'))}
            if page.rows:
                block['recheck'] = [{**row['repair'], **{k: v for k, v in row.items()
                                                        if k not in ('id', 'repair', 'content')}} for row in page.rows]
            if more := page.total - offset - len(page.rows):
                block['recheck_more'] = more
        else:
            page = code_reference_queue(store, **options)
            counts = page.counts
            if counts['flagged_memories'] is None:
                raise ValueError('the project registry could not be read')
            block = {'flagged_memories': counts['flagged_memories'],
                     **_nonzero(counts, ('recently_missing', 'awaiting_check', 'inconclusive')),
                     **({} if counts['complete'] else {'complete': False}),
                     **{key: counts[key] for key in ('published_at',) if key in counts}}
            if page.rows:
                block['review'] = page.rows
    return page, block


def _names_coverage() -> dict:
    """References awaiting a check, and references the last check of some project was inconclusive for,
    from a pass over every memory; empty when there are none."""
    from daecore.memory.name_support import read_names_upkeep
    from daecore.time_utils import calendar, shown_epoch

    context = get_context()
    with context.inspection_store() as store:
        if store is None:
            return {}
        totals = read_names_upkeep(store, config=context.config())
    shown = _nonzero(totals, ('awaiting_check', 'inconclusive'))
    if shown and totals['published_at'] is not None:
        shown['published_at'] = shown_epoch(totals['published_at'], calendar())
    return shown


def _workspace_content(resolved_index_path, *, offer_cleanup: bool) -> tuple[dict, bool]:
    """Count returnable passages and file states under one serving selection and database snapshot."""
    from contextlib import closing

    from daecore.retrieval.selection import ChunkSelection
    from daecore.server.review_health import document_review
    from daecore.storage.index import connections, file_ledger
    from daecore.workspace.registry import load_registry_cached
    from daecore.workspace.scope import display_label

    content = {}
    try:
        registry = load_registry_cached()
        labels = {entry.workspace_id: display_label(entry, registry) for entry in registry.serving_workspaces()}
        selection = ChunkSelection.corpus() & ChunkSelection.workspaces(labels)
        with closing(connections.open_db_readonly(resolved_index_path, allow_wal=True, require_current_schema=True,
                                                  metadata_only=True)) as conn:
            conn.execute('BEGIN')
            content['corpus_chunks'] = selection.count(conn)
            states = file_ledger.file_state_counts(conn, labels)
            building = file_ledger.initial_indexing(conn, labels)
    except Exception:  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('workspace content could not be counted', exc_info=True)
        return content, False
    review = document_review.observe(get_context()) if labels and not read_posture.active() else None
    counts = (review or {}).get('flagged_files') or {}
    offers = document_review.cleanup_offers(review, labels) if review and offer_cleanup else set()
    file_states = ('out_of_date', 'not_indexed_yet', 'left_out')
    rows = []
    for ws, label in sorted(labels.items(), key=lambda item: item[1]):
        row = {'workspace': label, **_nonzero({state: (states[ws] or {}).get(state) for state in file_states},
                                              file_states)}
        if ws in offers:
            # The flagged count matters only beside the offer it supports.
            row.update(flagged_files=counts[ws], offer_cleanup=True)
        if len(row) > 1:
            rows.append(row)
    return {**content, **({'workspace_files': rows} if rows else {})}, building


def _breach_notice() -> dict | None:
    """Name a breach here, because every read refuses and agents are sent to this report."""
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home

    if not BreachWatcher(home()).current_state().active:
        return None
    return {'code': 'breach_active', 'message': 'An integrity check is refusing reads of memory and documents.',
            'action': 'Run daecore doctor.'}


@mcp_tool_guard('health')
def health(
    include: Annotated[Sequence[HealthBlock], Field(description=(
        'Blocks to add: `citations` to recheck and `code_references` gone missing, each with its counts, first '
        "five memories and a `next` that lists them all; `telemetry`, the operator's figures, including saved "
        'memories returned by recall in the last 30 days and sharing between agent apps. Sharing covers memories with a '
        'known saving app and a recall return to an agent app in those 30 days. Command-line use is excluded from '
        'sharing. '
        'Omit for the service diagnosis alone.'
    ))] = (),
    queue: Annotated[ReviewQueue | None, Field(
        description='List this whole queue in order, five memories per page. Omit include.')] = None,
    cursor: Annotated[str | None, Field(
        description='Use the cursor from next with the same queue. Omit to start again.')] = None,
    ctx: Context | None = None,
) -> HealthPacket:
    """Report whether Daecore can serve: memory and document search
    readiness, content counts, pending search updates, models and problems
    found. On request it adds the two review queues and the operator's
    figures. Read-only; no model runs.

    Use when retrieval is unexpectedly empty, incomplete, slow or refused, or
    a write could not confirm its outcome, and to find memories whose
    citations need rechecking or whose code references disappeared. A missing
    reference is evidence, not a verdict: dated reports and still-valid history
    often name code that later moved. It is not a routine check or a
    prerequisite for recall, and a healthy report does not prove that relevant
    evidence exists. Not for counting memory or passages by filters
    (`fetch_stats`); the operator's `daecore doctor` checks integrity.

    Effective use: after an empty or failed recall, read `readiness`,
    `memory_search` and `notices` before concluding that nothing relevant
    exists. Health diagnoses the service, not one write: to learn a lost
    write's result, repeat the identical call within the hour, which replays
    it; a code reference acknowledgment or its withdrawal runs again
    against current state instead. To work through
    `recheck`, read each memory's claim, unless you
    already reviewed it, and the cited source: correct a claim that no longer
    holds; otherwise call the named repair tool with the given tokens.
    These are indexed support judgments, within this reader's visibility.

    Reading the reply:
    - Only what can change your next step appears: a problem count only
      when not zero, totals always, null for a count that could not be
      read. Durations are whole milliseconds; one that rounds to 0 is left
      out.
    - `outcome` is `healthy`, `degraded`, or `unavailable` when neither
      memory nor the document index can serve; `notices` name each problem.
      It describes the service, not the review queues.
    - `readiness` says whether memory and the index can serve; `content`
      counts current memories and the passages recall can return;
      `memory_search` appears while search updates are pending, failed or
      held.
    - `content.workspace_files` lists a workspace only with out-of-date,
      not-indexed-yet or left-out files, or with `offer_cleanup` and its
      `flagged_files`: only then offer the management skill's document
      cleanup.
    - `models` gives each model's state and configured `routes` (provider,
      then realization), not a fresh inference test; `serving` names a
      route whose latest inference ran elsewhere. A model is `warming` until
      its recall route first serves. A `degraded` model may name its
      `failure` (when, and the route's last success), which only a later
      real inference on that route clears, or its `recovery`: phase, failed
      attempts and milliseconds until the next use retries.
      `semantic_retrieval` and `calibrated_reranking` appear, as false, only
      while recall lacks that complete result.
      After successful CUDA reranking, `models.reranker.scorer` shows
      `fused_cuda` for the faster operations or `original` for the original model graph.
    - `citations` counts current memory citations needing rechecking
      (`gone`, `changed`, probably `moved`, or `unresolved`: missing or
      hidden here, so check before removing; `pending` is not yet judged).
      `recheck` gives the first five memories holding them, owned first,
      then by worst flag, latest recall return and newest, each with the
      repair its worst citation needs as recall's `support` shows it.
    - `code_references` counts `flagged_memories` (owned memories whose
      written code names no check has found for 24 hours),
      `recently_missing` names (gone for less), and names `awaiting_check`
      or last `inconclusive`; `complete` appears, as false, until the first
      check publishes, and `published_at` dates the counts. `review` gives
      the first five flagged memories with how many names each is
      `missing` and `since` when; a notice explains the flag.
    - Saved items show the three recall return facts defined by `browse`; a
      memory with notes carries `annotations` counting them. Follow `next`
      to list a queue from its start. An unreadable queue is named in
      `notices`. During an integrity breach nothing is read but the breach.
    """
    if queue is not None or cursor is not None:
        try:
            if not queue or include:
                raise PageError('invalid_request', 'give a queue without include to read its pages',
                                field='include' if include else 'queue')
            token = decode_cursor(cursor, kind='health_queue', opaque_position=True)
            if token and (token['request'] != queue or type(token['after']) is not int or token['after'] < 0):
                raise PageError('invalid_cursor', 'use the cursor with the queue that issued it')
            return _report(frozenset((queue,)), listing=True, token=token)
        except PageError as exc:
            return PendingToolResult(envelope('health', outcome='refused', duration_ms=0, ok=False, code=exc.code,
                                              error=str(exc), field=exc.field, retryable=exc.code == 'cursor_stale'))
    blocks = frozenset(include)
    view = read_posture.current()
    if view is None:
        return _report(blocks, offer_cleanup=is_agent_host(ctx))
    # An update window builds each requested report once and serves it for the rest of the window.
    report = view.health_reports.get(blocks)
    if report is None:
        report = view.health_reports[blocks] = _report(blocks, offer_cleanup=False)
    return deepcopy(report)


def _report(blocks: frozenset[str], *, offer_cleanup=False, listing=False, token=None) -> PendingToolResult:
    """The service diagnosis, with the requested blocks. A queue page never claims a cleanup offer."""
    from daecore.server.scoping import memory_only_home

    telemetry = 'telemetry' in blocks
    notices = []
    packet = {
        **envelope('health', outcome='healthy', duration_ms=0),
        'readiness': {'memory': 'unavailable', 'index': 'unavailable'},
        'content': {'corpus_chunks': None, 'current_memories': None},
        'memory_search': {'pending_updates': None, 'failed_updates': None},
        'models': {},
    }
    profile = None
    # A breach refuses every read of memory and documents, so it is checked
    # first and nothing else is read while it lasts.
    reads_refused = _breach_notice()
    if reads_refused is not None:
        notices.append(reads_refused)
    else:
        profile = _service(packet, notices, offer_cleanup=offer_cleanup)
        _figures(packet, notices, profile, telemetry=telemetry)
    # The outcome describes the service; a review queue that could not be read does not change it.
    service_problems = bool(notices)
    readiness = packet['readiness']
    if telemetry and reads_refused is None:
        packet['recall_returns'] = _recall_returns(notices) if readiness['memory'] == 'ready' else None
    readable = profile is not None and profile.exists and readiness['index'] != 'unavailable'
    unreadable = ('an integrity check is refusing reads' if reads_refused is not None
                  else 'the memory store is locked' if readiness['memory'] == 'locked'
                  else None if readable else 'no readable index holds the support judgments')
    _queues(packet, blocks, profile.resolved_index_path if readable else None, notices, unreadable=unreadable,
            listing=listing, token=token)
    if notices:
        packet['notices'] = notices
    memory_only = memory_only_home() if reads_refused is None else False
    index_state, memory_state = readiness['index'], readiness['memory']
    # A memory-only setup's missing index degrades nothing, yet it serves nothing either.
    index_expected = index_state == 'ready' or memory_only and index_state == 'missing'
    if memory_only and index_state == 'missing':
        packet['content']['corpus_chunks'] = 0  # No workspace, so no passage recall can return.
    packet['outcome'] = ('unavailable' if reads_refused or memory_state != 'ready' and index_state != 'ready' else
                         'degraded' if service_problems or not index_expected or memory_state != 'ready'
                         else 'healthy')
    state = HealthReadiness(memory=memory_state, index=index_state,
                            chunk_count=profile.chunk_count if index_state in {'ready', 'building'}
                            and profile is not None else 0)
    return PendingToolResult(packet, meta={HEALTH_READINESS_META_KEY: state.as_metadata()})


def _service(packet: dict, notices: list, *, offer_cleanup: bool):
    """Memory and index readiness, content counts, models and the problems they show; the index profile
    read, or None while the store is locked."""
    from daecore.security.lock_state import snapshot as lock_snapshot
    from daecore.server.readiness import INDEX_FAULT_REPAIR
    from daecore.server.scoping import memory_only_home
    from daecore.storage.index import profiles, schema

    readiness = packet['readiness']
    locked = lock_snapshot()
    if locked.locked:
        readiness['memory'] = 'locked'
        notices.append({'code': 'store_locked', 'message': locked.reason or 'The memory store is locked.',
                        'action': 'Check the OS keychain, then run daecore doctor.'})
        return None
    context = get_context()
    config = context.config()
    if failures := context.native_sync_failure_count:
        notices.append({'code': 'native_memory_sync_failed', 'count': failures,
                        'message': 'The service could not sync all agent memory.',
                        'action': 'Run daecore doctor.'})
    memory = _memory_health_block()
    readiness['memory'], counts = memory.posture, memory.counts
    if memory.error:
        notices.append({**tool_notice('memory_store_unavailable', reason=memory.error), 'action': 'Run daecore doctor.'})
    packet['content']['current_memories'] = counts.get('current_memories')
    pending, failed = counts.get('pending_updates'), counts.get('failed_updates')
    memory_search = _nonzero({'pending_updates': pending, 'failed_updates': failed},
                             ('pending_updates', 'failed_updates'))
    if pending and (oldest := counts.get('oldest_pending_ms')):
        memory_search['oldest_pending_ms'] = oldest
    if failed:
        notices.append({'code': 'projection_failed', 'message': 'Some saved memory changes exhausted search-publication retries.',
                        'action': 'Run daecore doctor.'})
    if counts.get('held_records'):
        memory_search['held_records'] = counts['held_records']
        notices.append(tool_notice('memory_record_unreadable'))
    # With nothing pending, failed or held the block is left out.
    if memory_search:
        packet['memory_search'] = memory_search
    else:
        del packet['memory_search']

    profile = None
    index_fault = get_context().index_fault()
    try:
        profile = profiles.read_index_profile(config.index_path)
        readiness['index'] = ('building' if get_context().index_build_in_progress()
                              else 'ready' if profile.exists else 'missing')
        if index_fault is None and profile.exists and (
                profile.schema_version != str(schema.SCHEMA_VERSION) or not profile.corpus_columns):
            readiness['index'] = 'unavailable'
            notices.append({'code': 'index_schema_mismatch', 'message': 'The index needs rebuilding for the current runtime.',
                            'action': 'Run daecore refresh --all.'})
        if not profile.exists and readiness['index'] != 'building' and not memory_only_home():
            notices.append({'code': 'index_missing', 'message': 'No corpus index is available.',
                            'action': 'Run daecore refresh.'})
    except Exception as exc:  # noqa: BLE001 - index failure must not hide memory readiness
        notices.append({**tool_notice('corpus_index_unavailable', reason=exception_text.reason(exc)),
                        'action': 'Run daecore doctor.'})
    if index_fault is not None:
        # Every content call refuses, memory included, until a valid generation is published.
        readiness['memory'] = readiness['index'] = 'unavailable'
        notices.append({'code': 'index_fault', 'message': index_fault, 'action': f'Run {INDEX_FAULT_REPAIR}.'})

    _models(packet, notices)
    if profile is not None and profile.exists and readiness['index'] != 'unavailable':
        content, building = _workspace_content(profile.resolved_index_path, offer_cleanup=offer_cleanup)
        packet['content'].update(content)
        if building:
            readiness['index'] = 'building'
            notices.append(tool_notice('source_index_building'))
    return profile


def _figures(packet: dict, notices: list, profile, *, telemetry: bool) -> None:
    """The problems this process's own figures show, and the operator's figures when asked for."""
    from daecore.observability.rolling import (
        FAULTS,
        describe_search_timeouts,
        health_windows,
        search_timeouts,
    )
    from daecore.time_utils import calendar as process_calendar
    from daecore.time_utils import shown_epoch

    windows = health_windows()
    if profile is not None and profile.exists:
        from daecore.retrieval.capacity import assess_capacity

        capacity = assess_capacity(profile.chunk_count, observation=get_context().search_capacity())
        if capacity.state == 'capacity_blocked':
            notices.append({'code': 'capacity_blocked', 'message': capacity.notice,
                            'action': 'Reduce the served population or increase the search cache budget.'})
        if telemetry:
            packet['capacity'] = _capacity(capacity)
            duration = _ms(_number(profile.last_index_duration_ms, float))
            packet['index'] = {'indexed_at': shown_epoch(profile.indexed_at, process_calendar()),
                               **({'last_index_duration_ms': duration} if duration else {})}
    timeouts = search_timeouts()
    if timeouts['repeating']:
        notices.append({'code': 'search_timeouts_repeating', 'message': describe_search_timeouts(timeouts) + '.',
                        'action': 'Run daecore doctor.'})
    reranker = packet['models'].get('reranker')
    if windows['rerank_attempts']['objective']['breached']:
        if reranker and reranker['state'] == 'ready':
            reranker['state'] = 'recent_degradation'
        notices.append({'code': 'rerank_degradation_objective_breached',
                        'message': 'Repeated recent reranker attempts degraded.', 'action': 'Run daecore doctor.'})
    if telemetry:
        if performance := _performance(windows):
            packet['performance'] = performance
        faults = FAULTS.snapshot()
        if faults['count']:
            packet['faults'] = {'by_kind': faults['by_kind'], 'last_at': shown_epoch(faults['last_at'], process_calendar()),
                                **({} if faults['complete'] else {'complete': False})}
        packet['storage'] = _disk(profile)


def _capacity(capacity) -> dict:
    """What the searcher measured against its cache budget: within it, blocked by it, or not measured yet."""
    from daecore.retrieval.capacity import CAPACITY_BLOCKED

    state = ('blocked' if capacity.state == CAPACITY_BLOCKED
             else 'unmeasured' if capacity.working_set_bytes is None else 'within_budget')
    return {'state': state, 'capacity_bytes': capacity.capacity_bytes,
            **{key: value for key in ('working_set_bytes', 'peak_working_set_bytes')
               if (value := getattr(capacity, key)) is not None},
            **({'budget_misses': capacity.budget_misses} if capacity.budget_misses else {})}


def _stages(stages: dict) -> dict:
    return {name: shown for name, figures in stages.items() if (shown := _percentiles(figures))}


def _hold_group(group: dict) -> dict:
    return {'count': group['count'], **_percentiles(group),
            **({'max_ms': most} if (most := _ms(group['max_ms'])) else {}),
            **({'unmeasured': group['unmeasured']} if group['unmeasured'] else {}),
            **({'by_outcome': other} if (other := _besides(group['by_outcome'], ('completed',))) else {})}


def _performance(windows: dict) -> dict:
    """This process's call windows, each left out while empty: whole milliseconds, without the window size every
    group repeats, outcomes besides the usual one, and a reranker block only after an attempt degraded."""
    shown = {}
    calls = windows['mcp_calls']
    if calls['count']:
        by_tool = {tool: stages for tool, timings in calls['stages_by_tool'].items() if (stages := _stages(timings))}
        shown['mcp_calls'] = {
            'count': calls['count'], **_percentiles(calls), 'by_tool': calls['by_tool'],
            **({'by_outcome': other} if (other := _besides(calls['by_outcome'], ('completed',))) else {}),
            **({'stages_by_tool': by_tool} if by_tool else {})}
    recalls = windows['recalls']
    if recalls['count']:
        shown['recalls'] = {
            'count': recalls['count'], **_percentiles(recalls),
            **({'by_state': other} if (other := _besides(recalls['by_state'], ('served',))) else {}),
            **({'by_selection': other} if (other := _besides(recalls['by_selection'], ('confident',))) else {}),
            **({'stages': stages} if (stages := _stages(recalls['stages'])) else {})}
    reranks = windows['rerank_attempts']
    if reranks['degraded']:
        shown['rerank_attempts'] = {'degraded': reranks['degraded'],
                                    'by_outcome': _besides(reranks['by_outcome'], ('served', 'cached'))}
    writes = windows['write_attribution']
    if writes['count']:
        shown['write_attribution'] = {'count': writes['count'], 'by_client': writes['by_client']}
    holds = windows['background_model_holds']
    if holds['count']:
        shown['background_model_holds'] = {provider: {operation: _hold_group(group) for operation, group in groups.items()}
                                           for provider, groups in holds['by_execution'].items()}
    leases = windows['store_lease_holds']
    if leases['count']:
        shown['store_lease_holds'] = {
            'count': leases['count'], **_percentiles(leases), 'by_operation': leases['by_operation'],
            'longest_ms': {operation: ms for operation, longest in leases['longest_ms'].items() if (ms := _ms(longest))}}
    return shown


def _recall_returns(notices):
    from daecore.memory.support_reads import recall_summary
    from daecore.request_deadline import ReadBudgetExceeded
    from daecore.time_utils import utc_now

    context = get_context()
    try:
        with context.inspection_store() as store:
            return recall_summary(store, config=context.config(), now=read_posture.content_time(utc_now))
    except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - the service diagnosis stands on its own
        notices.append(tool_notice('recall_returns_unavailable', reason=exception_text.reason(exc)))
        return None


def _disk(profile) -> dict:
    """Free and total bytes of the volume holding the index; unknown stays null."""
    import shutil

    if profile is None:
        return {'free_bytes': None, 'total_bytes': None}
    try:
        disk = shutil.disk_usage(profile.resolved_index_path.parent.resolve())
    except OSError:
        return {'free_bytes': None, 'total_bytes': None}
    return {'free_bytes': disk.free, 'total_bytes': disk.total}


def _route(provider: str | None, realization: str | None) -> str | None:
    """A route as one text: its provider, then its realization when one is set."""
    if provider is None:
        return None
    return provider if realization is None else f'{provider} {realization}'


def _model_view(entry: dict) -> dict:
    """One model as health shows it: name, state and configured routes, then only what departs from them: a route
    that served elsewhere, reduced recall, the standing failure with when it began and when the route last
    worked, and the recovery. `daecore status` keeps every route's latest outcomes and sessions."""
    routes, realizations = entry['configured_routes'], entry['configured_realizations']
    view = {'model': entry['model'], 'state': entry['state'],
            'routes': {role: _route(provider, realizations.get(role)) for role, provider in routes.items()}}
    serving = {}
    for role, provider in entry['serving_routes'].items():
        realization = entry['serving_realizations'].get(role)
        # An unknown realization on the configured provider is no departure.
        if provider is not None and (provider != routes[role] or None not in (realization, realizations.get(role))
                                     and realization != realizations.get(role)):
            serving[role] = _route(provider, realization)
    if serving:
        view['serving'] = serving
    if 'scorer' in entry:
        view['scorer'] = entry['scorer']
    for flag in ('semantic_retrieval', 'calibrated_reranking'):
        if entry.get(flag) is False:
            view[flag] = False
    if failure := entry.get('failure'):
        outcome = entry['outcomes'].get(failure['route']) or {}
        latest, success = outcome.get('failure'), outcome.get('success')
        view['failure'] = dict(failure)
        if latest and (latest['provider'], latest['code']) == (failure['provider'], failure['code']) and latest['at']:
            view['failure']['at'] = latest['at']
        if success and success['at']:
            view['failure']['last_success_at'] = success['at']
    if recovery := entry.get('recovery'):
        # A retry already due shows as its `next_use` phase, not as a wait of 0 ms.
        view['recovery'] = {key: value for key, value in recovery.items() if key != 'retry_after_ms' or value}
    return view


def _models(packet: dict, notices: list) -> None:
    """Each model's live state from the shared producer, and the selector when it is not loaded."""
    from daecore.retrieval.prefix_selection import calibration_status
    from daecore.server.model_health import model_states

    models, model_notices = model_states(get_context().model_serving())
    packet['models'].update({group: _model_view(entry) for group, entry in models.items()})
    notices.extend(model_notices)
    calibration = calibration_status()
    if calibration['status'] != 'loaded':
        # Shown only while recall uses its fallback; a loaded selector needs no mention.
        packet['selector'] = {'state': calibration['status']}
        if calibration.get('reason'):
            packet['selector']['reason'] = calibration['reason']
        notices.append({'code': 'calibration_unavailable', 'message': 'Adaptive selection is unavailable; recall uses its fallback.',
                        'action': 'Run daecore doctor.'})


def _queues(packet: dict, blocks: frozenset[str], index_path, notices: list, *, unreadable, listing, token) -> None:
    """The requested review queues and the operator's names figures; one that cannot be read is named,
    with ``unreadable`` as the reason when none can be."""
    from daecore.request_deadline import ReadBudgetExceeded

    def unread(code, reason):
        if not any(notice['code'] == code for notice in notices):
            notices.append(tool_notice(code, reason=reason))

    calls = []
    offset = token['after'] if token else 0
    for block, unavailable in (('citations', 'citation_queue_unavailable'),
                               ('code_references', 'code_reference_queue_unavailable')):
        if block not in blocks:
            continue
        if unreadable is not None:
            unread(unavailable, unreadable)
            continue
        try:
            page, packet[block] = _queue_block(block, index_path, offset=offset)
        except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - one queue never hides the rest of health
            if not read_posture.active():
                logger.warning('the %s queue could not be read', block, exc_info=True)
            unread(unavailable, exception_text.reason(exc))
            continue
        if token and token['state'] != page.state:
            raise PageError('cursor_stale', 'the review queue changed; restart without a cursor')
        after = offset + len(page.rows) if listing else 0
        if after < page.total:
            cursor = encode_cursor(block, page.state, after, kind='health_queue')
            if listing:
                packet['cursor'] = cursor
            calls.append({'tool': 'health', 'arguments': {'queue': block, 'cursor': cursor},
                          'reason': 'Continue this review queue.' if listing else 'List this whole review queue.'})
    # With its queue, the code reference block already holds the operator's figures.
    if 'telemetry' in blocks and 'code_references' not in blocks:
        if unreadable is not None:
            unread('code_reference_queue_unavailable', unreadable)
        else:
            try:
                if coverage := _names_coverage():
                    packet['code_references'] = coverage
            except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - an operator figure never hides the rest
                if not read_posture.active():
                    logger.warning('code reference coverage could not be read', exc_info=True)
                unread('code_reference_queue_unavailable', exception_text.reason(exc))
    if calls:
        packet['next'] = calls
