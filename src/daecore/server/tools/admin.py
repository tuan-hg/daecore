"""Compact MCP health: current serving facts, not a second Doctor report."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import exception_text, read_posture
from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness
from daecore.server._utils import _memory_health_block
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice
from daecore.server.packets import HealthPacket, PendingToolResult, envelope
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)
# The blocks a request adds to the service diagnosis: the two review queues and the operator's figures.
HealthBlock = Literal['citations', 'code_references', 'telemetry']
# The operator's figures, computed only when `telemetry` is asked for.
TELEMETRY = ('performance', 'faults', 'storage', 'capacity', 'index')
# Memories each review queue shows; the reply's `next` lists the whole queue.
QUEUE_SHOWN = 5


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


def _citation_block(resolved_index_path) -> dict:
    """Citations to recheck and the first memories holding one, owned first, worst first, newest first.
    Read afresh on every request; errors propagate so the caller names the block."""
    from daecore.memory.citation_upkeep import empty_backlog, read_citation_upkeep

    flagged = []
    context = get_context()
    with context.inspection_store() as store:
        if store is None:
            # No memory yet holds a citation.
            return empty_backlog()
        block = dict(read_citation_upkeep(store, resolved_index_path, config=context.config(), flagged=flagged))
    if flagged:
        block['recheck'] = [{**item['repair'], **({'annotations': item['annotations']} if 'annotations' in item else {})}
                            for item in flagged[:QUEUE_SHOWN]]
        if len(flagged) > QUEUE_SHOWN:
            block['recheck_more'] = len(flagged) - QUEUE_SHOWN
    return block


def _names_block(*, telemetry: bool = False) -> dict:
    """The owned memories a code name gone from every project flags, the first of them shown, most recently
    missing first, and the references awaiting a check or the last check was inconclusive for, all from one
    snapshot of the published check; with ``telemetry``, also the references no project ever held and those a
    lasting change in what a check sees may hide. The queue is reused while every fact it was read from is
    unchanged."""
    from daecore.memory.name_support import flagged_queue
    from daecore.memory.records.annotations import annotation_previews, note_preview_block
    from daecore.memory.support_reads import upkeep_snapshot
    from daecore.retrieval.name_history import count_names, current_name_support
    from daecore.time_utils import calendar, shown_epoch

    figures = ('awaiting_check', 'inconclusive', *(('not_tracked', 'out_of_view') if telemetry else ()))
    context = get_context()
    shown = []
    with context.inspection_store() as store:
        if store is None:
            # No memory yet writes a code name.
            return {'flagged_memories': 0, 'recently_missing': 0, 'complete': True, **dict.fromkeys(figures, 0)}
        with upkeep_snapshot(store, None, config=context.config(), withdrawals_only=True) as (reader, _index):
            view = current_name_support(reader)
            if view is None:
                # A project registry that cannot be read leaves the queue unknown, which is not an empty one.
                raise RuntimeError('the project registry could not be read')
            queue = flagged_queue(view)
            for memory in queue.flagged[:QUEUE_SHOWN]:
                observation = reader.observe_record(memory.id)
                notes = note_preview_block(annotation_previews(observation.record)) if observation else None
                shown.append({'id': memory.id, 'missing': len(memory.names),
                              'since': shown_epoch(memory.missing_at, calendar()),
                              **({'annotations': notes} if notes is not None else {})})
            counts = count_names(reader, view)
    block = {'flagged_memories': len(queue.flagged), 'recently_missing': counts['recently_missing'],
             'complete': queue.complete, **{key: counts[key] for key in figures}}
    if counts['published_at'] is not None:
        block['published_at'] = shown_epoch(counts['published_at'], calendar())
    if shown:
        block['review'] = shown
    return block


def _names_coverage() -> dict:
    """The operator's names figures without the review queue, from a pass over every memory: references
    awaiting a check, references the last check of some project was inconclusive for, references no project
    ever held, and references out of view."""
    from daecore.retrieval.name_history import read_names_upkeep
    from daecore.time_utils import calendar, shown_epoch

    figures = ('awaiting_check', 'inconclusive', 'not_tracked', 'out_of_view')
    context = get_context()
    with context.inspection_store() as store:
        if store is None:
            return dict.fromkeys(figures, 0)
        totals = read_names_upkeep(store, config=context.config())
    published = {} if totals['published_at'] is None else {
        'published_at': shown_epoch(totals['published_at'], calendar())}
    return {**{key: totals[key] for key in figures}, **published}


def _returnable_passages(resolved_index_path) -> int | None:
    """The source passages recall can return, counted with its own selection
    over the enabled, available workspaces; None when they cannot be read.
    A disabled workspace's passages stay indexed until the next refresh."""
    from daecore.retrieval.selection import ChunkSelection
    from daecore.storage.index import connections
    from daecore.workspace.registry import load_registry_cached

    try:
        selection = ChunkSelection.corpus() & ChunkSelection.workspaces(
            entry.workspace_id for entry in load_registry_cached().serving_workspaces())
        conn = connections.open_db_readonly(resolved_index_path, allow_wal=True, require_current_schema=True, metadata_only=True)
        try:
            conn.execute('BEGIN')
            return selection.count(conn)
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()
    except Exception:  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('returnable source passages could not be counted', exc_info=True)
        return None


def _breach_notice() -> dict | None:
    """Name a breach here, because every read refuses and agents are sent to this report."""
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home

    if not BreachWatcher(home()).current_state().active:
        return None
    return {'code': 'breach_active', 'message': 'An integrity check is refusing reads of memory and documents.',
            'action': 'Run daecore doctor.'}


def _queue_next(block: str) -> dict:
    """The browse call that lists a review queue whole."""
    from daecore.link_contract import SUPPORT_PRIORITY

    if block == 'citations':
        return {'tool': 'browse', 'arguments': {'query': {'where': {
            'id_prefix': ['mem_', 'imp_'],
            'links': [{'kind': 'cites', 'direction': 'out', 'status': list(SUPPORT_PRIORITY)}]}}, 'workspaces': 'all'},
            'reason': 'Every memory holding a citation to recheck.'}
    return {'tool': 'browse', 'arguments': {'query': {'where': {'code_references': 'flagged'}}},
            'reason': 'Every memory whose code references went missing.'}


@mcp_tool_guard('health')
def health(
    include: Annotated[Sequence[HealthBlock], Field(description=(
        'Blocks to add: `citations` to recheck and `code_references` gone missing, each with its counts, first '
        "five memories and a `next` that lists them all; `telemetry`, the operator's figures. Omit for the "
        'service diagnosis alone.'
    ))] = (),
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
    - `outcome` is `healthy`, `degraded`, or `unavailable` when neither
      memory nor the document index can serve, with `notices` naming each
      problem; it describes the service, not the review queues.
    - `readiness` says whether memory and the index can serve; `content`
      counts current memories and the passages recall can return;
      `memory_search` shows search updates still pending or failed.
    - `models` names each model, its configured routes and realizations,
      what each route last served on in this process, and each route's
      latest success and standing failure with their times and worker
      sessions; it is not a fresh inference test.
    - A model is `warming` until its recall route first serves. A `degraded`
      model may name its `failure`, which only a later real inference on
      that route clears, or its `recovery`, which gives the phase of the GPU
      or CPU worker's recovery, or of the model's own, its failed attempts
      and the seconds until the next use retries it. The embedder's
      `semantic_retrieval` and the reranker's `calibrated_reranking` say
      whether recall gets that complete result now, null before it has
      served.
    - `citations` counts current memory citations needing rechecking
      (`gone`, `changed`, probably `moved`, or `unresolved`: missing or
      hidden here, so check before removing; `pending` is not yet judged),
      and `recheck` gives the first five memories holding them, owned first,
      worst first, then newest, each with the repair its worst citation
      needs: the citation, its file, the repair tool and its revision
      tokens, as recall's `support` shows them.
    - `code_references` counts `flagged_memories`, owned memories whose
      written code names no check has found for 24 hours,
      `recently_missing` names gone for less, names `awaiting_check` and
      names the last check was inconclusive for (`inconclusive`); `complete`
      is false until the first check publishes its results, when nothing can
      be flagged yet, and `published_at` says when the counted results were
      published. `review` gives the first five flagged memories, most
      recently missing first, with how many names each is `missing` and
      `since` when; one notice then explains the flag.
    - A memory listed with notes carries `annotations` counting them. A
      queue that could not be read is named in `notices`; a count that could
      not be read is null. During an integrity breach nothing is read but
      the breach.
    """
    blocks = frozenset(include)
    view = read_posture.current()
    if view is None:
        return _report(blocks)
    # An update window builds each requested report once and serves it for the rest of the window.
    report = view.health_reports.get(blocks)
    if report is None:
        report = view.health_reports[blocks] = _report(blocks)
    return deepcopy(report)


def _report(blocks: frozenset[str]) -> PendingToolResult:
    """The service diagnosis, with the requested blocks."""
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
        profile = _service(packet, notices)
        _figures(packet, notices, profile, telemetry=telemetry)
    # The outcome describes the service; a review queue that could not be read does not change it.
    service_problems = bool(notices)
    readiness = packet['readiness']
    readable = profile is not None and profile.exists and readiness['index'] != 'unavailable'
    unreadable = ('an integrity check is refusing reads' if reads_refused is not None
                  else 'the memory store is locked' if readiness['memory'] == 'locked'
                  else None if readable else 'no readable index holds the support judgments')
    _queues(packet, blocks, profile.resolved_index_path if readable else None, notices, unreadable=unreadable)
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


def _service(packet: dict, notices: list):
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
    config = get_context().config()
    memory = _memory_health_block()
    readiness['memory'], counts = memory.posture, memory.counts
    if memory.error:
        notices.append({**tool_notice('memory_store_unavailable', reason=memory.error), 'action': 'Run daecore doctor.'})
    packet['content']['current_memories'] = counts.get('current_memories')
    pending, failed = counts.get('pending_updates'), counts.get('failed_updates')
    memory_search = packet['memory_search'] = {'pending_updates': pending, 'failed_updates': failed}
    if pending:
        memory_search['oldest_pending_seconds'] = counts.get('oldest_pending_seconds')
    if failed:
        notices.append({'code': 'projection_failed', 'message': 'Some saved memory changes exhausted search-publication retries.',
                        'action': 'Run daecore doctor.'})
    if counts.get('held_records'):
        memory_search['held_records'] = counts['held_records']
        notices.append(tool_notice('memory_record_unreadable'))

    profile = None
    index_fault = get_context().index_fault()
    try:
        profile = profiles.read_index_profile(config.index_path)
        readiness['index'] = ('building' if get_context().index_build_in_progress()
                              else 'ready' if profile.exists else 'missing')
        if index_fault is None and profile.exists and (
                profile.schema_version != str(schema.SCHEMA_VERSION) or profile.corpus_chunk_count is None):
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
        packet['content']['corpus_chunks'] = _returnable_passages(profile.resolved_index_path)
    return profile


def _figures(packet: dict, notices: list, profile, *, telemetry: bool) -> None:
    """The problems this process's own figures show, and the operator's figures when asked for."""
    from daecore.observability.rolling import FAULTS, health_windows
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
            calendar = process_calendar()
            packet['capacity'] = {key: value for key, value in asdict(capacity).items() if key != 'chunk_count'}
            packet['index'] = {
                'generation': profile.generation,
                'schema_version': _number(profile.schema_version, int),
                'indexed_at': shown_epoch(profile.indexed_at, calendar),
                'last_index_duration_ms': _number(profile.last_index_duration_ms, float),
            }
    reranker = packet['models'].get('reranker')
    if windows['rerank_attempts']['objective']['breached']:
        if reranker and reranker['state'] == 'ready':
            reranker['state'] = 'recent_degradation'
        notices.append({'code': 'rerank_degradation_objective_breached',
                        'message': 'Repeated recent reranker attempts degraded.', 'action': 'Run daecore doctor.'})
    if telemetry:
        packet['performance'] = windows
        packet['faults'] = FAULTS.snapshot()
        packet['faults']['last_at'] = shown_epoch(packet['faults']['last_at'], process_calendar())
        packet['storage'] = _disk(profile)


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


def _models(packet: dict, notices: list) -> None:
    """Each model's live state from the shared producer, and the selector when it is not loaded."""
    from daecore.retrieval.prefix_selection import calibration_status
    from daecore.server.model_health import model_states

    models, model_notices = model_states(get_context().model_serving())
    packet['models'].update(models)
    notices.extend(model_notices)
    calibration = calibration_status()
    if calibration['status'] != 'loaded':
        # Shown only while recall uses its fallback; a loaded selector needs no mention.
        packet['selector'] = {'state': calibration['status']}
        if calibration.get('reason'):
            packet['selector']['reason'] = calibration['reason']
        notices.append({'code': 'calibration_unavailable', 'message': 'Adaptive selection is unavailable; recall uses its fallback.',
                        'action': 'Run daecore doctor.'})


# Each review queue: its reader, and the notice naming it when it cannot be read.
# Each block's reader takes the index and every requested block.
_QUEUES = (('citations', lambda path, _blocks: _citation_block(path), 'citation_queue_unavailable'),
           ('code_references', lambda _path, blocks: _names_block(telemetry='telemetry' in blocks),
            'code_reference_queue_unavailable'))


def _queues(packet: dict, blocks: frozenset[str], index_path, notices: list, *, unreadable: str | None) -> None:
    """The requested review queues and the operator's names figures; one that cannot be read is named,
    with ``unreadable`` as the reason when none can be."""
    from daecore.request_deadline import ReadBudgetExceeded

    def unread(code, reason):
        if not any(notice['code'] == code for notice in notices):
            notices.append(tool_notice(code, reason=reason))

    calls = []
    for block, read, unavailable in _QUEUES:
        if block not in blocks:
            continue
        if unreadable is not None:
            unread(unavailable, unreadable)
            continue
        try:
            packet[block] = read(index_path, blocks)
        except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - one queue never hides the rest of health
            if not read_posture.active():
                logger.warning('the %s queue could not be read', block, exc_info=True)
            unread(unavailable, exception_text.reason(exc))
            continue
        if packet[block].get('recheck') or packet[block].get('review'):
            calls.append(_queue_next(block))
    # With its queue, the code reference block already holds the operator's figures.
    if 'telemetry' in blocks and 'code_references' not in blocks:
        if unreadable is not None:
            unread('code_reference_queue_unavailable', unreadable)
        else:
            try:
                packet['code_references'] = _names_coverage()
            except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - an operator figure never hides the rest
                if not read_posture.active():
                    logger.warning('code reference coverage could not be read', exc_info=True)
                unread('code_reference_queue_unavailable', exception_text.reason(exc))
    if calls:
        packet['next'] = calls
