"""Compact MCP health: current serving facts, not a second Doctor report."""
from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import asdict
from typing import Annotated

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
# The operator's figures, which a reply carries only on request.
TELEMETRY = ('performance', 'faults', 'storage', 'capacity', 'index')
# Operator figures inside blocks an agent also reads. Names no workspace ever
# held are never a problem for an agent to act on.
TELEMETRY_FIELDS = (('code_references', 'not_tracked'),)
# Memories one reply names: citations to recheck, each with the repair its worst
# citation needs, and flagged code references to review.
RECHECK_SHOWN = 5


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


def _citation_backlog(resolved_index_path) -> dict | None:
    """Current visible citation support needing attention, and the first memories
    holding it, worst first; unavailable is unknown."""
    from daecore.memory.citation_upkeep import read_citation_upkeep
    from daecore.request_deadline import ReadBudgetExceeded

    flagged = []
    try:
        context = get_context()
        with context.inspection_store() as store:
            if store is None:
                return None
            report = dict(read_citation_upkeep(store, resolved_index_path, config=context.config(), flagged=flagged))
    except (ReadBudgetExceeded, Exception):  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('citation upkeep could not be read', exc_info=True)
        return None
    if flagged:
        report['recheck'] = [{**item['repair'], **({'annotations': item['annotations']} if 'annotations' in item else {})}
                             for item in flagged[:RECHECK_SHOWN]]
        if len(flagged) > RECHECK_SHOWN:
            report['recheck_more'] = len(flagged) - RECHECK_SHOWN
    return report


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


def _names_backlog(resolved_index_path) -> dict | None:
    """Flagged and unresolved memory counts, and the first flagged memories to review."""
    from daecore.memory.name_support import NAMES_PREVIEW_LIMIT
    from daecore.request_deadline import ReadBudgetExceeded
    from daecore.retrieval.name_history import current_observation_epoch, read_names_upkeep

    flagged = []
    try:
        context = get_context()
        with context.inspection_store() as store:
            if store is None:
                return {'flagged_memories': 0, 'recently_missing': 0, 'unchecked': 0, 'not_tracked': 0}
            report = dict(read_names_upkeep(store, resolved_index_path, config=context.config(),
                                            boot_id=current_observation_epoch(), flagged=flagged))
    except (ReadBudgetExceeded, Exception):  # noqa: BLE001 - passive upkeep never hides the rest of health
        if not read_posture.active():
            logger.warning('code reference upkeep could not be read', exc_info=True)
        return None
    if flagged:
        report['review'] = [{'id': record_id, 'references': list(names[:NAMES_PREVIEW_LIMIT]),
                             'total': len(names),
                             **({'annotations': notes} if notes is not None else {})}
                            for record_id, names, notes in flagged[:RECHECK_SHOWN]]
        if len(flagged) > RECHECK_SHOWN:
            report['review_more'] = len(flagged) - RECHECK_SHOWN
    return report


def _shown(result: PendingToolResult, telemetry: bool) -> PendingToolResult:
    if not telemetry:
        for key in TELEMETRY:
            result.packet.pop(key, None)
        for block, field in TELEMETRY_FIELDS:
            result.packet.get(block, {}).pop(field, None)
    return result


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
    telemetry: Annotated[bool, Field(description=(
        "Add the operator's figures: recent call latency (`performance`), `faults`, disk `storage`, search "
        '`capacity`, the `index` generation and `code_references.not_tracked`. Omit for the report an agent '
        'acts on.'
    ))] = False,
    ctx: Context | None = None,
) -> HealthPacket:
    """Report Daecore's own state: whether memory and document search can
    serve, content counts, pending search updates, models, citations needing
    a recheck with their repairs, memories whose code references (written
    file, function and flag names) went missing, and problems found.
    `code_references.flagged_memories` counts memories with a reference gone
    from every workspace for 24 hours; `recently_missing` counts references
    gone for less, and `unchecked` those some workspace has not checked since
    the memory was saved. `review` lists the first flagged memories with
    their missing references, and `review_more` counts the rest. Read-only;
    no model runs.

    Use when retrieval is unexpectedly empty, incomplete, slow or refused, or
    a write could not confirm its outcome, and to find memories whose
    citations need rechecking or whose code references disappeared. A missing
    reference is evidence, not a verdict: dated reports and still-valid history
    often name code that later moved. It is not a routine check or a prerequisite for
    recall, and a healthy report does not prove that relevant evidence exists.
    Not for counting memory or passages by filters (`fetch_stats`); the
    operator's `daecore doctor` checks integrity.

    Effective use: after an empty or failed recall, read `readiness`,
    `memory_search` and `notices` before concluding that nothing relevant
    exists. Health diagnoses the service, not one write: to learn a lost
    write's result, repeat the identical call within the hour, which replays
    it. To work through `recheck`, read each memory's claim, unless you
    already reviewed it, and the cited source: correct a claim that no longer
    holds; otherwise call the named repair tool with the given tokens.
    These are indexed support judgments, within this reader's visibility.

    Arguments: `telemetry` (default false): add the operator's figures:
    recent call latency (`performance`), `faults`, disk `storage`, search
    `capacity`, the `index` generation and `code_references.not_tracked`,
    references no workspace ever held. Omit it for the report an agent acts on.

    Reading the reply: `outcome` is `healthy`, `degraded`, or `unavailable`
    when neither memory nor the document index can serve, with `notices`
    naming each problem. `readiness` says whether memory and the index can
    serve; `content` counts current memories and the passages recall can
    return; `memory_search` shows search updates still
    pending or failed; `models` names each model and its configured routes,
    not a fresh inference test. `citations` counts current memory
    citations needing rechecking (`gone`, `changed` or probably `moved`;
    `pending` is not yet judged), and `recheck` lists the first five memories
    holding them, worst first, each with the repair its worst citation needs:
    the citation, the repair tool and its revision tokens, as recall's
    `support` shows them. A memory in `recheck` or `code_references.review` that has
    notes carries `annotations` counting them; `inspect` shows them. A block
    that could not be read is left out rather than guessed, and a count that
    could not be read is null.

    Health reports the problems it finds in `notices` rather than refusing
    over them.
    """
    view = read_posture.current()
    if view is None:
        return _shown(_report(), telemetry)
    # An update window builds one report, when it is first asked for, and serves it
    # for the rest of the window.
    if view.health_report is None:
        view.health_report = _report()
    return _shown(deepcopy(view.health_report), telemetry)


def _report() -> PendingToolResult:
    """The whole health report, the operator's figures included."""
    from daecore.observability.rolling import FAULTS, health_windows
    from daecore.security.lock_state import snapshot as lock_snapshot
    from daecore.server.readiness import INDEX_FAULT_REPAIR
    from daecore.storage.index import profiles, schema
    from daecore.time_utils import calendar as process_calendar
    from daecore.time_utils import shown_epoch

    # One calendar shows this report's times.
    calendar = process_calendar()
    config = get_context().config()
    notices = []
    profile = None
    memory_counts = {}
    memory_state, index_state = 'unavailable', 'unavailable'
    # A readable registry with no workspace is a memory-only setup: it has no
    # corpus to index, so a missing index is its normal state.
    from daecore.server.scoping import memory_only_home

    memory_only = memory_only_home()
    locked = lock_snapshot()
    if locked.locked:
        memory_state = 'locked'
        notices.append({'code': 'store_locked', 'message': locked.reason or 'The memory store is locked.',
                        'action': 'Check the OS keychain, then run daecore doctor.'})
    else:
        memory = _memory_health_block()
        memory_state, memory_counts = memory.posture, memory.counts
        if memory.error:
            notices.append({**tool_notice('memory_store_unavailable', reason=memory.error),
                            'action': 'Run daecore doctor.'})
        index_fault = get_context().index_fault()
        try:
            profile = profiles.read_index_profile(config.index_path)
            index_state = ('building' if get_context().index_build_in_progress()
                           else 'ready' if profile.exists else 'missing')
            if index_fault is None and profile.exists and (
                    profile.schema_version != str(schema.SCHEMA_VERSION) or profile.corpus_chunk_count is None):
                index_state = 'unavailable'
                notices.append({'code': 'index_schema_mismatch',
                                'message': 'The index needs rebuilding for the current runtime.',
                                'action': 'Run daecore refresh --all.'})
            if not profile.exists and index_state != 'building' and not memory_only:
                notices.append({'code': 'index_missing', 'message': 'No corpus index is available.',
                                'action': 'Run daecore refresh.'})
        except Exception as exc:  # noqa: BLE001 - index failure must not hide memory readiness
            notices.append({**tool_notice('corpus_index_unavailable', reason=exception_text.reason(exc)),
                            'action': 'Run daecore doctor.'})
        if index_fault is not None:
            # Every content call refuses, memory included, until a valid generation is published.
            memory_state = index_state = 'unavailable'
            notices.append({'code': 'index_fault', 'message': index_fault, 'action': f'Run {INDEX_FAULT_REPAIR}.'})

    disk_counts = {'free_bytes': None, 'total_bytes': None}
    if profile is not None:
        import shutil

        try:
            disk = shutil.disk_usage(profile.resolved_index_path.parent.resolve())
            disk_counts = {'free_bytes': disk.free, 'total_bytes': disk.total}
        except OSError:
            pass  # Unknown disk availability stays null.

    pending = memory_counts.get('pending_updates')
    failed = memory_counts.get('failed_updates')
    memory_search = {'pending_updates': pending, 'failed_updates': failed}
    if pending:
        memory_search['oldest_pending_seconds'] = memory_counts.get('oldest_pending_seconds')
    if failed:
        notices.append({'code': 'projection_failed', 'message': 'Some saved memory changes exhausted search-publication retries.',
                        'action': 'Run daecore doctor.'})
    if memory_counts.get('held_records'):
        memory_search['held_records'] = memory_counts['held_records']
        notices.append(tool_notice('memory_record_unreadable'))

    packet = {
        **envelope('health', outcome='healthy', duration_ms=0),
        'readiness': {'memory': memory_state, 'index': index_state},
        # Only a readable, compatible index can count the passages recall can return.
        'content': {'corpus_chunks': None, 'current_memories': memory_counts.get('current_memories')},
        'memory_search': memory_search,
        'models': {},
        'storage': disk_counts, 'performance': health_windows(), 'faults': FAULTS.snapshot(),
    }
    packet['faults']['last_at'] = shown_epoch(packet['faults']['last_at'], calendar)
    if not locked.locked:
        from daecore.inference.profile import ModelRole, active_profile, effective_suspect
        from daecore.model_ids import CLASSIFIER_MODEL_ID
        from daecore.retrieval.prefix_selection import calibration_status

        active = active_profile()
        suspect = effective_suspect(active) or {}
        groups = {'embedder': (ModelRole.CORPUS_EMBEDDING, ModelRole.QUERY_EMBEDDING),
                  'reranker': (ModelRole.RERANKING,),
                  'classifier': (ModelRole.BULK_CLASSIFICATION,)}
        for name, roles in groups.items():
            placements = [active.profile.placement(role) for role in roles]
            packet['models'][name] = {
                # Named as status names it; the profile keys the classifier by its bundle.
                'model': CLASSIFIER_MODEL_ID if name == 'classifier' else placements[0].model_id,
                'state': ('degraded' if any(role.value in suspect for role in roles) else
                          'ready' if any(p.served for p in placements) else 'disabled'),
                'configured_routes': {p.role.value: p.provider for p in placements},
            }
        if active.provenance == 'corrupt' or suspect:
            notices.append({'code': 'execution_profile_degraded',
                            'message': active.detail or 'A model provider is marked degraded.',
                            'action': 'Run daecore doctor for the affected provider and repair.'})
        calibration = calibration_status()
        if calibration['status'] != 'loaded':
            # Shown only while recall uses its fallback; a loaded selector needs no mention.
            packet['selector'] = {'state': calibration['status']}
            if calibration.get('reason'):
                packet['selector']['reason'] = calibration['reason']
            notices.append({'code': 'calibration_unavailable', 'message': 'Adaptive selection is unavailable; recall uses its fallback.',
                            'action': 'Run daecore doctor.'})

    if profile is not None and profile.exists and index_state != 'unavailable':
        citations = _citation_backlog(profile.resolved_index_path)
        if citations is not None:
            packet['citations'] = citations
        names = _names_backlog(profile.resolved_index_path)
        if names is not None:
            packet['code_references'] = names
            if names.get('review'):
                from daecore.server.next_calls import review_next

                packet['next'] = [review_next()]
        packet['content']['corpus_chunks'] = _returnable_passages(profile.resolved_index_path)
    if profile is not None and profile.exists:
        from daecore.retrieval.capacity import assess_capacity

        capacity = assess_capacity(profile.chunk_count, observation=get_context().search_capacity())
        packet['capacity'] = asdict(capacity)
        packet['capacity'].pop('chunk_count')
        packet['index'] = {
            'generation': profile.generation,
            'schema_version': _number(profile.schema_version, int),
            'indexed_at': shown_epoch(profile.indexed_at, calendar),
            'last_index_duration_ms': _number(profile.last_index_duration_ms, float),
        }
        if capacity.state == 'capacity_blocked':
            notices.append({'code': 'capacity_blocked', 'message': capacity.notice,
                            'action': 'Reduce the served population or increase the search cache budget.'})
    reads_refused = _breach_notice()
    if reads_refused is not None:
        notices.append(reads_refused)
    live_rerank = get_context().rerank_degradation()
    if live_rerank is not None and packet['models'].get('reranker'):
        packet['models']['reranker']['state'] = 'degraded'
        notices.append({'code': str(live_rerank.code), 'message': str(live_rerank.message)})
    if packet['performance']['rerank_attempts']['objective']['breached']:
        if packet['models'].get('reranker', {}).get('state') == 'ready':
            packet['models']['reranker']['state'] = 'recent_degradation'
        notices.append({'code': 'rerank_degradation_objective_breached',
                        'message': 'Repeated recent reranker attempts degraded.', 'action': 'Run daecore doctor.'})
    if notices:
        packet['notices'] = notices
    # A memory-only setup's missing index degrades nothing, yet it serves nothing either.
    index_expected = index_state == 'ready' or memory_only and index_state == 'missing'
    if memory_only and index_state == 'missing':
        packet['content']['corpus_chunks'] = 0  # No workspace, so no passage recall can return.
    packet['outcome'] = ('unavailable' if reads_refused or memory_state != 'ready' and index_state != 'ready' else
                         'degraded' if notices or not index_expected or memory_state != 'ready' else 'healthy')
    readiness = HealthReadiness(memory=memory_state, index=index_state,
                                chunk_count=profile.chunk_count if index_state in {'ready', 'building'} and profile is not None else 0)
    return PendingToolResult(packet, meta={HEALTH_READINESS_META_KEY: readiness.as_metadata()})
