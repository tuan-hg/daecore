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
# How long a citation stays stale or unresolved before the passive count shows it.
STALE_CITATION_DAYS = 30
# The operator's figures, which a reply carries only on request.
TELEMETRY = ('performance', 'faults', 'storage', 'capacity', 'index')


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


def _lasting_stale_citations(resolved_index_path) -> dict | None:
    """The one passive count of citations stale or unresolved for 30 days,
    as the index's status cache first observed them, with how many citations
    it checked; None when that cache cannot be read."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids, indexed_memory_selection
    from daecore.storage.index import connections
    from daecore.storage.index.citation_reading import lasting_stale_citations
    from daecore.time_utils import utc_now
    from daecore.workspace.registry import load_registry_cached

    try:
        consent = consent_state()
        registry = load_registry_cached()
        admitted = frozenset((*consented_source_ids(consent),
                              *(entry.workspace_id for entry in registry.workspaces if not entry.disabled)))
        with get_context().inspection_store() as store:
            if store is None:
                return None
            with store.backend.query_snapshot() as reader:
                conn = connections.open_db_readonly(resolved_index_path, allow_wal=True, metadata_only=True)
                try:
                    conn.execute('BEGIN')
                    reader.attach_query_snapshot(conn)
                    # The citing memory must be visible, and so must the scope it
                    # cites: a disconnected source's files are not this reader's.
                    lasting, checked = lasting_stale_citations(
                        conn, since=int(read_posture.content_time(utc_now).timestamp()) - STALE_CITATION_DAYS * 86_400,
                        selection=indexed_memory_selection(consent, current=False),
                        admits_scope=admitted.__contains__,
                        roots={entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path},
                    )
                finally:
                    try:
                        conn.rollback()
                    finally:
                        conn.close()
    except Exception:  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('the stale citation count could not be read', exc_info=True)
        return None
    return {'stale_for_30_days': lasting, 'checked': checked}


def _archive_counts(resolved_index_path) -> list[dict] | None:
    """Archived source per workspace: the files and passages current recall
    leaves out and history reads keep. Only registered, enabled workspaces
    holding any appear, as history reads see them; None when the index cannot
    be read."""
    from daecore.storage.index import connections
    from daecore.storage.index.document_state import IndexLinkView
    from daecore.workspace.registry import load_registry_cached
    from daecore.workspace.scope import display_label

    try:
        registry = load_registry_cached()
        names = {entry.workspace_id: display_label(entry, registry)
                 for entry in registry.workspaces if not entry.disabled}
        roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
        conn = connections.open_db_readonly(resolved_index_path, allow_wal=True, metadata_only=True)
        try:
            conn.execute('BEGIN')
            visible, parameters = IndexLinkView(conn, names, roots=roots, history=True).document_selection()
            documents = dict(conn.execute(
                "SELECT workspace_id, count(*) FROM documents WHERE corpus_state = 'sealed' "
                f'AND id IN ({visible}) GROUP BY workspace_id', parameters,
            ).fetchall())
            passages = dict(conn.execute(
                'SELECT c.workspace_id, count(*) FROM search_occurrences o JOIN chunks c ON c.id = o.id JOIN documents d '
                'ON d.workspace_id = c.workspace_id AND d.source_path = c.source_path '
                "WHERE c.memory_id IS NULL AND c.invalid_at IS NULL AND c.corpus_state = 'sealed' "
                f"AND d.corpus_state = 'sealed' AND d.id IN ({visible}) GROUP BY c.workspace_id", parameters,
            ).fetchall())
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()
    except Exception:  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('archived source could not be counted', exc_info=True)
        return None
    return [
        {'workspace': names[workspace],
         'documents': int(documents.get(workspace, 0)), 'passages': int(passages.get(workspace, 0))}
        for workspace in sorted((set(documents) | set(passages)) & set(names), key=str)
    ]


def _registers_no_workspace() -> bool:
    """Whether the workspace registry was read and holds no workspace; an
    unreadable registry is not known to be empty."""
    from daecore.server.scoping import load_registry_or_none

    try:
        registry = load_registry_or_none()
    except Exception:  # noqa: BLE001 - a registry that cannot be read leaves health as it was
        return False
    return registry is not None and not registry.workspaces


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
        conn = connections.open_db_readonly(resolved_index_path, allow_wal=True, metadata_only=True)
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


def _shown(result: PendingToolResult, telemetry: bool) -> PendingToolResult:
    if not telemetry:
        for key in TELEMETRY:
            result.packet.pop(key, None)
    return result


@mcp_tool_guard('health')
def health(
    telemetry: Annotated[bool, Field(description=(
        "Add the operator's figures: recent call latency (`performance`), `faults`, disk `storage`, search "
        '`capacity` and the `index` generation. Omit for the report an agent acts on.'
    ))] = False,
    ctx: Context | None = None,
) -> HealthPacket:
    """Report Daecore's own operational state: readiness, counts, backlog, models and problems found.

    Use when retrieval is unexpectedly empty, incomplete, slow or refused, or
    a write could not confirm its outcome. It is not a routine check or a
    prerequisite for recall, and a healthy report does not prove that
    relevant evidence exists. Read-only; no model runs.

    `outcome` is `healthy`, `degraded`, or `unavailable` when neither memory
    nor the source index can serve, with `notices` naming each problem.
    `readiness` says whether memory and the source index can serve;
    `content` counts current memories and the source passages recall can
    return, archived ones apart; `memory_search` shows search updates still
    pending or failed, while its consistency is not verified here; `models`
    names the configured routes, not a fresh inference test. `citations`
    counts document citations stale or unresolved for 30 days
    (`stale_for_30_days`) among those the index has judged (`checked`), only
    as far as this reader may see them. `archive` lists, for each enabled
    workspace that has any, the archived documents and passages current
    recall leaves out; an empty list means none. A block that could not be
    read is left out rather than guessed, and a count that could not be read
    is null. The operator's latency, fault, disk, capacity and index figures
    appear only with `telemetry`.

    `fetch_stats` counts the memory and source population; the operator's
    `daecore doctor` checks integrity.
    """
    captured = getattr(read_posture.current(), 'captured_health', None)
    if captured is not None:
        # An update window serves the report its view captured when it opened.
        return _shown(deepcopy(captured), telemetry)

    from daecore.observability.rolling import FAULTS, health_windows
    from daecore.security.lock_state import snapshot as lock_snapshot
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
    memory_only = _registers_no_workspace()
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
        try:
            profile = profiles.read_index_profile(config.index_path)
            index_state = ('building' if get_context().index_build_in_progress()
                           else 'ready' if profile.exists else 'missing')
            if profile.exists and (profile.schema_version != str(schema.SCHEMA_VERSION)
                                   or profile.corpus_chunk_count is None):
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
    memory_search = {'pending_updates': pending, 'failed_updates': failed, 'consistency': 'not_checked'}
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
        'models': {}, 'selector': {'state': 'unavailable'},
        'storage': disk_counts, 'performance': health_windows(), 'faults': FAULTS.snapshot(),
    }
    packet['faults']['last_at'] = shown_epoch(packet['faults']['last_at'], calendar)
    if not locked.locked:
        from daecore.inference.profile import ModelRole, active_profile, effective_suspect
        from daecore.retrieval.prefix_selection import calibration_status

        active = active_profile()
        suspect = effective_suspect(active) or {}
        groups = {'embedder': (ModelRole.CORPUS_EMBEDDING, ModelRole.QUERY_EMBEDDING),
                  'reranker': (ModelRole.RERANKING,),
                  'classifier': (ModelRole.BULK_CLASSIFICATION, ModelRole.WRITE_CLASSIFICATION)}
        for name, roles in groups.items():
            placements = [active.profile.placement(role) for role in roles]
            packet['models'][name] = {
                'model': placements[0].model_id,
                'state': ('degraded' if any(role.value in suspect for role in roles) else
                          'configured' if any(p.served for p in placements) else 'disabled'),
                'configured_routes': {p.role.value: p.provider for p in placements},
            }
        if active.provenance == 'corrupt' or suspect:
            notices.append({'code': 'execution_profile_degraded',
                            'message': active.detail or 'A model provider is marked degraded.',
                            'action': 'Run daecore doctor for the affected provider and repair.'})
        calibration = calibration_status()
        packet['selector'] = {'state': calibration['status']}
        if calibration.get('reason'):
            packet['selector']['reason'] = calibration['reason']
        if calibration['status'] != 'loaded':
            notices.append({'code': 'calibration_unavailable', 'message': 'Adaptive selection is unavailable; recall uses its fallback.',
                            'action': 'Run daecore doctor.'})

    if profile is not None and profile.exists and index_state != 'unavailable':
        citations = _lasting_stale_citations(profile.resolved_index_path)
        if citations is not None:
            packet['citations'] = citations
        packet['content']['corpus_chunks'] = _returnable_passages(profile.resolved_index_path)
        archive = _archive_counts(profile.resolved_index_path)
        if archive is not None:
            packet['archive'] = archive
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
    live_rerank = get_context().rerank_degradation()
    if live_rerank is not None and packet['models'].get('reranker'):
        packet['models']['reranker']['state'] = 'degraded'
        notices.append({'code': str(live_rerank.code), 'message': str(live_rerank.message)})
    if packet['performance']['rerank_attempts']['objective']['breached']:
        if packet['models'].get('reranker', {}).get('state') == 'configured':
            packet['models']['reranker']['state'] = 'recent_degradation'
        notices.append({'code': 'rerank_degradation_objective_breached',
                        'message': 'Repeated recent reranker attempts degraded.', 'action': 'Run daecore doctor.'})
    if notices:
        packet['notices'] = notices
    # A memory-only setup's missing index degrades nothing, yet it serves nothing either.
    index_expected = index_state == 'ready' or memory_only and index_state == 'missing'
    if memory_only and index_state == 'missing':
        packet['content']['corpus_chunks'] = 0  # No workspace, so no passage recall can return.
    packet['outcome'] = ('unavailable' if memory_state != 'ready' and index_state != 'ready' else
                         'degraded' if notices or not index_expected or memory_state != 'ready' else 'healthy')
    readiness = HealthReadiness(memory=memory_state, index=index_state,
                                chunk_count=profile.chunk_count if index_state in {'ready', 'building'} and profile is not None else 0)
    return _shown(PendingToolResult(packet, meta={HEALTH_READINESS_META_KEY: readiness.as_metadata()}), telemetry)
