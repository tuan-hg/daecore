"""Compact MCP health: current serving facts, not a second Doctor report."""
from __future__ import annotations

from dataclasses import asdict

from mcp.server.mcpserver import Context

from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness
from daecore.server import mcp
from daecore.server.notices import tool_notice
from daecore.server.packets import HealthPacket, PendingToolResult, envelope
from daecore.server.tool_runtime import mcp_tool_guard


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


@mcp.tool(structured_output=False)
@mcp_tool_guard('health')
def health(ctx: Context | None = None) -> HealthPacket:
    """Diagnose readiness, model routes, counts, backlog, latency and faults.

    Use when retrieval is unexpectedly empty, incomplete or slow. This is a
    read-only serving snapshot, not a prerequisite for ordinary recall and
    not proof that no relevant evidence exists. Configured model routes do
    not claim a fresh inference test. Memory-search consistency is explicitly
    unverified here; use daecore doctor --deep for integrity checks and
    daecore reports stats for source breakdowns.
    """
    import daecore.server as server
    from daecore import storage
    from daecore.observability.rolling import FAULTS, health_windows
    from daecore.security.lock_state import snapshot as lock_snapshot

    config = server._get_config()
    notices = []
    profile = None
    memory_counts = {}
    memory_state, index_state = 'unavailable', 'unavailable'
    locked = lock_snapshot()
    if locked.locked:
        memory_state = 'locked'
        notices.append({'code': 'store_locked', 'message': locked.reason or 'The memory store is locked.',
                        'action': 'Check the OS keychain, then run daecore doctor.'})
    else:
        memory = server._memory_health_block()
        memory_state, memory_counts = memory.posture, memory.counts
        if memory.error:
            notices.append({**tool_notice('memory_store_unavailable', reason=memory.error),
                            'action': 'Run daecore doctor --deep.'})
        try:
            profile = storage.read_index_profile(config.index_path)
            index_state = ('building' if server.index_build_in_progress()
                           else 'ready' if profile.exists else 'missing')
            if profile.exists and (profile.schema_version != str(storage.SCHEMA_VERSION)
                                   or profile.corpus_chunk_count is None):
                index_state = 'unavailable'
                notices.append({'code': 'index_schema_mismatch',
                                'message': 'The index needs rebuilding for the current runtime.',
                                'action': 'Run daecore refresh --all.'})
            if not profile.exists and index_state != 'building':
                notices.append({'code': 'index_missing', 'message': 'No corpus index is available.',
                                'action': 'Run daecore refresh.'})
        except Exception as exc:  # Index failure must not hide canonical memory readiness.
            notices.append({**tool_notice('corpus_index_unavailable', reason=f'{type(exc).__name__}: {exc}'),
                            'action': 'Run daecore doctor --deep.'})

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
                        'action': 'Run daecore doctor --deep.'})
    if memory_counts.get('held_records'):
        memory_search['held_records'] = memory_counts['held_records']
        notices.append(tool_notice('memory_record_unreadable'))

    packet = {
        **envelope('health', outcome='healthy', duration_ms=0),
        'readiness': {'memory': memory_state, 'index': index_state},
        'content': {'corpus_chunks': profile.corpus_chunk_count if profile is not None else None,
                    'current_memories': memory_counts.get('current_memories')},
        'memory_search': memory_search,
        'models': {}, 'selector': {'state': 'unavailable'},
        'storage': disk_counts, 'performance': health_windows(), 'faults': FAULTS.snapshot(),
    }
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

    if profile is not None and profile.exists:
        from daecore.retrieval.capacity import assess_capacity
        from daecore.retrieval.dense import capacity_snapshot

        owner = getattr(server._state._searcher, '_dense_cache_owner', None)
        capacity = assess_capacity(profile.chunk_count, observation=capacity_snapshot(owner))
        packet['capacity'] = asdict(capacity)
        packet['capacity'].pop('chunk_count')
        packet['index'] = {
            'generation': profile.generation,
            'schema_version': _number(profile.schema_version, int),
            'indexed_at': _number(profile.indexed_at, float),
            'last_index_duration_ms': _number(profile.last_index_duration_ms, float),
        }
        if capacity.state == 'capacity_blocked':
            notices.append({'code': 'capacity_blocked', 'message': capacity.notice,
                            'action': 'Reduce the served population or increase the search cache budget.'})
    live_rerank = getattr(server._state._searcher, 'rerank_degradation', None)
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
    packet['outcome'] = ('unavailable' if memory_state != 'ready' and index_state != 'ready' else
                         'degraded' if notices or index_state != 'ready' or memory_state != 'ready' else 'healthy')
    readiness = HealthReadiness(memory=memory_state, index=index_state,
                                chunk_count=profile.chunk_count if index_state in {'ready', 'building'} and profile is not None else 0)
    return PendingToolResult(packet, meta={HEALTH_READINESS_META_KEY: readiness.as_metadata()})
