"""Admin MCP tool: health.

Patchable parent-module helpers (_get_config, _wrap_with_banner, etc.) are
resolved through the module at call time so patch.object(server, ...) in tests
works correctly. The @mcp.tool() decorator fires at import time using the `mcp`
instance created early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import time

from mcp.server.mcpserver import Context

from daecore.health_readiness import (
    HEALTH_READINESS_META_KEY,
    HealthReadiness,
)
from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.packets import HealthPacket, envelope, tool_result
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.term import format_duration_ms_with_seconds


def _format_duration_ms(raw: str | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


def _as_int(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _with_readiness(body: str, readiness: HealthReadiness, packet: HealthPacket):
    """Return the human report as text, the typed packet as structured content,
    and the schema-1 readiness block in result metadata for install.

    An SDK too old to express result metadata is not silently tolerated:
    install validates the metadata block and fails readiness without it, and a
    readiness answer nobody can verify is worse than a loud one.
    """
    return tool_result(body, packet, meta={HEALTH_READINESS_META_KEY: readiness.as_metadata()})


def _disk(path) -> dict:
    try:
        import shutil

        usage = shutil.disk_usage(str(path))
        return {'free_bytes': int(usage.free), 'total_bytes': int(usage.total)}
    except OSError:
        return {'free_bytes': None, 'total_bytes': None}


def _health_packet(*, overall: str, readiness: HealthReadiness, components: dict, identity: dict | None = None,
                   population: dict | None = None, caches: dict | None = None, capacity: dict | None = None,
                   insights: list | None = None, duration_ms: float) -> HealthPacket:
    """One diagnosis that ran is ``ok``; what it found is the ``outcome``."""
    from daecore.observability.rolling import FAULTS, health_windows

    identity = dict(identity or {})
    population = dict(population or {})
    return {
        **envelope('health', outcome=overall, duration_ms=duration_ms),
        'readiness': {'memory': readiness.memory, 'index': readiness.index, 'chunk_count': readiness.chunk_count},
        'components': components,
        'identity': {'generation': _as_int(identity.get('generation')),
                     'schema_version': _as_int(identity.get('schema_version')),
                     'index_config_hash': identity.get('index_config_hash'), 'embedder': identity.get('embedder'),
                     'reranker': identity.get('reranker'), 'dense_strategy': identity.get('dense_strategy'),
                     'calibration': identity.get('calibration')},
        'population': {'chunk_count': int(population.get('chunk_count') or 0),
                       'sources': {str(k): int(v) for k, v in (population.get('sources') or {}).items()}},
        'caches': caches, 'capacity': capacity, 'windows': health_windows(), 'faults': FAULTS.snapshot(),
        'insights': list(insights or []),
    }


def _render_source_counts(
    source_counts: dict[str, int], *, limit: int = 20,
) -> str:
    """Render a bounded, content-free source breakdown for MCP health."""
    ordered = sorted(
        source_counts.items(), key=lambda item: (-item[1], item[0]),
    )
    shown = ordered[:limit]
    lines = [f"  {source:>16s}: {count}" for source, count in shown]
    hidden = ordered[limit:]
    if hidden:
        lines.append(
            f"  {'other sources':>16s}: {sum(count for _source, count in hidden)} "
            f"across {len(hidden)} other sources"
        )
    return '\n'.join(lines)


@mcp.tool()
@mcp_tool_guard('health')
def health(ctx: Context | None = None) -> HealthPacket:
    """Check Daecore readiness when missing or unexpected results need diagnosis.

    **Call when:** debugging unexpected retrieval behaviour ("why is recall
    returning nothing?", "is the index even built?") — health surfaces the
    state Daecore is operating against without rebuilding anything.
    Takes no arguments and changes no configuration. It is not a prerequisite
    for ordinary reads and does not answer the underlying evidence question.
    Use reported readiness or coverage gaps to explain limits; do not treat
    a healthy index or a successful call as proof that no relevant memory exists.
    """

    import daecore.server as _s
    from daecore import storage
    from daecore.retrieval.capacity import assess_capacity

    t0 = time.perf_counter()
    config = _s._get_config()
    from daecore.security.lock_state import snapshot as lock_snapshot

    locked = lock_snapshot()
    if locked.locked:
        body = (
            'daecore health\n'
            '  locked:        true\n'
            '  content_plane: unavailable\n'
            f'  reason:        {locked.reason or "master key unavailable"}\n'
            '  recovery:      check the OS keychain, then run `daecore doctor`'
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        # A locked store has no readable memory and cannot speak for its
        # index either way — the readiness block says exactly that instead of
        # implying a missing index.
        readiness = HealthReadiness(memory='locked', index='unavailable', chunk_count=0)
        return _with_readiness(
            _s._wrap_with_banner(
                'health', body, 0, elapsed_ms, count_label=('chunk', 'chunks'),
            ),
            readiness,
            _health_packet(overall='unavailable', readiness=readiness, components={
                'index': {'state': 'unavailable', 'path': None, 'generation': None, 'schema_version': None,
                          'indexed_at': None, 'chunk_count': 0},
                'memory': {'state': 'locked'},
                'storage': {'state': 'locked', 'index_path': None, 'free_bytes': None, 'total_bytes': None,
                            'reason': locked.reason or 'master key unavailable'},
            }, insights=[{'code': 'store_locked', 'severity': 'failed',
                          'action': 'check the OS keychain, then run `daecore doctor`'}], duration_ms=elapsed_ms),
        )
    building = _s.index_build_in_progress()
    profile = storage.read_index_profile(config.index_path)
    resolved_index_path = profile.resolved_index_path
    if not profile.exists:
        memory = _s._memory_health_block(config)
        body = (
            f"index missing at {resolved_index_path}\n"
            + ("first build in progress — serving empty until ready\n" if building
               else "run `daecore refresh` to build it\n")
            + memory.text
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        readiness = HealthReadiness(
            memory=memory.posture,
            index='building' if building else 'missing',
            chunk_count=0,
        )
        return _with_readiness(
            _s._wrap_with_banner(
                'health',
                body,
                0,
                elapsed_ms,
                count_label=('chunk', 'chunks'),
            ),
            readiness,
            _health_packet(overall='degraded' if building else 'unavailable', readiness=readiness, components={
                'index': {'state': 'building' if building else 'missing', 'path': str(resolved_index_path),
                          'generation': None, 'schema_version': None, 'indexed_at': None, 'chunk_count': 0},
                'memory': {'state': memory.posture},
                'storage': {'state': 'ready', 'index_path': str(resolved_index_path), 'reason': None,
                            **_disk(resolved_index_path.parent)},
            }, insights=[] if building else [{'code': 'index_missing', 'severity': 'failed',
                                              'action': 'run `daecore refresh` to build the index'}],
                duration_ms=elapsed_ms),
        )
    chunk_count = profile.chunk_count
    embedder_model = profile.embedder_model or '?'
    embedder_dim = profile.embedder_dim or '?'
    schema_version = profile.schema_version or '?'
    config_hash = profile.index_config_hash or '(unstamped)'
    indexed_at = profile.indexed_at
    last_index_duration_ms = profile.last_index_duration_ms
    per_source = _render_source_counts(profile.source_counts)

    if indexed_at:
        try:
            ago = time.time() - float(indexed_at)
            human = (
                f"{int(ago)}s ago" if ago < 60 else
                f"{int(ago/60)}m ago" if ago < 3600 else
                f"{int(ago/3600)}h ago" if ago < 86400 else
                f"{int(ago/86400)}d ago"
            )
        except ValueError:
            human = '?'
    else:
        human = '?'

    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    memory = _s._memory_health_block(config)
    index_base_line = (
        f"  index_base:    {config.index_path}\n"
        if profile.generation is not None
        else ''
    )
    from daecore.retrieval.dense import capacity_snapshot

    capacity = assess_capacity(chunk_count, observation=capacity_snapshot(getattr(_s._state._searcher, '_dense_cache_owner', None)))
    scale_line = (
        f"  capacity:      {capacity.state} — {capacity.notice}\n"
        if capacity.notice is not None
        else f"  capacity:      {capacity.state}\n"
    ) + (
        f"  dense_strategy: {capacity.strategy} (verified through "
        f"{capacity.verified_max_chunks or 'unset'}, designed through {capacity.design_max_chunks or 'unset'} chunks)\n"
    )
    from daecore.retrieval.dense import DENSE_CACHE
    from daecore.retrieval.prefix_selection import calibration_status
    from daecore.retrieval.query_cache import QUERY_EMBEDDINGS

    cache = QUERY_EMBEDDINGS.snapshot()
    dense_cache = DENSE_CACHE.snapshot()
    calibration = calibration_status()
    calibration_line = calibration['status']
    if calibration.get('reason'):
        calibration_line += ' — ' + calibration['reason']
    body = (
        f"daecore health\n"
        f"  index_path:    {resolved_index_path}\n"
        f"{index_base_line}"
        f"  generation:    {profile.generation if profile.generation is not None else 'legacy'}\n"
        f"  config:        {config.config_path or '(default)'}\n"
        f"  chunk_count:   {chunk_count}\n"
        f"  index_status:  {'building (first index in progress)' if building else 'ready'}\n"
        f"  embedder:      {embedder_model} (dim={embedder_dim})\n"
        f"  index_config_hash: {config_hash}\n"
        f"  reranker:      {config.reranker_model}\n"
        f"  calibration_asset: {calibration_line}\n"
        f"  schema_version: {schema_version}\n"
        "  fusion:        reciprocal rank fusion\n"
        f"  indexed_at:    {human}\n"
        f"  last_index_duration: {_format_duration_ms(last_index_duration_ms)}\n"
        f"{scale_line}"
        f"  query_cache:   {cache['hits']} hits, {cache['misses']} misses, "
        f"{cache['coalesced']} shared loads, {cache['evictions']} evictions, "
        f"{cache['invalidations']} invalidations, {cache['bypasses']} bypasses, {cache['bytes']} bytes\n"
        f"  dense_cache:   {dense_cache['hits']} hits, {dense_cache['misses']} misses, "
        f"{dense_cache['coalesced']} shared loads, {dense_cache['evictions']} evictions, "
        f"{dense_cache['bytes']} of {dense_cache['capacity_bytes']} bytes\n"
        f"{memory.text}\n"
        f"  per source:\n{per_source}"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    from daecore.observability.rolling import RERANK_ATTEMPTS, rerank_degraded_count
    from daecore.retrieval.candidate_cache import ACTIVITY_BODIES, FIRST_STAGE, RERANK_SCORES

    reranks = RERANK_ATTEMPTS.snapshot()
    rerank_degraded = rerank_degraded_count(reranks)
    insights = []
    if calibration['status'] == 'rejected':
        insights.append({'code': 'calibration_rejected', 'severity': 'attention', 'evidence': calibration.get('reason'),
                         'action': 'reinstall the release package; recall serves uncalibrated top-3 meanwhile'})
    if capacity.state == 'capacity_blocked':
        insights.append({'code': 'capacity_blocked', 'severity': 'attention', 'evidence': capacity.as_dict(),
                         'action': 'reduce the served population or raise the code budget; dense reloads every query'})
    if rerank_degraded > 1:
        insights.append({'code': 'rerank_degradation_objective_breached', 'severity': 'attention',
                         'evidence': reranks, 'action': 'review the last 1,000 rerank attempts; run `daecore doctor` for current faults'})
    indexed_at_epoch = _as_float(indexed_at)
    components = {
        'index': {'state': 'building' if building else 'ready', 'path': str(resolved_index_path),
                  'generation': _as_int(profile.generation), 'schema_version': _as_int(profile.schema_version),
                  'indexed_at': indexed_at_epoch, 'chunk_count': chunk_count},
        'corpus': {'state': 'ready' if chunk_count else 'empty', 'chunk_count': chunk_count,
                   'sources': len(profile.source_counts)},
        'memory': {'state': memory.posture},
        'embedder': {'state': 'configured', 'model': profile.embedder_model, 'dimension': _as_int(profile.embedder_dim)},
        'reranker': {'state': 'degraded' if rerank_degraded > 1 else 'configured', 'model': config.reranker_model,
                     'attempts': int(reranks['count']), 'degraded': int(rerank_degraded)},
        'classifier': {'state': 'configured', 'bundle': getattr(CLASSIFIER_BUNDLE, 'bundle_id', None)},
        'selector': {'state': calibration['status'], 'mappings': _as_int(calibration.get('mappings')),
                     'reason': calibration.get('reason')},
        'storage': {'state': 'ready', 'index_path': str(resolved_index_path), 'reason': None,
                    **_disk(resolved_index_path.parent)},
        'freshness': {'state': 'ready', 'indexed_at': indexed_at_epoch,
                      'last_index_duration_ms': _as_float(last_index_duration_ms)},
        'scale': {'state': capacity.state, 'strategy': capacity.strategy,
                  'verified_max_chunks': capacity.verified_max_chunks,
                  'design_max_chunks': capacity.design_max_chunks},
    }
    overall = 'degraded' if insights or building or memory.posture != 'ready' else 'healthy'
    readiness = HealthReadiness(
        memory=memory.posture,
        index='building' if building else 'ready',
        # The same count the text above prints. A first build still serves
        # empty, but that is what the `building` posture says; zeroing the
        # count here would make the two surfaces of one observation
        # disagree, and `index_populated` already refuses to call a
        # building index a corpus.
        chunk_count=chunk_count,
    )
    return _with_readiness(
        _s._wrap_with_banner(
            'health',
            body,
            chunk_count,
            elapsed_ms,
            count_label=('chunk', 'chunks'),
        ),
        readiness,
        _health_packet(
            overall=overall, readiness=readiness, components=components,
            identity={'generation': profile.generation, 'schema_version': profile.schema_version,
                      'index_config_hash': profile.index_config_hash, 'embedder': profile.embedder_model,
                      'reranker': config.reranker_model, 'dense_strategy': capacity.strategy,
                      'calibration': calibration['status']},
            population={'chunk_count': chunk_count, 'sources': dict(sorted(profile.source_counts.items()))},
            caches={'query_vectors': cache, 'dense': dense_cache,
                    'first_stage': FIRST_STAGE.snapshot(), 'rerank_scores': RERANK_SCORES.snapshot(),
                    'activity_bodies': ACTIVITY_BODIES.snapshot()},
            capacity=capacity.as_dict(), insights=insights, duration_ms=elapsed_ms,
        ),
    )
