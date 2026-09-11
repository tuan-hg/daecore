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
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.term import format_duration_ms_with_seconds


def _format_duration_ms(raw: str | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


def _with_readiness(body: str, readiness: HealthReadiness):
    """Return ``body`` carrying ``readiness`` in the MCP result metadata.

    The tool still declares ``-> str``, so ``structured_content`` must keep
    matching that schema — the SDK validates it against the declared output
    model and would reject anything else. The machine block rides in ``_meta``
    instead, where it reaches install without touching the tool's public
    contract or the text a person reads.

    An SDK too old to express result metadata is not silently tolerated:
    install validates this block and fails readiness without it, and a
    readiness answer nobody can verify is worse than a loud one.
    """
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(
        content=[TextContent(type='text', text=body)],
        structured_content={'result': body},
        meta={HEALTH_READINESS_META_KEY: readiness.as_metadata()},
    )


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
def health(ctx: Context | None = None) -> str:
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
        return _with_readiness(
            _s._wrap_with_banner(
                'health', body, 0, elapsed_ms, count_label=('chunk', 'chunks'),
            ),
            HealthReadiness(memory='locked', index='unavailable', chunk_count=0),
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
        return _with_readiness(
            _s._wrap_with_banner(
                'health',
                body,
                0,
                elapsed_ms,
                count_label=('chunk', 'chunks'),
            ),
            HealthReadiness(
                memory=memory.posture,
                index='building' if building else 'missing',
                chunk_count=0,
            ),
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
    from daecore.retrieval.prefix_selection import calibration_status
    from daecore.retrieval.query_cache import QUERY_EMBEDDINGS

    cache = QUERY_EMBEDDINGS.snapshot()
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
        f"{memory.text}\n"
        f"  per source:\n{per_source}"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return _with_readiness(
        _s._wrap_with_banner(
            'health',
            body,
            chunk_count,
            elapsed_ms,
            count_label=('chunk', 'chunks'),
        ),
        HealthReadiness(
            memory=memory.posture,
            index='building' if building else 'ready',
            # The same count the text above prints. A first build still serves
            # empty, but that is what the `building` posture says; zeroing the
            # count here would make the two surfaces of one observation
            # disagree, and `index_populated` already refuses to call a
            # building index a corpus.
            chunk_count=chunk_count,
        ),
    )
