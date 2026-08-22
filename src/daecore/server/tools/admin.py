"""Admin MCP tools: health, refresh_archive, set_active_workspace.

Patchable parent-module helpers (_get_config, _wrap_with_banner, etc.) are
resolved through the module at call time so patch.object(server, ...) in tests
works correctly. The @mcp.tool() decorator fires at import time using the `mcp`
instance created early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import time

from mcp.server.mcpserver import Context

from daecore import envconf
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
    """Diagnostic snapshot: chunk count, embedder, schema, fusion, per-source breakdown.

    **Call when:** debugging unexpected retrieval behaviour ("why is recall
    returning nothing?", "is the index even built?") — health surfaces the
    state Daecore is operating against without rebuilding anything.
    """

    import daecore.server as _s
    from daecore import storage
    from daecore.retrieval.strategy import assess_index_scale

    _s._check_mcp_rate_limit('health', ctx)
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
               else "call refresh_archive() to build it\n")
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
    scale = assess_index_scale(chunk_count)
    scale_line = (
        f"  scale_status:  {scale.status} — {scale.notice}\n"
        if scale.notice is not None
        else f"  scale_status:  {scale.status}\n"
    )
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
        f"  schema_version: {schema_version}\n"
        f"  fusion:        {config.fusion.mode} (alpha={config.fusion.alpha})\n"
        f"  indexed_at:    {human}\n"
        f"  last_index_duration: {_format_duration_ms(last_index_duration_ms)}\n"
        f"{scale_line}"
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


@mcp.tool()
@mcp_tool_guard('refresh_archive')
def refresh_archive(ctx: Context | None = None) -> str:
    """Re-parse and re-embed source documents under the loaded authority.

    **Call when:** sources are known to have changed (you just edited a lessons
    file, ran a doc-generation script, etc.) and you want subsequent recalls
    to see the new content. Runs incrementally via the content-hash cache —
    only changed chunks re-embed.

    Most sessions should NOT need this while automatic source sync is healthy.
    Normal read tools serve the last usable snapshot when stale; they do not
    trigger rebuild work. The operator can run `daecore sync` for a complete
    corpus/native-memory catch-up or `daecore refresh` for an explicit rebuild.

    **Default-off over MCP.** This is the only rebuild/DoS-capable write tool
    exposed to the agent (``set_active_workspace`` also writes, but only flips a
    reversible, idempotent, non-destructive view pointer, so it is ungated). A
    prompt-injected agent could spam rebuilds (DoS) or coerce a
    refresh against an attacker-controlled corpus snapshot. Refuse unless
    the user explicitly opted in via `DAECORE_MCP_ALLOW_REFRESH=1`. CLI
    `daecore refresh` is unaffected — that path runs as the user, not the
    agent.
    """
    import daecore.server as _s
    from daecore import storage
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.server import _state
    from daecore.storage.index_generations import index_exists
    from daecore.workspace.registry import load_registry

    _s._check_mcp_rate_limit('refresh_archive', ctx)
    if not envconf.get('DAECORE_MCP_ALLOW_REFRESH'):
        return (
            'refresh_archive is disabled over MCP by default (write-tool '
            'guard). To enable, set DAECORE_MCP_ALLOW_REFRESH=1 in the '
            'environment that launches the MCP server. Or run '
            '`daecore refresh` from the CLI — that path is always allowed '
            'because it runs as the user, not the agent.'
        )
    t0 = time.perf_counter()
    config = _s._get_config()
    from daecore.server.watcher import _automatic_corpus_config

    build_config = _automatic_corpus_config(config, load_registry())
    if build_config is None:
        body = (
            'Refresh was not started because the configuration requires a '
            'manual hard refresh. Run `daecore refresh` from the CLI.'
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return _s._wrap_with_banner(
            'refresh_archive', body, 0, elapsed_ms,
            count_label=('chunk', 'chunks'),
        )

    # The daemon singleton is process-stable. This override carries only the
    # current corpus policy on top of its boot-pinned runtime settings, so an
    # MCP refresh cannot hot-apply model, fusion, or provider edits.
    swapped = _s._background_rebuild_and_swap(build_config)

    count = 0
    if swapped:
        with _s._singleton_lock:
            _state._searcher = SemanticSearcher(
                str(build_config.index_path),
                embedder_model=build_config.embedder_model,
                reranker_model=build_config.reranker_model,
            )
            _state._stale_check_done = True
    if index_exists(build_config.index_path):
        conn = storage.open_db(str(build_config.index_path))
        try:
            count = storage.get_chunk_count(conn)
        finally:
            conn.close()

    # No singleton lock: the cache clear and index-identity rebind that used to
    # run here were the only shared-state mutations. What is left builds a
    # message from locals, and holding the searcher lock to do that would
    # serialize refresh reporting against live recall for no benefit.
    if swapped:
        body = (
            f"Refreshed {count} chunks. Index at {build_config.index_path}"
        )
    else:
        body = (
            f"Refresh did not swap a rebuilt index; existing index remains "
            f"at {build_config.index_path} ({count} chunks)."
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return _s._wrap_with_banner(
        'refresh_archive',
        body,
        count,
        elapsed_ms,
        count_label=('chunk', 'chunks'),
    )


@mcp.tool()
@mcp_tool_guard('set_active_workspace')
def set_active_workspace(workspace_id: str, ctx: Context | None = None) -> str:
    """Set the active workspace for scoped recall (accepts a workspace id OR display name).

    **Call when:** you are working across several absorbed workspaces and want
    bare or ``workspaces='active'`` recalls to narrow the CORPUS to one
    workspace. The default is strict; ``workspaces='all'`` is the explicit
    merged-corpus posture. Reversible and
    idempotent: re-run any time, or pass a different id to switch.

    Store-owned memory stays installation-global regardless of the active
    workspace; attribution is provenance only. Single-repo installs have no registry —
    nothing to set.
    """
    import daecore.server as _s
    from daecore.workspace.registry import load_registry, write_active_workspace

    _s._check_mcp_rate_limit('set_active_workspace', ctx)
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        return "ERROR: workspace_id must be a non-empty string"
    target = workspace_id.strip()

    try:
        registry = load_registry()
    except ValueError as e:
        return f"ERROR: {e}"
    if registry is None or not registry.workspaces:
        return (
            "ERROR: no workspaces are registered — run `daecore absorb <path>` "
            "first. (Single-repo installs have nothing to switch.)"
        )
    # Resolve by id first, then by display name. The available-set is read from
    # the live registry, never hardcoded.
    entry = registry.get(target)
    if entry is None:
        matches = [w for w in registry.workspaces if w.display_name == target]
        entry = matches[0] if len(matches) == 1 else None
    if entry is None:
        available = ", ".join(
            f"{w.workspace_id} ({w.display_name})" for w in registry.workspaces
        )
        return f"ERROR: unknown workspace {target!r}. Registered: {available}"
    if entry.disabled:
        return (
            f"ERROR: workspace {entry.display_name!r} is disabled — enable it "
            f"with `daecore enable {entry.display_name}` before selecting it."
        )

    write_active_workspace(entry.workspace_id)
    body = (
        f"Active workspace set to {entry.display_name} ({entry.workspace_id}). "
        "workspaces='active' recalls now narrow the corpus to this workspace."
    )
    return _s._wrap_with_banner(
        'set_active_workspace',
        body,
        hits=1,
        ms=None,
        count_label=('workspace', 'workspaces'),
    )
