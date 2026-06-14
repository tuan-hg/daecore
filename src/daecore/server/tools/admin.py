"""Admin MCP tools: health, flag_conflict, resolve_conflict, refresh_archive.

Patchable parent-module helpers (_get_config, _wrap_with_banner, etc.) are
resolved through the module at call time so patch.object(server, ...) in tests
works correctly. The @mcp.tool() decorator fires at import time using the `mcp`
instance created early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import time
from pathlib import Path

from mcp.server.fastmcp import Context

from daecore import envconf
from daecore.humanize import format_duration_ms_with_seconds
from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META
from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard

_VALID_RESOLUTIONS = ('canonical_stale', 'memory_outdated', 'both_valid')

_RESOLUTION_CONFIDENCE_DELTA = {
    'canonical_stale': +0.05,
    'memory_outdated': -0.10,
    'both_valid': 0.0,
}


def _format_duration_ms(raw: str | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


@mcp.tool()
@mcp_tool_guard('health')
def health(ctx: Context | None = None) -> str:
    """Diagnostic snapshot: chunk count, embedder, schema, fusion, per-source breakdown.

    **Call when:** debugging unexpected retrieval behaviour ("why is recall
    returning nothing?", "is the index even built?") — health surfaces the
    state Daecore is operating against without rebuilding anything.
    """
    from pathlib import Path

    import daecore.server as _s
    from daecore import storage

    _s._check_mcp_rate_limit('health', ctx)
    t0 = time.perf_counter()
    config = _s._get_config()
    building = _s.index_build_in_progress()
    if not Path(config.index_path).exists():
        body = (
            f"index missing at {config.index_path}\n"
            + ("first build in progress — serving empty until ready\n" if building
               else "call refresh_archive() to build it")
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return _s._wrap_with_banner(
            'health',
            body,
            0,
            elapsed_ms,
            count_label=('chunk', 'chunks'),
        )
    conn = storage.open_db(str(config.index_path))
    try:
        chunk_count = storage.get_chunk_count(conn)
        embedder_model = storage.get_meta(conn, 'embedder_model') or '?'
        embedder_dim = storage.get_meta(conn, 'embedder_dim') or '?'
        schema_version = storage.get_meta(conn, 'schema_version') or '?'
        indexed_at = storage.get_meta(conn, 'indexed_at')
        last_index_duration_ms = storage.get_meta(conn, LAST_INDEX_DURATION_MS_META)
        rows = conn.execute(
            "SELECT source, COUNT(*) AS n FROM chunks GROUP BY source ORDER BY n DESC"
        ).fetchall()
        per_source = '\n'.join(f"  {r['source']:>16s}: {r['n']}" for r in rows)
    finally:
        conn.close()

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

    memory_block = _s._memory_health_block(config)
    body = (
        f"daecore health\n"
        f"  index_path:    {config.index_path}\n"
        f"  config:        {config.config_path or '(default)'}\n"
        f"  chunk_count:   {chunk_count}\n"
        f"  index_status:  {'building (first index in progress)' if building else 'ready'}\n"
        f"  embedder:      {embedder_model} (dim={embedder_dim})\n"
        f"  reranker:      {config.reranker_model}\n"
        f"  schema_version: {schema_version}\n"
        f"  fusion:        {config.fusion.mode} (alpha={config.fusion.alpha})\n"
        f"  indexed_at:    {human}\n"
        f"  last_index_duration: {_format_duration_ms(last_index_duration_ms)}\n"
        f"{memory_block}\n"
        f"  per source:\n{per_source}"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return _s._wrap_with_banner(
        'health',
        body,
        chunk_count,
        elapsed_ms,
        count_label=('chunk', 'chunks'),
    )


@mcp.tool()
@mcp_tool_guard('flag_conflict')
def flag_conflict(
    memory_record_id: str,
    canonical_chunk_id: str,
    note: str,
    ctx: Context | None = None,
) -> str:
    """Flag a generated memory as conflicting with a canonical corpus chunk.

    **Intent it answers:** "while reading the memory + canonical packet
    just returned, they contradict each other on the same topic
    — record this so a human-review pipeline can resolve it."

    **Use when:** an agent surfaces a memory record (via `recall_memory`
    or `brief`) alongside a canonical chunk and observes
    that they make incompatible claims about the same topic. Detection
    is agent-side by design (per ADR Decision 4) — there is no oracle
    that distinguishes "memory is stale" from "canonical is stale";
    flagging defers the call to human review.

    **Trust model:** the memory record is NOT deleted. Canonical may
    itself be stale; the conflict is informational. Only the record's
    `conflict_count` is incremented (existing field) and a
    `MemoryEvent` of type `conflict_with_canonical` is appended to
    `events.jsonl` with the canonical chunk id, the agent's note, and
    server-stamped `agent_runtime` / `agent_session`. Strength /
    state / content remain untouched.

    **Sidecar — not a deletion tool.** Resolution happens elsewhere
    (manual review, future promote-to-canonical CLI). This tool only
    records the disagreement in a findable place.

    Args:
        memory_record_id: id of the conflicting memory record (e.g.,
            `mem_abc123…`). Returned as `memory_id` in `recall_memory`
            results.
        canonical_chunk_id: identifier of the canonical chunk that
            disagrees. Free-form string — typically the `chunk_id` from
            a `recall_<source>` result. Stored as-is in the event
            metadata; recall-side rendering owns the format.
        note: short free-form explanation (1-3 sentences) capturing
            what the contradictory claims are. Visible to the
            human-review pipeline.

    Returns: a confirmation body with the event id and the record's
    new `conflict_count`.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.memory.schema import MemoryEvent, MemoryEventType, utc_now

    _s._check_mcp_rate_limit('flag_conflict', ctx)
    if not memory_record_id or not isinstance(memory_record_id, str):
        return "ERROR: memory_record_id must be a non-empty string."
    if not canonical_chunk_id or not isinstance(canonical_chunk_id, str):
        return "ERROR: canonical_chunk_id must be a non-empty string."
    if not note or not isinstance(note, str):
        return "ERROR: note must be a non-empty string explaining the conflict."

    config = _s._get_config()
    store = MemoryStore(config)
    record = store.get(memory_record_id)
    if record is None:
        return f"ERROR: memory record {memory_record_id!r} not found."

    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    now = utc_now()
    record.conflict_count += 1
    record.updated_at = now
    store.save_record(record)
    store.append_event(MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CONFLICT_WITH_CANONICAL,
        created_at=now,
        reason=note[:200],
        metadata={
            'canonical_chunk_id': canonical_chunk_id,
            'note': note,
            'agent_runtime': agent_runtime,
            'agent_session': agent_session,
        },
    ))

    body = (
        f"Flagged conflict on memory `{record.id}` vs canonical `{canonical_chunk_id}`\n"
        f"  conflict_count: {record.conflict_count}\n"
        f"  flagged_by: {agent_runtime}\n"
        f"  note: {note[:120] + ('…' if len(note) > 120 else '')}"
    )
    return _s._wrap_with_banner(
        'flag_conflict',
        body,
        hits=1,
        ms=None,
        count_label=('conflict', 'conflicts'),
    )


@mcp.tool()
@mcp_tool_guard('resolve_conflict')
def resolve_conflict(
    memory_record_id: str,
    resolution: str,
    note: str,
    ctx: Context | None = None,
) -> str:
    """Close the loop on a flagged memory ↔ canonical conflict.

    **Intent it answers:** "a memory ↔ canonical conflict was flagged
    earlier (or just observed); the correct side is now verified — the
    system should absorb that signal."

    **Trust model — agent proposes, lifecycle disposes.** This tool
    does NOT directly mutate the record's lifecycle state. It nudges
    `confidence` (which feeds `search_memory`'s composite score, weight
    0.15) and increments `conflict_count`; the existing decay +
    distinct-queries promotion machinery absorbs the gradient. A
    wrong agent call is recoverable — subsequent recalls that surface
    the memory will pull confidence back up via the natural scoring
    path. Hard state transitions are reserved for the canonical
    `apply_agent_resolution` workflow (which requires a confidence
    threshold and explicit decision packet).

    **Auto-heal mechanics:**
      - `canonical_stale`: confidence +0.05 (capped at 1.0). The memory
        survived a verification challenge — positive signal feeding the
        promotion gate. Out-of-band: human updates canonical doc.
      - `memory_outdated`: confidence -0.10 (floored at 0.0). The
        record ranks lower in subsequent recalls; if not re-recalled
        with high relevance it eventually decays via half-life. If the
        agent's call was wrong, future recalls re-rank it back up.
      - `both_valid`: no confidence change. Pure annotation that the
        disagreement is contextual.

    All three emit a `MemoryEvent type='conflict_resolved'` with
    metadata: `resolution`, `note`, `agent_runtime`, `agent_session`,
    `prior_confidence`, `new_confidence`. Telemetry over time exposes
    patterns ("60% of conflicts resolve `canonical_stale` on this
    corpus") that a future human-review or heuristic pass can act on.

    Args:
        memory_record_id: id of the memory record being resolved
            (e.g., `mem_abc123…`).
        resolution: one of `canonical_stale` / `memory_outdated` /
            `both_valid`. See behaviour table above.
        note: 1-3 sentence explanation of WHY the disposition is what
            it is (what evidence the agent relied on). Visible to the
            review pipeline.

    Returns: a confirmation body with the disposition, prior/new
    confidence, and the record's `conflict_count` after the bump.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.memory.schema import MemoryEvent, MemoryEventType, utc_now

    _s._check_mcp_rate_limit('resolve_conflict', ctx)
    if not memory_record_id or not isinstance(memory_record_id, str):
        return "ERROR: memory_record_id must be a non-empty string."
    if not resolution or not isinstance(resolution, str):
        return "ERROR: resolution must be a non-empty string."
    if resolution not in _VALID_RESOLUTIONS:
        return (
            f"ERROR: resolution must be one of {list(_VALID_RESOLUTIONS)}, "
            f"got {resolution!r}."
        )
    if not note or not isinstance(note, str):
        return "ERROR: note must be a non-empty string explaining the resolution."

    config = _s._get_config()
    store = MemoryStore(config)
    record = store.get(memory_record_id)
    if record is None:
        return f"ERROR: memory record {memory_record_id!r} not found."

    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    now = utc_now()
    prior_confidence = record.confidence
    delta = _RESOLUTION_CONFIDENCE_DELTA[resolution]
    record.confidence = max(0.0, min(1.0, record.confidence + delta))
    record.conflict_count += 1
    record.updated_at = now
    store.save_record(record)
    store.append_event(MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CONFLICT_RESOLVED,
        created_at=now,
        reason=note[:200],
        metadata={
            'resolution': resolution,
            'note': note,
            'agent_runtime': agent_runtime,
            'agent_session': agent_session,
            'prior_confidence': prior_confidence,
            'new_confidence': record.confidence,
        },
    ))

    body = (
        f"Resolved conflict on memory `{record.id}` as `{resolution}`\n"
        f"  confidence: {prior_confidence:.3f} → {record.confidence:.3f}\n"
        f"  conflict_count: {record.conflict_count}\n"
        f"  resolved_by: {agent_runtime}\n"
        f"  note: {note[:120] + ('…' if len(note) > 120 else '')}"
    )
    return _s._wrap_with_banner(
        'resolve_conflict',
        body,
        hits=1,
        ms=None,
        count_label=('resolution', 'resolutions'),
    )


@mcp.tool()
@mcp_tool_guard('refresh_archive')
def refresh_archive(ctx: Context | None = None) -> str:
    """Re-parse and re-embed all source documents per the loaded daecore.toml.

    **Call when:** sources are known to have changed (you just edited a lessons
    file, ran a doc-generation script, etc.) and you want subsequent recalls
    to see the new content. Runs incrementally via the content-hash cache —
    only changed chunks re-embed.

    Most sessions should NOT need this while live reindex is running. Normal
    read tools serve the last usable snapshot when stale; they do not trigger
    rebuild work. Manual refresh is the escape hatch for out-of-band edits.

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
    from daecore.config import load_config
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.server import _state
    from daecore.server import cache as server_cache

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
    with _s._singleton_lock:
        _state._config = load_config()
        _state._model = None
        _state._stale_check_done = False

    swapped = _s._background_rebuild_and_swap()
    config = _state._config
    if config is None:  # pragma: no cover - defensive
        config = load_config()
        _state._config = config

    count = 0
    if swapped:
        with _s._singleton_lock:
            _state._searcher = SemanticSearcher(
                str(config.index_path),
                embedder_model=config.embedder_model,
                reranker_model=config.reranker_model,
            )
            _state._stale_check_done = True
    if Path(config.index_path).exists():
        conn = storage.open_db(str(config.index_path))
        try:
            count = storage.get_chunk_count(conn)
        finally:
            conn.close()

    with _s._singleton_lock:
        _s._cache_clear()
        if swapped:
            server_cache.mark_index_refreshed(config.index_path)
            _s._CACHE_INDEX_MTIME = server_cache.index_mtime()
            body = f"Refreshed {count} chunks. Index at {config.index_path}"
        else:
            body = (
                f"Refresh did not swap a rebuilt index; existing index remains "
                f"at {config.index_path} ({count} chunks)."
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
    ``scope='active'`` / ``workspaces='active'`` recalls — and, when the operator
    set ``[recall.cross_workspace] default = "active"``, bare recalls — to narrow
    the CORPUS to one workspace. Reversible and idempotent: re-run any time, or
    pass a different id to switch.

    Memory recall is unaffected by the active workspace in this release
    (cross-workspace memory stays visible; per-workspace memory isolation is the
    multi-client track). Single-repo installs have no registry — nothing to set.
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

    write_active_workspace(entry.workspace_id)
    body = (
        f"Active workspace set to {entry.display_name} ({entry.workspace_id}). "
        "scope='active' recalls now narrow the corpus to this workspace."
    )
    return _s._wrap_with_banner(
        'set_active_workspace',
        body,
        hits=1,
        ms=None,
        count_label=('workspace', 'workspaces'),
    )
