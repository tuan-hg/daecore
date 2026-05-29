"""Memory MCP tools: recall_memory, remember, prepare_brief, prepare_context, prepare_agent_context.

Patchable parent-module helpers (_embed, _search_source, etc.) are resolved
through the module at call time so patch.object(server, ...) in tests works.
The @mcp.tool() decorator fires at import time using the `mcp` instance created
early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from mcp.server.fastmcp import Context

from daecore.memory.coordinates import EpistemicClass
from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)


def _format_remember_success_body(
    record_id: str,
    wal_record: dict[str, object],
    *,
    tier: str | None,
    resolved_scope: str,
    agent_runtime: str | None,
) -> str:
    types = wal_record.get('types')
    if isinstance(types, list):
        types_text = ', '.join(str(item) for item in types)
    else:
        types_text = str(types or 'observation')

    lines = [
        f"Stored `{record_id}`",
        f"status: candidate | tier: {tier or 'auto'} | types: {types_text}",
        'durability: WAL acknowledged; background flush pending',
        f"scope: {resolved_scope}",
        f"source: {agent_runtime or 'unknown'}",
    ]
    if wal_record.get('_daecore_scanner_flagged'):
        lines.append('scan: flagged for review')
    elif wal_record.get('_daecore_scanner_unavailable'):
        lines.append('scan: unavailable; stored with review marker')
    return '\n'.join(lines)


@mcp.tool(name='daecore_session_token_budget')
@mcp_tool_guard('daecore_session_token_budget')
def daecore_session_token_budget(
    session_id: str = 'unknown',
    context_window_tokens: int = 128000,
    estimated_used_tokens: int = 0,
    ctx: Context | None = None,
) -> dict:
    """Return a lightweight session token-budget suggestion packet."""
    from daecore.server.budget import session_token_budget

    return session_token_budget(
        session_id=session_id,
        context_window_tokens=context_window_tokens,
        estimated_used_tokens=estimated_used_tokens,
    )


@mcp.tool()
@mcp_tool_guard('recall_session_continuation', breach_check=True)
def recall_session_continuation(
    project_id: str,
    since: str | None = None,
    limit: int = 20,
    ctx: Context | None = None,
) -> dict:
    """Schema stub for future cross-session continuation recall.

    The retrieval backend is deferred. This tool registers the stable response
    shape so clients can integrate without depending on the future backend.
    """
    return {
        'schema_version': '1.0',
        'project_id': project_id,
        'since': since,
        'limit': int(limit),
        'items': [],
        'status': 'deferred',
    }


@mcp.tool()
@mcp_tool_guard('prepare_context', breach_check=True)
def prepare_context(
    file_path: str,
    max_results: int = 25,
    ctx: Context | None = None,
) -> str:
    """Pre-load related context across every indexed source for a markdown file.

    **Call when:** about to edit, write, or reason about a doc/spec/recipe —
    `prepare_context` pulls every related entry from every source in one round
    trip, so you start with the full picture instead of finding the relevant
    prior decision halfway through implementation.

    Reads `file_path` from the repo, extracts headings + description-line +
    user-configured pattern matches (e.g. ticket IDs, API endpoints), and
    queries every `[[sources]]` entry with the combined terms. Returns top-K
    matches per source, grouped by source name.

    Args:
        file_path: path relative to repo root (or absolute, must be inside repo).
        max_results: visible cap per source (default 25).
    """
    import daecore.server as _s
    from daecore.observability import query_log

    _s._check_mcp_rate_limit('prepare_context', ctx)
    t0 = time.perf_counter()
    max_results = _s._clamp_max_results(max_results)
    if not isinstance(file_path, str) or not file_path.strip():
        return "ERROR: file_path must be a non-empty string"
    config = _s._get_config()
    resolved = _s._resolve_context_path(file_path, config)
    if isinstance(resolved, str):
        return resolved

    cache_key = ('prepare_context', str(resolved), max_results)
    cached = _s._cache_get(cache_key)
    if cached is not None:
        body, total_hits, all_results = cached
        cache_hit = True
    else:
        content = resolved.read_text(encoding='utf-8', errors='replace')
        meaningful = _s._collect_terms(content, config)
        query_text = ' '.join(meaningful)[:1000] or content[:1000]
        q = _s._embed(query_text)

        source_groups: list[tuple[str, list[dict]]] = []
        for source in config.sources:
            results = _s._search_source(
                query_text, q,
                source_filter=source.name,
                top_k=max_results,
                top_n=max(max_results, 20),
                dense_threshold=0.30,
                reconstitute=source.reconstitute,
            )
            if not results:
                continue
            label = source.name.replace('_', ' ').title()
            source_groups.append((label, results))

        selected_groups = source_groups
        all_results: list[dict] = []
        for _, results in selected_groups:
            all_results.extend(results)
        total_hits = len(all_results)

        parts = [f"## Context for: {Path(file_path).name}\n"]
        if total_hits == 0:
            parts.append('No related context found across indexed sources.')

        for label, results in selected_groups:
            parts.append(f"### Relevant {label} ({len(results)})\n")
            for r in results:
                text_preview = (r.get('text') or '')[:200]
                parts.append(
                    f"- [{_s._score_str(r)}] ({r.get('date', '?')}): "
                    f"{_s._wrap_excerpt(text_preview + '...', r.get('source_path'))}"
                )
            parts.append('')
        body = '\n'.join(parts)
        _s._cache_put(cache_key, body, total_hits, all_results)
        cache_hit = False
    elapsed_ms = (time.perf_counter() - t0) * 1000
    source_count = len(config.sources)
    summary = _s._format_retrieval_summary(
        sources_searched=source_count,
        found=total_hits,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
    )
    metrics = _s._format_retrieval_metrics(
        sources_searched=source_count,
        found=total_hits,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
    )
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    query_log.append_recall(
        tool='prepare_context',
        query=file_path,
        results=all_results or [],
        duration_ms=elapsed_ms,
        cache_hit=cache_hit,
        max_results=max_results,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
    )
    return _s._wrap_with_banner(
        'prepare_context',
        body,
        total_hits,
        elapsed_ms,
        count_label=('context item', 'context items'),
        metrics=metrics,
        summary=summary,
    )


@mcp.tool()
@mcp_tool_guard('recall_memory', breach_check=True)
def recall_memory(
    query: str,
    max_results: int = 20,
    scope: str | None = None,
    include_candidates: bool = True,
    ctx: Context | None = None,
) -> str:
    """Hybrid search over generated adaptive memory (peer source to canonical recalls).

    **Intent it answers:** what has this workspace remembered about <topic>?
    Returns lifecycle-gated memory items with their tier / state / authority
    surfaced, so the calling agent can weigh them against canonical evidence.

    **Use when:** an agent wants memory-specific introspection ("what has been
    learned about X?", "is there an active note on Y?") without going through
    the unified composer. Canonical context is NOT layered in — call
    `prepare_agent_context(query)` instead for canonical + memory in
    one packet with authority precedence rendered.

    **Authority:** results carry `authority='generated_memory'`. Treat as
    *lower-authority* than canonical corpus on conflict. Memory chunks are
    indexed claims that may be outdated or contradicted by canonical sources.

    **State filter:** by default `recall_memory` includes candidates
    so freshly-written memories (which land in `state='candidate'` per
    Decision 3 tiered-trust) can surface and feed the promotion gate
    via `activate(query=)` — without this, the cold-start case where
    the first agent recall after a write would filter out every
    record. The lifecycle scoring already penalises CANDIDATE records
    by -0.14 so they rank lower than ACTIVE / VALIDATED ones; agents
    can read the `state` and `authority` labels on each result.
    Pass `include_candidates=False` to match the stricter
    `prepare_agent_context` gating (e.g., when feeding canonical-
    augmented context to a downstream consumer that should see only
    promoted memories). Overload-flagged memories are always
    suppressed regardless.

    **Scope:** memory is portable across workspaces. By default `recall_memory`
    honours `[scope] mode`: `strict` restricts to the current workspace scope,
    `all` spans every scope, and an explicit `scope=` overrides either mode.
    Scope values are typically git remote URLs like `git@github.com:user/repo.git`.
    Records merged across repos during migration carry alternate scopes; a
    `scope=` filter matches the primary scope OR any alternate.

    Each call activates the returned memories (recall_count++) — recall is
    itself a lifecycle event. Caching is bypassed for the same reason.

    Args:
        query: a natural-language question. Same shape constraints as
            `recall_<source>` tools; dense retrieval works best on
            question-passage shapes.
        max_results: cap on returned memories (default 20).
        scope: optional workspace identifier to filter on. None follows the
            configured scope mode.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.observability import query_log
    from daecore.retrieval.context_composer import retrieve_memory_context

    _s._check_mcp_rate_limit('recall_memory', ctx)
    t0 = time.perf_counter()
    try:
        query = _s._clamp_query(query)
    except ValueError as e:
        return f"ERROR: {e}"
    max_results = _s._clamp_max_results(max_results)

    config = _s._get_config()
    scope_config = getattr(config, 'scope', None)
    scope_mode = getattr(scope_config, 'mode', 'all')
    read_scope = scope
    if read_scope is None and scope_mode == 'strict':
        read_scope = _s._detect_scope(Path(config.repo_root))
    store = MemoryStore(config)
    memory_context = retrieve_memory_context(
        store, query, limit=max_results, scope=read_scope,
        include_candidates=include_candidates,
    )
    items = memory_context.get('items', [])

    try:
        wq = _s._get_write_queue()
        raw_memtable = wq.scan(query, limit=max_results)
        if read_scope is not None:
            filtered = [e for e in raw_memtable if e.get('scope') == read_scope]
        else:
            filtered = _s._scope_filter_memtable_entries(
                raw_memtable,
                scope_mode,
                _s._detect_scope(Path(config.repo_root)),
            )
        seen_ids = {it.get('memory_id') for it in items}
        for row in filtered:
            rid = row.get('chunk_id')
            if not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            items.append({
                'authority': 'generated_memory',
                'memory_id': rid,
                'text': row.get('text') or row.get('content', ''),
                'content': row.get('content', ''),
                'tier': None,
                'state': 'pending',
                'linked_memory_ids': [],
                'composite_score': float(row.get('score', 0.5)),
            })
        items = items[:max_results]
    except Exception as _wal_exc:  # noqa: BLE001
        logger.debug(
            'recall_memory: WAL scan failed — memtable results unavailable',
            exc_info=_wal_exc,
        )

    from daecore.server.formatting import format_memory_results as _format_memory_results
    parts = _format_memory_results('Generated Memory', items)
    if parts:
        body = '\n'.join(parts)
    else:
        if read_scope is not None:
            if scope is None and scope_mode == 'strict':
                body = (
                    "No matching generated memory in current workspace scope "
                    f"`{read_scope}` above lifecycle gates. Strict scope is "
                    "enabled; pass an explicit `scope=` for another workspace, "
                    "set `[scope].mode = \"all\"` to span all generated "
                    "memory, or use `prepare_brief(query)` / "
                    "`recall_<source>(query)` for canonical evidence."
                )
            else:
                body = (
                    f"No matching generated memory in scope `{read_scope}` "
                    "above lifecycle gates. Try `recall_memory(query)` for "
                    "the default workspace scope, pass a different `scope=`, "
                    "or use `prepare_brief(query)` / `recall_<source>(query)` "
                    "for canonical evidence."
                )
        else:
            body = (
                'No matching generated memory found above lifecycle gates. '
                'For canonical evidence on this topic, try `prepare_brief(query)` '
                'or a per-source `recall_<source>` tool.'
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    log_results = [
        {
            'chunk_id': item.get('memory_id') or '',
            'source': 'generated_memory',
            'source_path': 'generated_memory',
            'section_path': item.get('tier'),
            'score': item.get('composite_score'),
        }
        for item in items
    ]
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    query_log.append_recall(
        tool='recall_memory',
        query=query,
        results=log_results,
        duration_ms=elapsed_ms,
        cache_hit=False,
        max_results=max_results,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
    )
    memory_count = len(items)
    summary = _s._format_retrieval_summary(
        sources_searched=1,
        found=memory_count,
        retrieved=memory_count,
        source_label=('memory store', 'memory stores'),
        found_label=('memory', 'memories'),
        retrieved_label=('memory', 'memories'),
    )
    metrics = _s._format_retrieval_metrics(
        sources_searched=1,
        found=memory_count,
        retrieved=memory_count,
        source_label=('memory store', 'memory stores'),
        found_label=('memory', 'memories'),
        retrieved_label=('memory', 'memories'),
    )
    return _s._wrap_with_banner(
        'recall_memory',
        body,
        memory_count,
        elapsed_ms,
        count_label=('memory', 'memories'),
        metrics=metrics,
        summary=summary,
    )


@mcp.tool()
@mcp_tool_guard('remember')
def remember(
    content: str,
    types: list[str] | None = None,
    tier: str | None = None,
    scope: str | None = None,
    tags: list[str] | None = None,
    confidence: float = 0.70,
    ctx: Context | None = None,
) -> str:
    """Persist a generated memory to the workspace's adaptive memory store.

    **Intent it answers:** record an insight, observation, decision, or
    constraint that future recalls should be able to surface. This is the
    write counterpart to `recall_memory`.

    **Trust model:** writes from this tool land in `state='candidate'`
    (per ADR Decision 3 tiered-trust). Promotion to `state='active'`
    (visible to default `recall_memory` filters) happens automatically
    when the same record surfaces under at least 2 distinct queries —
    relevance is earned, not asserted. Producer attribution is
    server-stamped from the MCP `clientInfo.name` handshake; agents
    cannot fake or omit it.

    **Tier auto-routing:** if `tier` is not specified, durability is
    derived from `types` — `trap`/`pattern`/`decision`/`constraint` go to
    LONG (150d half-life), `observation` to SHORT (14d), `state` to
    WORKING (3d). Multi-type records take the most-durable matching
    tier.

    **Scope:** by default the server stamps the record with the current
    working directory's git remote URL (or the absolute path if no
    remote). Agents may override `scope=` to attribute the memory to a
    different repo (e.g., when working on a related codebase the user is
    actively navigating between).

    Args:
        content: the memory body. Free-form text; the existing
            TRAP/PATTERN line schema (`[signal] X | [cause] Y | [fix] Z |
            [ref] file:symbol`) is the canonical shape but not enforced.
        types: list of type tags. Multi-valued because trap/pattern/etc
            are not mutually exclusive. Defaults to `['observation']`.
            Known values: `trap`, `pattern`, `observation`, `decision`,
            `state`, `constraint`. Unknown types are accepted and stored
            verbatim; tier auto-routing falls back to SHORT for them.
        tier: optional override of the auto-routed tier. One of
            `working`, `short`, `long`. Leave unset to let types decide.
        scope: optional override of the server-detected scope.
        tags: free-form labels (separate from types).
        confidence: 0.0-1.0; defaults to 0.70.

    Returns: the new (or dedup-reinforced) memory record's id and a
    compact lifecycle summary.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStoreWriteError
    from daecore.memory.schema import MemoryTier
    from daecore.store.write_queue import MemTableFullError, WriteQueue

    _s._check_mcp_rate_limit('remember', ctx)
    config = _s._get_config()
    agent_runtime, _agent_session = _s._extract_agent_attribution(ctx)
    resolved_scope = scope if scope is not None else _s._detect_scope(Path(config.repo_root))

    if tier is not None:
        try:
            MemoryTier(tier)
        except ValueError:
            return (
                f"ERROR: invalid tier {tier!r}; expected one of "
                f"{[t.value for t in MemoryTier]}."
            )

    from daecore.memory.schema import (
        MemoryTier as _MemoryTier,
    )
    from daecore.memory.schema import (
        memory_id as _memory_id,
    )
    from daecore.memory.schema import (
        tier_for_types as _tier_for_types,
    )
    from daecore.memory.store import (
        TIER_CONTENT_BYTE_LIMITS as _MEM_LIMITS,
    )
    from daecore.memory.store import (
        _constrain_content as _mem_constrain,
    )

    resolved_types_for_id = list(types) if types is not None else ["observation"]
    if tier is None:
        resolved_tier_for_id = _tier_for_types(resolved_types_for_id)
    else:
        try:
            resolved_tier_for_id = _MemoryTier(tier)
        except ValueError:
            resolved_tier_for_id = _tier_for_types(resolved_types_for_id)
    constrained_content_for_id, _ = _mem_constrain(
        content, _MEM_LIMITS[resolved_tier_for_id],
    )
    record_id = _memory_id(constrained_content_for_id, resolved_tier_for_id, resolved_scope)

    wal_record = {
        "id": record_id,
        "content": content,
        "types": resolved_types_for_id,
        "tier": tier,
        "scope": resolved_scope,
        "tags": list(tags) if tags is not None else None,
        "confidence": float(confidence),
        "_stamped_source": agent_runtime,
        "epistemic_class": EpistemicClass.AGENT_AUTHORED.value,
    }

    # Fail-open w.r.t. blocking WRITES; two provenance markers let
    # the scanner surface results without preventing the write:
    #   _daecore_scanner_flagged = True     -- scanner matched a pattern
    #   _daecore_scanner_unavailable = True -- scanner absent; admitted UNSCANNED
    try:
        from daecore.security.scanner import scan_content as _scan_content
        _scan_result = _scan_content(content)
        if _scan_result.flagged:
            wal_record['_daecore_scanner_flagged'] = True
    except ImportError:
        wal_record['_daecore_scanner_unavailable'] = True
    except Exception:  # noqa: BLE001 — unexpected scan failure; flag and continue
        wal_record['_daecore_scanner_flagged'] = True

    try:
        wq: WriteQueue = _s._get_write_queue()
        wq.write(wal_record)
    except MemTableFullError as e:
        return f"ERROR: write queue full — drain pending writes first: {e}"
    except (MemoryStoreWriteError, OSError) as e:
        return f"ERROR: memory write was not persisted: {e}"
    except (TypeError, ValueError) as e:
        return f"ERROR: {e}"

    body = _format_remember_success_body(
        record_id,
        wal_record,
        tier=tier,
        resolved_scope=resolved_scope,
        agent_runtime=agent_runtime,
    )
    return _s._wrap_with_banner(
        'remember',
        body,
        hits=1,
        ms=None,
        count_label=('memory', 'memories'),
    )


@mcp.tool()
@mcp_tool_guard('prepare_brief', breach_check=True)
def prepare_brief(query: str, max_per_source: int = 5, ctx: Context | None = None) -> str:
    """Opt-in cross-source search — runs `query` against every source in parallel.

    **Use when:** you don't know which `recall_<source>` fits the question, or
    you explicitly want to compare what each source says about a topic. Returns
    chunks grouped by source with the source label preserved, so the calling
    agent can weigh hits by category fit (a `decisions` chunk is design rationale,
    a `lessons` chunk is a past failure — different content, different uses).

    Distinct from auto-fanout: the agent is the one choosing breadth here.
    Calling `prepare_brief("AAL2 step-up")` deliberately asks "show me everything
    across sources"; calling `recall_lessons("AAL2 step-up")` asks "what failures
    are recorded?" — and zero-result on the latter is the correct answer.

    Aggregation: per-source independent search (each source contributes its own
    top-k under its own retrieval pool), then the per-source result lists are
    rendered grouped. No cross-source rerank — the source label is the
    semantic dimension, not a similarity dimension.

    Args:
        query: a natural-language question (preferred) or keyword string. Same
            shape constraints as `recall_<source>`.
        max_per_source: cap on hits returned from each source (default 5).
    """
    import daecore.server as _s
    from daecore.observability import query_log

    _s._check_mcp_rate_limit('prepare_brief', ctx)
    t0 = time.perf_counter()
    try:
        query = _s._clamp_query(query)
    except ValueError as e:
        return f"ERROR: {e}"
    max_per_source = _s._clamp_max_results(max_per_source, default=5)

    config = _s._get_config()
    cache_key = ('prepare_brief', query, max_per_source)
    cached = _s._cache_get(cache_key)
    if cached is not None:
        body, total_hits, all_results = cached
        cache_hit = True
    else:
        q = _s._embed(query)

        parts = [f"## Brief for: {query}\n"]
        empty_sources: list[str] = []
        total_hits = 0
        all_results: list[dict] = []
        for source in config.sources:
            results = _s._search_source(
                query, q,
                source_filter=source.name,
                top_k=max_per_source,
                top_n=max(max_per_source, 20),
                dense_threshold=0.20,
                reconstitute=source.reconstitute,
            )
            label = source.name.replace('_', ' ').title()
            if not results:
                empty_sources.append(source.name)
                continue
            total_hits += len(results)
            all_results.extend(results)
            parts.append(f"### {label} ({len(results)})\n")
            for r in results:
                text_preview = (r.get('text') or '')[:200]
                parts.append(
                    f"- [{_s._score_str(r)}] ({r.get('date', '?')}): "
                    f"{_s._wrap_excerpt(text_preview + '...', r.get('source_path'))}"
                )
            parts.append('')

        if total_hits == 0:
            parts.append('No related context found across any indexed source.')
        elif empty_sources:
            parts.append(
                f"_(no hits in: {', '.join(empty_sources)})_"
            )
        body = '\n'.join(parts)
        _s._cache_put(cache_key, body, total_hits, all_results)
        cache_hit = False
    elapsed_ms = (time.perf_counter() - t0) * 1000
    source_count = len(config.sources)
    summary = _s._format_retrieval_summary(
        sources_searched=source_count,
        found=total_hits,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
    )
    metrics = _s._format_retrieval_metrics(
        sources_searched=source_count,
        found=total_hits,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
    )
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    query_log.append_recall(
        tool='prepare_brief',
        query=query,
        results=all_results or [],
        duration_ms=elapsed_ms,
        cache_hit=cache_hit,
        max_results=max_per_source,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
    )
    return _s._wrap_with_banner(
        'prepare_brief',
        body,
        total_hits,
        elapsed_ms,
        metrics=metrics,
        summary=summary,
    )


@mcp.tool()
@mcp_tool_guard('prepare_agent_context', breach_check=True)
def prepare_agent_context(
    query: str,
    *,
    ctx: Context | None = None,
    max_corpus: int = 10,
    max_memory: int = 10,
    max_per_source: int | None = None,
    source_profile: str | None = None,
    format: str = 'markdown',
) -> str:
    """Compose canonical corpus retrieval plus lifecycle-gated generated memory.

    **Use when:** the agent needs one smart context packet before planning,
    coding, reviewing, or deciding whether remembered project context should
    affect the current task. This runs canonical corpus retrieval and generated
    memory retrieval as separate channels, applies memory lifecycle gates, then
    returns a source-aware context bundle where canonical evidence outranks
    generated memory on conflict.

    Default budget is **10 corpus + 10 memory = 20 chunks total**. Corpus side
    pools all `[[sources]]` together and picks the top-`max_corpus` by composite
    score (no per-source quota). Memory side returns up to `max_memory` items
    after lifecycle gates.

    Args:
        query: natural-language question.
        max_corpus: total canonical-corpus chunks across all sources (default 10).
        max_memory: lifecycle-gated memory items (default 10).
        max_per_source: **deprecated** legacy alias. When provided, overrides
            `max_corpus` with `max_per_source * len(sources)` to preserve
            pre-2026-05-08 behavior. Emits a DeprecationWarning.
        source_profile: optional retrieval profile for automatic context
            injectors. `reflex_actionable` searches lessons/errors only;
            `reflex_planning` searches decisions/rules/docs plus a small
            trap budget. Leave unset for the normal global corpus search.
        format: 'markdown' (default) or 'json' for the rendered bundle.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore, MemoryStoreWriteError
    from daecore.observability import query_log
    from daecore.retrieval.context_composer import (
        compose_context_bundle,
        render_context_bundle,
        retrieve_memory_context,
    )

    _s._check_mcp_rate_limit('prepare_agent_context', ctx)
    t0 = time.perf_counter()
    try:
        query = _s._clamp_query(query)
    except ValueError as e:
        return f"ERROR: {e}"
    config = _s._get_config()
    if max_per_source is not None:
        import warnings
        warnings.warn(
            "prepare_agent_context: `max_per_source` is deprecated; pass "
            "`max_corpus` (total across all sources) instead. Mapping "
            f"{max_per_source} * {len(config.sources)} sources -> max_corpus.",
            DeprecationWarning,
            stacklevel=2,
        )
        legacy_per_source = _s._clamp_max_results(max_per_source, default=4)
        max_corpus = legacy_per_source * max(1, len(config.sources))
    max_corpus = _s._clamp_max_results(max_corpus, default=10)
    max_memory = _s._clamp_max_results(max_memory, default=10)
    output_format = (format or 'markdown').strip().lower()
    if output_format not in {'markdown', 'json'}:
        return "ERROR: format must be 'markdown' or 'json'"
    if source_profile is not None:
        source_profile = str(source_profile).strip()
        if source_profile not in _s._PREPARE_AGENT_SOURCE_PROFILES:
            expected = ', '.join(sorted(_s._PREPARE_AGENT_SOURCE_PROFILES))
            return f"ERROR: unknown source_profile {source_profile!r}; expected one of: {expected}."

    q = _s._embed(query)
    if source_profile is None:
        corpus_results = _s._search_corpus(
            query,
            q,
            top_k=max_corpus,
            top_n=max(max_corpus * 4, 20),
            dense_threshold=0.20,
        )
    else:
        corpus_results = _s._search_corpus_for_profile(
            query,
            q,
            source_profile=source_profile,
            top_k=max_corpus,
            dense_threshold=0.20,
        )
    try:
        scope_config = getattr(config, 'scope', None)
        scope_mode = getattr(scope_config, 'mode', 'all')
        memory_scope = (
            _s._detect_scope(Path(config.repo_root))
            if scope_mode == 'strict'
            else None
        )
        memory_context = retrieve_memory_context(
            MemoryStore(config),
            query,
            limit=max_memory,
            scope=memory_scope,
        )
    except (OSError, MemoryStoreWriteError) as exc:
        memory_context = {
            'items': [],
            'filtered_total': 1,
            'filtered_reasons': {
                'memory_store_unavailable': f'{exc.__class__.__name__}: {exc}',
            },
        }
    bundle = compose_context_bundle(
        query,
        corpus_results,
        memory_context,
        max_corpus=max_corpus,
        max_memory=max_memory,
    )
    if output_format == 'json':
        import json as _json
        body = _json.dumps(bundle, indent=2, sort_keys=True)
    else:
        body = render_context_bundle(bundle)
    all_results = [*corpus_results, *memory_context['items']]
    total_hits = len(bundle['items'])
    corpus_count = len(bundle['sections'][0]['items'])
    memory_count = len(bundle['sections'][1]['items'])
    filtered_memory_count = int(memory_context.get('filtered_total', 0))
    found_total = len(corpus_results) + len(memory_context.get('items', [])) + filtered_memory_count
    if source_profile is None:
        source_count = len(config.sources)
    else:
        profile_caps = _s._PREPARE_AGENT_SOURCE_PROFILES[source_profile]
        configured_sources = {source.name for source in config.sources}
        source_count = sum(
            1 for name, cap in profile_caps.items()
            if cap > 0 and name in configured_sources
        )
    detail = (
        f"{_s._count_text(corpus_count, ('canonical corpus', 'canonical corpus'))}, "
        f"{_s._count_text(memory_count, ('generated memory', 'generated memories'))}"
    )
    if filtered_memory_count:
        detail += f"; {_s._count_text(filtered_memory_count, ('memory', 'memories'))} filtered"
    summary = _s._format_retrieval_summary(
        sources_searched=source_count,
        found=found_total,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
        detail=detail,
    )
    metrics = _s._format_retrieval_metrics(
        sources_searched=source_count,
        found=found_total,
        retrieved=total_hits,
        retrieved_label=('context item', 'context items'),
    )
    cache_hit = False
    elapsed_ms = (time.perf_counter() - t0) * 1000
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    query_log.append_recall(
        tool='prepare_agent_context',
        query=query,
        results=all_results or [],
        duration_ms=elapsed_ms,
        cache_hit=cache_hit,
        max_results=max_corpus,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
    )
    if output_format == 'json':
        return body
    return _s._wrap_with_banner(
        'prepare_agent_context',
        body,
        total_hits,
        elapsed_ms,
        count_label=('context item', 'context items'),
        metrics=metrics,
        summary=summary,
    )
