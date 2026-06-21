"""Recall tool factory: _make_recall_tool, _routing_nudge, _register_recall_tools.

Per-source `recall_<name>` tools are registered dynamically from daecore.toml
sources at import time. Shared retrieval helpers accessed via the parent module
so patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import json
import time

from mcp.server.fastmcp import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.recall_surface import source_recall_tool_enabled
from daecore.server.tool_runtime import mcp_tool_guard


def empty_result_metadata(
    *,
    query: str,
    corpus_size_in_zone: int,
    warmup: bool,
) -> dict:
    """Return structured metadata for zero-result recall responses."""
    query_l = (query or '').lower()
    knowledge_terms = {'what', 'why', 'how', 'pattern', 'rule', 'decision', 'lesson', 'error'}
    # A knowledge-shaped query (lessons, rules, rationale) routes to the
    # learnings facet recall; everything else falls back to `brief`. There is
    # no `recall_expertise` tool — knowledge intent is served by the four facet
    # recalls, of which recall_learnings absorbs the lesson/error/pattern axis.
    suggested = 'brief'
    if any(term in query_l for term in knowledge_terms):
        suggested = 'recall_learnings'
    import daecore.server as _s
    try:
        building = _s.index_build_in_progress()
    except Exception:
        building = False
    # `building` wins the reason: during the cold first build the index is an
    # empty placeholder, so a zero-result is "still indexing", not a genuinely
    # empty corpus — the agent must not treat it as "no memory exists".
    reason = (
        'index_build_in_progress'
        if building else
        'warmup_mode_active'
        if warmup else
        'empty_source_zone'
        if corpus_size_in_zone == 0 else
        'no_hits_above_threshold'
    )
    return {
        'warmup': bool(warmup),
        'index_status': 'building' if building else 'ready',
        'corpus_size_in_zone': int(corpus_size_in_zone),
        'suggested_next_tool': suggested,
        'reason': reason,
    }


def _source_corpus_size(source_name: str) -> int:
    try:
        import daecore.server as _s
        searcher = _s._get_searcher()
        if getattr(searcher, 'conn', None) is None:
            return 0
        row = searcher.conn.execute(
            'SELECT COUNT(*) AS n FROM chunks WHERE source = ?',
            (source_name,),
        ).fetchone()
        if row is None:
            return 0
        return int(row['n'] if isinstance(row, dict) or hasattr(row, 'keys') else row[0])
    except Exception:
        return 0


def _routing_nudge(current_source_name: str, all_sources) -> str:
    """Structured "no match in this source — try these intent-tools" hint.

    Surfaces in the zero-result body of every `recall_<source>` so an
    agent that picked the wrong source for its question gets a
    one-message-away path forward instead of a silent dead end. Returns
    plain text — no chunk content from other sources leaks across (the
    semantic guarantee of "this source answers <intent>" stays intact).
    """
    other = [
        s for s in all_sources
        if (
            s.name != current_source_name
            and s.purpose
            and source_recall_tool_enabled(s)
        )
    ]
    if not other:
        return ""
    rows = "\n".join(
        f"  - recall_{s.name}: {s.purpose}"
        for s in other
    )
    return (
        "If the question's intent fits a different source, try one of:\n"
        f"{rows}\n"
        "Or `brief(task)` for a cross-source view."
    )


def _make_recall_tool(source, all_sources):
    """Build a `recall_<name>` MCP tool function for one source.

    Per-source ``recall_<name>`` tools accept a ``workspaces=`` argument
    (a workspace id / display-name, ``"active"``, ``"all"``, or a comma-separated
    list) to scope the CORPUS to specific absorbed workspaces. Omitted, the
    ``[recall.cross_workspace]`` posture decides (shipped default ``active``:
    the active workspace, falling back to all-merged when none is set). The
    memory ``scope=`` axis is separate (``recall_memory`` / ``remember`` only)
    and unaffected by ``workspaces=``.
    """
    label = source.name.replace('_', ' ').title()
    # Per-source recalls route by source, not content_type — no query facet.
    query_facet = None
    tool_name = f'recall_{source.name}'
    routing_nudge = _routing_nudge(source.name, all_sources)

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(query: str, threshold: float = 0.20, max_results: int = 20,
              workspaces: str | None = None,
              ctx: Context | None = None) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        try:
            query = _s._clamp_query(query)
        except ValueError as e:
            return f"ERROR: {e}"
        threshold = _s._clamp_threshold(threshold)
        max_results = _s._clamp_max_results(max_results)
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)
        try:
            workspace_ids, local_workspace_ids, foreign_floor = _s._resolve_scoping(
                _s._get_config(), workspaces, cwd=request_cwd
            )
        except ValueError as e:
            return f"ERROR: {e}"

        cache_key = (
            tool_name, query, threshold, max_results,
            workspace_ids, local_workspace_ids, foreign_floor,
        )
        cached = _s._cache_get(cache_key)
        if cached is not None:
            body, hits, results = cached
            cache_hit = True
            _s._profile_recall('cache_hit')
        else:
            _s._profile_recall('cache_miss')
            t = time.perf_counter()
            q = _s._embed(query)
            _s._profile_recall('query_embed', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            results = _s._search_source(
                query, q,
                source_filter=source.name,
                top_k=max_results,
                top_n=min(max(max_results * 5, 50), _s._MCP_MAX_RESULTS),
                dense_threshold=threshold,
                reconstitute=source.reconstitute,
                workspace_ids=workspace_ids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
            )
            _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            from daecore.server.formatting import (
                format_simple_results as _format_simple_results,
            )
            # Source-routed tools only ever serve non-trap sources: trap-shaped
            # lessons/errors are suppressed from this surface and reached through
            # recall_learnings (see recall_surface), so simple rendering is the
            # only reachable style here.
            parts = _format_simple_results(label, results)
            if parts:
                body = '\n'.join(parts)
            else:
                no_match_msg = f'No matching {label.lower()} found above threshold.'
                metadata = empty_result_metadata(
                    query=query,
                    corpus_size_in_zone=_source_corpus_size(source.name),
                    warmup=False,
                )
                metadata_block = (
                    "\n\nmetadata: "
                    + json.dumps(metadata, sort_keys=True)
                )
                body = f'{no_match_msg}{metadata_block}'
                if routing_nudge:
                    body += f'\n\n{routing_nudge}'
            _s._profile_recall('format', (time.perf_counter() - t) * 1000)
            hits = len(results)
            _s._cache_put(cache_key, body, hits, results)
            cache_hit = False
        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log.append_recall(
            tool=tool_name,
            query=query,
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
            expansion=getattr(results, 'expansion_metadata', None),
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_cfg = _s._get_config().scope
            _scope_info = {
                "mode": _scope_cfg.mode,
                "auto_detected": _scope_cfg._auto_detected,
            }
            _top_scores = [
                r.get("score") for r in (results or [])[:5]
                if r.get("score") is not None
            ]
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=_top_scores,
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name,
            body,
            hits,
            elapsed_ms,
            metrics=metrics,
            summary=summary,
        )

    _tool.__name__ = f'recall_{source.name}'
    purpose_block = (
        f"**Intent it answers:** {source.purpose}\n"
        if source.purpose else ""
    )
    examples_block = ""
    if source.examples:
        bullets = "\n".join(f"  - {ex!r}" for ex in source.examples)
        examples_block = f"\n**Example queries that fit this source:**\n{bullets}\n"
    _tool.__doc__ = (
        f"Hybrid search (BM25 + dense fusion; optional cross-encoder rerank "
        f"when DAECORE_RERANK_MODE is set) over the "
        f"`{source.name}` source.\n\n"
        f"{purpose_block}"
        f"**Use when:** the question's intent matches the source above. "
        f"If you want design rationale, current rules, or how-to recipes, "
        f"the answer is in a different source — see `brief(task)` "
        f"or another `recall_<source>` tool.\n"
        f"{examples_block}\n"
        f"Args:\n"
        f"    query: a **natural-language question**, not a keyword list. "
        f"Dense embedding was trained on question-passage pairs and "
        f"underperforms on bag-of-keywords; only BM25 handles keyword strings "
        f"well. Phrasing doesn't need to match source vocabulary — the dense "
        f"lane and query variants handle paraphrase, and optional rerank can "
        f"refine order when enabled. "
        f"If the first question returns nothing, try one reworded variant "
        f"before assuming the topic isn't there.\n"
        f"    threshold: dense-cosine floor in [0,1] (default 0.20).\n"
        f"    max_results: cap on returned hits (default 20).\n\n"
        f"**Scope limitation:** This tool does NOT honor the strict-scope "
        f"filter. Returns matches from every indexed source regardless of "
        f"current scope. See LIMITATIONS.md for multi-project deployment "
        f"guidance."
    )
    return _tool


def _effective_sources(config):
    """Source set to register `recall_<name>` tools for.

    Single-repo: the active config's `[[sources]]`. Global (multi-workspace):
    the deduped UNION (by source name) of every registered workspace's sources,
    so an absorbed workspace's UNIQUE source names each get a dedicated recall
    tool. The `source` column is workspace-agnostic, so one `recall_<name>` tool
    already spans every workspace's rows under that name; a `workspaces=`
    argument narrows it. Per-workspace resolution is fail-soft: a moved or
    unbuildable workspace is skipped-and-warned, never killing the whole recall
    surface.
    """
    if not getattr(config, 'is_global', False):
        return config.sources

    import sys

    from daecore.retrieval.indexer import _resolve_workspace_config
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except ValueError:
        registry = None
    if registry is None:
        return config.sources

    seen: dict[str, object] = {}
    # Active config first so its source objects win a name collision.
    for source in config.sources:
        seen.setdefault(source.name, source)
    for entry in registry.workspaces:
        try:
            wcfg = _resolve_workspace_config(
                entry, embedder_model=config.embedder_model,
            )
        except Exception as exc:  # noqa: BLE001 - one bad workspace must not kill recall
            print(
                f"daecore: skipping workspace {entry.workspace_id} for "
                f"recall-tool registration: {exc}",
                file=sys.stderr,
            )
            continue
        if wcfg is None:
            continue
        for source in wcfg.sources:
            seen.setdefault(source.name, source)
    return tuple(seen.values())


def _register_recall_tools(config):
    """One `recall_<source>` tool per source.

    Single-repo: one per active `[[sources]]` entry. Global: one per source
    name across the UNION of all registered workspaces (see `_effective_sources`)
    so an absorbed workspace's unique sources each get a tool.

    Sources with `recall_tool=False` are skipped. Sources whose intent is
    covered by a fixed facet recall (decisions/rules/design, plus trap-shaped
    lessons/errors through recall_learnings) are also skipped even if a custom
    config leaves `recall_tool=True`; their content is still parsed and indexed,
    but the facet tool is the sole public recall surface.
    """
    sources = _effective_sources(config)
    for source in sources:
        if not source_recall_tool_enabled(source):
            continue
        tool_fn = _make_recall_tool(source, sources)
        mcp.tool(name=f'recall_{source.name}')(tool_fn)


# ---------------------------------------------------------------------------
# Facet-routed recall tools (the built-in default)
# ---------------------------------------------------------------------------

def _make_facet_recall_tool(
    tool_name: str,
    content_types: list[str] | None = None,
    *,
    reconstitute: bool = False,
):
    """Build a facet-routed recall tool scoped by content_types set-membership.

    Mirrors _make_recall_tool but routes through _search_corpus_by_facets
    instead of _search_source — one meaning-routed surface over every memory
    class (corpus chunks plus indexed memory records), ladder-ranked, with the
    class visible on every result. lifecycle / authority / memory_class /
    include_derived pass through so callers can narrow within a facet. as_of
    is accepted for forward-compatibility but currently unused.
    """
    label = tool_name.replace('recall_', '').replace('_', ' ').title()
    # The facet this tool declares (single content_type): the production-faithful
    # query facet, logged without a labeling pass.
    query_facet = content_types[0] if content_types and len(content_types) == 1 else None

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        threshold: float = 0.20,
        max_results: int = 20,
        lifecycle: str | None = None,
        authority: str | None = None,
        memory_class: str | None = None,
        include_derived: bool = False,
        include_memory: bool = True,
        as_of: str | None = None,  # TODO: recency filtering (accepted, unused)
        workspaces: str | None = None,
        ctx=None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        try:
            query = _s._clamp_query(query)
        except ValueError as e:
            return f"ERROR: {e}"
        threshold = _s._clamp_threshold(threshold)
        max_results = _s._clamp_max_results(max_results)
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        try:
            workspace_ids, local_workspace_ids, foreign_floor = _s._resolve_scoping(
                _s._get_config(), workspaces, cwd=request_cwd
            )
        except ValueError as e:
            return f"ERROR: {e}"
        # Generated-memory federation must not widen past the caller's explicit
        # narrowing. Generated memory is authority='generated_memory' (a 'written'
        # memory class) with its own lifecycle gating; an explicit authority /
        # memory_class / lifecycle that excludes or cannot map onto it disables
        # the memory channel, so the requested filters stay the trust boundary of
        # the result set (corpus-only calls then keep using the result cache).
        federate_memory = bool(
            include_memory
            and query_facet is not None
            and authority in (None, 'generated_memory')
            and memory_class in (None, 'written')
            and lifecycle is None
        )
        cache_key = (
            tool_name, query, threshold, max_results, lifecycle, authority,
            memory_class, include_derived, workspace_ids,
            local_workspace_ids, foreign_floor,
        )
        # Query-time memory federation reads the mutable store and activates
        # recalled memories — same reasons recall_memory / recall_timeline /
        # brief bypass the result cache. Corpus-only calls keep caching.
        cached = _s._cache_get(cache_key) if not federate_memory else None
        if cached is not None:
            body, hits, results = cached
            memory_items: list[dict] = []
            cache_hit = True
            _s._profile_recall('cache_hit')
        else:
            _s._profile_recall('cache_miss')
            t = time.perf_counter()
            q = _s._embed(query)
            _s._profile_recall('query_embed', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            # The facet filter is a stamped pre-filter (the rowid set is
            # narrowed before retrieval), so top_k = max_results directly —
            # no over-fetch for a post-retrieval discriminator.
            results = _s._search_corpus_by_facets(
                query, q,
                content_types=content_types,
                lifecycle=lifecycle,
                authority=authority,
                memory_classes=[memory_class] if memory_class else None,
                include_derived=include_derived,
                reconstitute=reconstitute,
                top_k=max_results,
                top_n=min(max(max_results * 5, 50), _s._MCP_MAX_RESULTS),
                dense_threshold=threshold,
                workspace_ids=workspace_ids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
            )
            _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
            memory_items = []
            if federate_memory:
                from pathlib import Path

                from daecore.memory import MemoryStore
                from daecore.retrieval.context_composer import retrieve_memory_context
                try:
                    config = _s._get_config()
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
                        limit=max_results,
                        scope=memory_scope,
                        searcher=_s._get_searcher(),
                        query_embedding=q,
                        local_workspace_ids=local_workspace_ids,
                        foreign_floor=foreign_floor,
                    )
                    memory_items = [
                        item for item in memory_context.get('items', [])
                        if query_facet in (item.get('content_types') or [])
                    ]
                except Exception:  # noqa: BLE001 — memory channel must never break corpus recall
                    memory_items = []
            t = time.perf_counter()

            from daecore.server.formatting import (
                format_memory_results as _format_memory_results,
                format_simple_results as _format_simple_results,
            )
            corpus_parts = _format_simple_results(label, results)
            memory_parts = (
                _format_memory_results('Generated Memory (evidence)', memory_items)
                if memory_items else []
            )
            if corpus_parts or memory_parts:
                body = '\n'.join([*corpus_parts, *memory_parts])
            else:
                no_match_msg = f'No matching {label.lower()} found above threshold.'
                metadata = empty_result_metadata(
                    query=query,
                    corpus_size_in_zone=len(results),
                    warmup=False,
                )
                metadata_block = (
                    "\n\nmetadata: "
                    + json.dumps(metadata, sort_keys=True)
                )
                body = f'{no_match_msg}{metadata_block}'
            _s._profile_recall('format', (time.perf_counter() - t) * 1000)
            hits = len(results) + len(memory_items)
            if not federate_memory:
                _s._cache_put(cache_key, body, hits, results)
            cache_hit = False

        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1,
            found=hits,
            retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log.append_recall(
            tool=tool_name,
            query=query,
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
            expansion=getattr(results, 'expansion_metadata', None),
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_cfg = _s._get_config().scope
            _scope_info = {
                "mode": _scope_cfg.mode,
                "auto_detected": _scope_cfg._auto_detected,
            }
            _top_scores = [
                r.get("score") for r in (results or [])[:5]
                if r.get("score") is not None
            ]
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=_top_scores,
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name,
            body,
            hits,
            elapsed_ms,
            metrics=metrics,
            summary=summary,
        )

    _tool.__name__ = tool_name
    _tool.__doc__ = (
        f"Facet-routed hybrid search (content_types={content_types}) over "
        f"every memory class — corpus docs plus written/imported memory "
        f"records — with the class attributed on each result.\n\n"
        f"Args:\n"
        f"    query: a natural-language question.\n"
        f"    threshold: dense-cosine floor in [0,1] (default 0.20).\n"
        f"    max_results: cap on returned hits (default 20).\n"
        f"    lifecycle: optional lifecycle_state filter (AND-combined).\n"
        f"    authority: optional authority filter (AND-combined).\n"
        f"    memory_class: optional class filter "
        f"(corpus | written | imported | derived).\n"
        f"    include_derived: admit derived (shelf-class) memories "
        f"(default False).\n"
        f"    include_memory: also surface facet-matching generated memory "
        f"from store.enc at query time (default True). Corpus-only when "
        f"False; memory is lower-authority evidence.\n"
        f"    as_of: accepted for forward-compatibility; currently unused."
    )
    return _tool


def _make_timeline_recall_tool():
    """Build the `recall_timeline` tool: a unified date-ordered stream.

    Distinct from `_make_facet_recall_tool` — it routes through
    `_search_timeline_merged` (date windowing + ordering over both surfaces)
    rather than facet filtering, and its signature carries `since`/`until`/`order`
    instead of lifecycle/authority. Merges corpus `corpus_date` hits with memory
    records ordered on their bi-temporal axis (`valid_at`, falling back to
    `observed_at`/`created_at`). Honest degradation — corpus dates stay empty
    until the schema-v10 refresh stamps them, so the stream is memory-only
    against a freshly-built index and fills in corpus dates after refresh.
    """
    tool_name = 'recall_timeline'
    label = 'Timeline'
    query_facet = None

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        since: str | None = None,
        until: str | None = None,
        max_results: int = 20,
        order: str = 'desc',
        scope: str | None = None,
        ctx=None,
    ) -> str:
        import daecore.server as _s
        from daecore.observability import query_log

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        try:
            query = _s._clamp_query(query)
        except ValueError as e:
            return f"ERROR: {e}"
        max_results = _s._clamp_max_results(max_results)
        order = 'asc' if str(order).lower() == 'asc' else 'desc'
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)

        # No result cache: the merged stream reads the mutable memory store
        # (records.jsonl), which never bumps the index DB mtime the result
        # cache invalidates on — a `remember()` between two identical queries
        # would otherwise serve a stale hit that omits the new record. This
        # mirrors `recall_memory`, the other store-backed tool, which bypasses
        # the cache for the same reason.
        _s._profile_recall('cache_miss')
        t = time.perf_counter()
        q = _s._embed(query)
        _s._profile_recall('query_embed', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        results = _s._search_timeline_merged(
            query, q,
            since=since,
            until=until,
            order=order,
            max_results=max_results,
            # Timeline orders by date, not dense affinity; a permissive
            # floor keeps older-but-relevant dated hits in the window.
            dense_threshold=_s._MCP_DEFAULT_THRESHOLD,
            scope=scope,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        from daecore.server.formatting import (
            format_simple_results as _format_simple_results,
        )
        parts = _format_simple_results(label, results)
        if parts:
            body = '\n'.join(parts)
        else:
            no_match_msg = (
                f'No dated {label.lower()} entries found for this query.'
            )
            metadata = empty_result_metadata(
                query=query,
                corpus_size_in_zone=len(results),
                warmup=False,
            )
            metadata_block = (
                "\n\nmetadata: "
                + json.dumps(metadata, sort_keys=True)
            )
            body = f'{no_match_msg}{metadata_block}'
        _s._profile_recall('format', (time.perf_counter() - t) * 1000)
        hits = len(results)
        cache_hit = False

        elapsed_ms = (time.perf_counter() - t0) * 1000
        summary = _s._format_retrieval_summary(
            sources_searched=1, found=hits, retrieved=hits,
        )
        metrics = _s._format_retrieval_metrics(
            sources_searched=1, found=hits, retrieved=hits,
        )
        _s._profile_recall('total', elapsed_ms)
        query_log.append_recall(
            tool=tool_name,
            query=query,
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
            expansion=getattr(results, 'expansion_metadata', None),
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_cfg = _s._get_config().scope
            _scope_info = {
                "mode": _scope_cfg.mode,
                "auto_detected": _scope_cfg._auto_detected,
            }
            _top_scores = [
                r.get("score") for r in (results or [])[:5]
                if r.get("score") is not None
            ]
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=_top_scores,
                scope=_scope_info,
                requester=agent_runtime or "unknown",
                duration_ms=round(elapsed_ms, 1),
            )
        except Exception:  # noqa: BLE001 — audit must never break recall
            pass
        return _s._wrap_with_banner(
            tool_name, body, hits, elapsed_ms, metrics=metrics, summary=summary,
        )

    _tool.__name__ = tool_name
    _tool.__doc__ = (
        "A unified, date-ordered stream for a query: corpus hits dated by each "
        "document's resolved `corpus_date`, merged with generated-memory records "
        "dated on their bi-temporal axis (`valid_at`, then `observed_at`, then "
        "`created_at`).\n\n"
        "Returns only date-bearing items, optionally windowed to [since, until], "
        "sorted by date. Memory items carry a `generated_memory` provenance "
        "marker and `memory_id`; superseded memory records are included at their "
        "`valid_at` because a timeline is historical.\n\n"
        "Memory items honor the configured `[scope] mode` by default — a "
        "strict-scope workspace sees only its own records, never another "
        "project's. Pass `scope='all'` to span every scope regardless of "
        "config, or an explicit workspace scope to filter to it (mirrors "
        "`recall_memory`'s `scope=` override).\n\n"
        "Args:\n"
        "    query: a natural-language question.\n"
        "    since: optional inclusive lower bound, ISO date (YYYY-MM-DD).\n"
        "    until: optional inclusive upper bound, ISO date (YYYY-MM-DD).\n"
        "    max_results: cap on returned items (default 20).\n"
        "    order: 'desc' (newest first, default) or 'asc' (oldest first).\n"
        "    scope: None follows `[scope] mode`; 'all' spans every scope; any "
        "other value filters memory items to that workspace scope.\n\n"
        "Honest degradation: corpus `corpus_date` is empty until the schema-v10 "
        "refresh stamps it, so the stream is memory-only against a freshly-built "
        "index and fills in corpus dates after refresh.\n"
    )
    return _tool


def _register_facet_recall_tools():
    """Register the facet-routed recall tools + the timeline tool.

    Runs after _register_recall_tools, but facet-covered source tools are not
    registered in the first place. `recall_timeline` is a new meaning-routed
    surface. This is the built-in default.
    """
    # (tool_name, content_types, reconstitute) — content_types is the single
    # routing axis, matched by set-membership. recall_learnings (set ∋ trap) is
    # the unified trap recall: a resolved error and a generalized lesson are
    # both learnings, and reconstitution of multi-chunk error entries is a
    # property of how the source was parsed
    # (only bullet-errors entries split into sibling chunks), so it runs for
    # recall_learnings and is a no-op on hits without siblings.
    _tool_specs = [
        ('recall_decisions', ['decision'], False),
        ('recall_rules',     ['rule'], False),
        ('recall_design',    ['design'], False),
        ('recall_learnings', ['trap'], True),
    ]
    for name, types_, reconstitute in _tool_specs:
        tool_fn = _make_facet_recall_tool(
            name, types_, reconstitute=reconstitute,
        )
        mcp.tool(name=name)(tool_fn)

    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())


# Register per-source tools immediately on import. Config is already loaded
# in the parent module before this module is imported.
import daecore.server as _parent_server  # noqa: E402 -- after mcp is bound

_register_recall_tools(_parent_server._get_config())

# Facet-routed tools register after per-source tools, but facet-covered sources
# are skipped above so there is no register-then-clobber fallback. Facet routing
# is the built-in default: validated at parity with source routing on the golden
# set, so the source-routing fallback for these intents is retired.
_register_facet_recall_tools()
