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
    suggested = 'prepare_agent_context'
    if any(term in query_l for term in knowledge_terms):
        suggested = 'recall_expertise'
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
    other = [s for s in all_sources if s.name != current_source_name and s.purpose]
    if not other:
        return ""
    rows = "\n".join(
        f"  - recall_{s.name}: {s.purpose}"
        for s in other
    )
    return (
        "If the question's intent fits a different source, try one of:\n"
        f"{rows}\n"
        "Or `prepare_brief(query)` for an opt-in cross-source view."
    )


def _make_recall_tool(source, all_sources):
    """Build a `recall_<name>` MCP tool function for one source.

    Note: per-source ``recall_<name>`` tools do not accept a ``scope=``
    parameter (deferred). Scope filtering is applied automatically from
    the server-detected current scope. Only ``recall_memory`` and
    ``remember`` accept an explicit ``scope=`` override.
    """
    label = source.name.replace('_', ' ').title()
    tool_name = f'recall_{source.name}'
    routing_nudge = _routing_nudge(source.name, all_sources)

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(query: str, threshold: float = 0.20, max_results: int = 20,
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

        cache_key = (tool_name, query, threshold, max_results)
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
                top_n=max(max_results, 20),
                dense_threshold=threshold,
                reconstitute=source.reconstitute,
            )
            _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            from daecore.server.formatting import (
                format_errors_style as _format_errors_style,
            )
            from daecore.server.formatting import (
                format_lessons_style as _format_lessons_style,
            )
            from daecore.server.formatting import (
                format_simple_results as _format_simple_results,
            )
            if source.parser == 'bullet_lessons':
                parts = _format_lessons_style(label, results)
            elif source.parser == 'bullet_errors':
                parts = _format_errors_style(label, results)
            else:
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
        f"the answer is in a different source — see `prepare_brief(query)` "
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


def _register_recall_tools(config):
    """One `recall_<source>` tool per [[sources]] entry."""
    for source in config.sources:
        tool_fn = _make_recall_tool(source, config.sources)
        mcp.tool(name=f'recall_{source.name}')(tool_fn)


# ---------------------------------------------------------------------------
# Facet-routed recall tools (default-off; enabled by DAECORE_FACET_ROUTING)
# ---------------------------------------------------------------------------

# Imported here for callers that access it via recall module after server init.
# Do NOT move to module-level top-of-file: search.py is safe to import standalone
# but recall.py itself triggers the full server chain, so we only expose the symbol
# once this module is already being loaded (which only happens after mcp is bound).
from daecore.server.search import _has_resolution_evidence  # noqa: E402, F401


def _apply_facet_discriminator(
    results: list[dict],
    *,
    errors_mode: bool,
    lessons_mode: bool,
) -> list[dict]:
    """Filter facet-search results by the errors/lessons discriminator.

    errors_mode: keep only results whose content carries resolution evidence
      (a resolved incident with root cause / fix).
    lessons_mode: drop results that are content_type=='trap' AND carry
      resolution evidence — a resolved trap belongs to the errors domain, not
      the lessons domain. Non-trap content (e.g. 'pattern') is never dropped,
      even if it happens to mention a root cause.

    Both flags off → results returned unchanged. Mutual exclusivity is not
    enforced here; callers pass at most one mode.

    See: docs/daecore/rfcs/semantic-routing.md
    """
    if errors_mode:
        return [r for r in results if _has_resolution_evidence(r.get('content', ''))]
    if lessons_mode:
        return [
            r for r in results
            if not (
                r.get('content_type') == 'trap'
                and _has_resolution_evidence(r.get('content', ''))
            )
        ]
    return results


def _make_facet_recall_tool(
    tool_name: str,
    content_types: list[str],
    *,
    errors_mode: bool = False,
    lessons_mode: bool = False,
):
    """Build a facet-routed recall tool scoped to the given content_type(s).

    Mirrors _make_recall_tool but routes through _search_corpus_by_facets
    instead of _search_source. lifecycle and authority are passed through to
    the facet search so callers can narrow within a content_type. as_of is
    accepted for forward-compatibility but currently unused.

    errors_mode: keep only results that have resolution evidence.
    lessons_mode: drop results that are content_type=='trap' AND have
      resolution evidence (trap + resolution = errors domain, not lessons).

    See: docs/daecore/rfcs/semantic-routing.md
    """
    label = tool_name.replace('recall_', '').replace('_', ' ').title()

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(
        query: str,
        threshold: float = 0.20,
        max_results: int = 20,
        lifecycle: str | None = None,
        authority: str | None = None,
        as_of: str | None = None,  # TODO: recency filtering (accepted, unused)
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

        cache_key = (tool_name, query, threshold, max_results, lifecycle, authority)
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
            # The errors/lessons discriminator drops a subset of hits AFTER
            # retrieval, so a top_k of exactly max_results would let a
            # discriminated-out hit occupy a returned position and starve a
            # valid hit ranked just below the cap (recall_errors under-filling,
            # and the inverse for recall_lessons). Over-fetch first,
            # discriminate, then trim — mirroring the over-fetch idiom in
            # _search_corpus_timeline.
            discriminating = errors_mode or lessons_mode
            fetch_k = (
                min(max_results * 5, _s._MCP_MAX_RESULTS)
                if discriminating
                else max_results
            )
            results = _s._search_corpus_by_facets(
                query, q,
                content_types=content_types,
                lifecycle=lifecycle,
                authority=authority,
                top_k=fetch_k,
                top_n=max(fetch_k, 20),
                dense_threshold=threshold,
            )
            _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
            t = time.perf_counter()

            # Apply discriminator filters before formatting, then trim to the
            # caller's cap (the over-fetch above kept enough survivors to fill).
            if discriminating:
                results = _apply_facet_discriminator(
                    results,
                    errors_mode=errors_mode,
                    lessons_mode=lessons_mode,
                )[:max_results]

            from daecore.server.formatting import (
                format_simple_results as _format_simple_results,
            )
            parts = _format_simple_results(label, results)
            if parts:
                body = '\n'.join(parts)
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
        f"Facet-routed hybrid search scoped to content_type(s): "
        f"{content_types}.\n\n"
        f"Args:\n"
        f"    query: a natural-language question.\n"
        f"    threshold: dense-cosine floor in [0,1] (default 0.20).\n"
        f"    max_results: cap on returned hits (default 20).\n"
        f"    lifecycle: optional lifecycle_state filter (AND-combined).\n"
        f"    authority: optional authority filter (AND-combined).\n"
        f"    as_of: accepted for forward-compatibility; currently unused.\n\n"
        f"See: docs/daecore/rfcs/semantic-routing.md"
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
        "See: docs/daecore/rfcs/semantic-routing.md"
    )
    return _tool


def _register_facet_recall_tools():
    """Register the facet-routed recall tools + the timeline tool.

    Runs alongside (not replacing) _register_recall_tools. Because FastMCP
    uses last-write-wins for duplicate tool names, the 4 facet registrations
    override the source-routing tools of the same names when
    DAECORE_FACET_ROUTING is enabled. `recall_timeline` is a new name (no
    override) gated behind the same flag.

    See: docs/daecore/rfcs/semantic-routing.md
    """
    _tool_specs = [
        ('recall_decisions', ['decision'], False, False),
        ('recall_rules',     ['rule', 'constraint'], False, False),
        ('recall_lessons',   ['trap', 'pattern', 'heuristic', 'debunked'], False, True),
        ('recall_errors',    ['trap'], True, False),
    ]
    for name, types_, errors_mode, lessons_mode in _tool_specs:
        tool_fn = _make_facet_recall_tool(
            name, types_,
            errors_mode=errors_mode,
            lessons_mode=lessons_mode,
        )
        mcp.tool(name=name)(tool_fn)

    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())


# Register per-source tools immediately on import. Config is already loaded
# in the parent module before this module is imported.
import daecore.server as _parent_server  # noqa: E402 -- after mcp is bound

_register_recall_tools(_parent_server._get_config())

# Facet-routed tools registered after source-routing tools so that the 4
# shared names (recall_decisions, recall_rules, recall_lessons, recall_errors)
# are overridden by the facet versions when the flag is on. Default-off.
from daecore.server.search import _facet_routing_enabled as _fre  # noqa: E402
if _fre():
    _register_facet_recall_tools()
