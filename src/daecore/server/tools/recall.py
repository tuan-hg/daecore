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
    reason = (
        'warmup_mode_active'
        if warmup else
        'empty_source_zone'
        if corpus_size_in_zone == 0 else
        'no_hits_above_threshold'
    )
    return {
        'warmup': bool(warmup),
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


# Register per-source tools immediately on import. Config is already loaded
# in the parent module before this module is imported.
import daecore.server as _parent_server  # noqa: E402 -- after mcp is bound

_register_recall_tools(_parent_server._get_config())
