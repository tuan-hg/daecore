"""Recall tool factory: fixed facet tools (recall_decisions, recall_constraints,
recall_mechanism, recall_procedure, recall_risks), recall_timeline, and
recall_history.

All recall tools are hand-built here — no source-name-based `recall_<name>`
tools are ever minted. Ingestion is unchanged (sources are still parsed,
indexed, and facet-stamped); agents reach that content through the fixed
tools above. Shared retrieval helpers are accessed via the parent module so
patch.object(server, ...) in tests patches the live binding.
"""
from __future__ import annotations

import json
import time

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.workspace.registry import load_registry  # module-level so tests can patch it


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
    # trap facet recall; everything else falls back to `brief`. There is
    # no `recall_expertise` tool — knowledge intent is served by the fixed facet
    # recalls, of which recall_risks absorbs the lesson/error/pitfall axis.
    suggested = 'brief'
    if any(term in query_l for term in knowledge_terms):
        suggested = 'recall_risks'
    import daecore.server as _s
    try:
        building = _s.index_build_in_progress()
    except Exception:
        building = False
    # Check whether the global registry has zero absorbed workspaces. This is
    # advisory only — bare recall never errors, and a corrupt registry here must
    # not propagate (it would violate that invariant).
    no_workspaces = False
    try:
        _reg = load_registry()
        no_workspaces = len(_reg.workspaces) == 0
    except Exception:  # noqa: BLE001 — advisory enrichment must never raise
        pass
    # `building` wins the reason: during the cold first build the index is an
    # empty placeholder, so a zero-result is "still indexing", not a genuinely
    # empty corpus — the agent must not treat it as "no memory exists".
    reason = (
        'index_build_in_progress'
        if building else
        'warmup_mode_active'
        if warmup else
        'no_workspaces_absorbed'
        if no_workspaces else
        'empty_source_zone'
        if corpus_size_in_zone == 0 else
        'no_hits_above_threshold'
    )
    result: dict = {
        'warmup': bool(warmup),
        'index_status': 'building' if building else 'ready',
        'corpus_size_in_zone': int(corpus_size_in_zone),
        'suggested_next_tool': suggested,
        'reason': reason,
    }
    if reason == 'no_workspaces_absorbed':
        result['hint'] = 'No workspaces absorbed — run `daecore absorb <path>`, then `daecore refresh`.'
    return result



# ---------------------------------------------------------------------------
# Facet-routed recall tools (the built-in default)
# ---------------------------------------------------------------------------

# One intent sentence per facet, prepended to each tool's description so an
# agent picks by question shape: mechanism answers "how does this system
# work?", procedure answers "what steps to run?", and they are not
# interchangeable.
_FACET_TOOL_INTENT: dict[str, str] = {
    'decision': (
        'Recall recorded decisions: choices of one option over alternatives, '
        'with their rationale (ADR-style "chose A over B because Z").'
    ),
    'constraint': (
        'Recall active constraints: rules, policies, conventions, and '
        'invariants that must be followed.'
    ),
    'mechanism': (
        'Recall how a system works: how a system, component, schema, API, or '
        'mechanism is structured, connected, or behaves.'
    ),
    'procedure': (
        'Recall how to perform an operation: sequenced actions, commands, or '
        'checklist steps for a task, runbook, operation, or migration.'
    ),
    'trap': (
        'Recall known risks: past failures (traps), bugs, pitfalls, and '
        'resolved errors with root cause and fix.'
    ),
}


def _make_facet_recall_tool(
    tool_name: str,
    content_types: list[str] | None = None,
    *,
    reconstitute: bool = False,
):
    """Build a facet-routed recall operation over the full corpus pool.

    Routes through _search_corpus_by_facets — one meaning-routed surface over
    every memory class (corpus chunks plus indexed memory records). The default
    ranks the WHOLE pool with the facet as a soft OCI weight (membership-
    monotone, no stamp pre-filter), the class visible on every result.
    lifecycle / authority / memory_class / include_derived narrow within the
    pool; content_type is the sanctioned hard facet filter. as_of returns the
    supersession-aware snapshot current at a past time; include_superseded
    attaches a corrected memory's retired predecessor's content.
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
        content_type: str | None = None,
        include_derived: bool = False,
        include_memory: bool = True,
        include_superseded: bool = False,
        as_of: str | None = None,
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

        as_of_dt = None
        if as_of is not None:
            from daecore.memory.as_of import parse_as_of
            try:
                as_of_dt = parse_as_of(as_of)
            except ValueError as e:
                return f"ERROR: {e}"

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
            memory_class, content_type, include_derived, workspace_ids,
            local_workspace_ids, foreign_floor,
        )
        # Query-time memory federation reads the mutable store and activates
        # recalled memories — same reasons recall_memory / recall_timeline /
        # brief bypass the result cache. Corpus-only calls keep caching.
        cached = (
            _s._cache_get(cache_key)
            if not federate_memory and as_of_dt is None
            else None
        )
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
            # Operation default ranks the full corpus pool with the facet as a
            # soft OCI weight (membership-monotone, no stamp pre-filter); an
            # explicit content_type= is the sanctioned hard filter.
            results = _s._search_corpus_by_facets(
                query, q,
                content_types=[content_type] if content_type else None,
                profile_facet=query_facet,
                tool_name=tool_name,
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
            # Install-wide [scope].mode containment, resolved from the REQUEST
            # cwd (the shared active pointer must never decide another
            # session's containment). Resolved OUTSIDE the degradation try
            # below: the historical resolve_history merge reuses it, and a
            # failed memory read must not leave it unbound.
            config = _s._get_config()
            _ws_filter = _s._workspace_containment_filter(config, cwd=request_cwd)
            if federate_memory:
                from daecore.memory import MemoryStore
                from daecore.retrieval.context_composer import retrieve_memory_context
                try:
                    memory_context = retrieve_memory_context(
                        MemoryStore(config),
                        query,
                        limit=max_results,
                        workspace_filter=_ws_filter,
                        searcher=_s._get_searcher(),
                        query_embedding=q,
                        local_workspace_ids=local_workspace_ids,
                        foreign_floor=foreign_floor,
                        include_superseded=include_superseded,
                        # as_of is a read-only historical view — do not activate /
                        # promote the current heads on a time-travel query.
                        record_activation=(as_of_dt is None),
                    )
                    # Relevance-only memory federation (membership-monotone):
                    # the memory channel ranks by relevance like brief, NOT by the
                    # content_types stamp — an off-facet but relevant note still
                    # surfaces (labeled with its type). The prior facet gate here
                    # reproduced, on the memory channel, the corpus stamp's recall loss.
                    memory_items = list(memory_context.get('items', []))
                except Exception:  # noqa: BLE001 — memory channel must never break corpus recall
                    memory_items = []

            as_of_note = ''
            if as_of_dt is not None:
                from daecore.memory import MemoryStore
                from daecore.memory.as_of import apply_as_of, resolve_history
                _as_of_store = MemoryStore(_s._get_config())
                # Corpus rows pass through apply_as_of (no memory_id). The memory
                # axis additionally pulls in the query's supersession-chain
                # predecessors (relevance-only, no facet gate), so a term that
                # lives only in a retired version still surfaces — and
                # SUPERSEDED-only keeps archived/quarantined records hidden. Only
                # when memory is actually being federated.
                results, _sub_c, _drop_c, _exp_c = apply_as_of(
                    results, as_of_dt, _as_of_store,
                    # Corpus rows carry no memory_id and pass through
                    # untouched, so this is inert for them. It matters because
                    # the corpus channel can also return memory-class rows: any
                    # that arrive get their chain walk contained rather than
                    # resolved store-wide.
                    workspace_filter=_ws_filter,
                )
                _sub_m = _drop_m = _exp_m = 0
                if federate_memory:
                    memory_items, _sub_m, _drop_m, _exp_m = resolve_history(
                        memory_items, query, as_of_dt, _as_of_store,
                        limit=max_results,
                        # The predecessor scan is store-wide; re-apply the
                        # same containment the live read used or a historical
                        # query would re-admit foreign-workspace predecessors.
                        workspace_filter=_ws_filter,
                    )
                as_of_note = (
                    f"\n\n_as_of {as_of}: substituted {_sub_c + _sub_m}, "
                    f"dropped {_drop_c + _drop_m}, expanded {_exp_c + _exp_m} "
                    f"(versions current at that time)._"
                )

            t = time.perf_counter()

            from daecore.server.formatting import (
                format_memory_results as _format_memory_results,
            )
            from daecore.server.formatting import (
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
            if as_of_note:
                body = body + as_of_note
            _s._profile_recall('format', (time.perf_counter() - t) * 1000)
            hits = len(results) + len(memory_items)
            if not federate_memory and as_of_dt is None:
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

    intent = _FACET_TOOL_INTENT.get(query_facet, '')
    intent_line = f"{intent}\n\n" if intent else ''
    _tool.__name__ = tool_name
    _tool.__doc__ = (
        f"{intent_line}"
        f"Recall operation for the '{query_facet}' facet: ranks the full "
        f"hybrid-search pool over every memory class — corpus docs plus "
        f"written/imported memory records — leaning toward the facet by a soft "
        f"posterior weight (no hard stamp pre-filter), the class attributed on "
        f"each result.\n\n"
        f"Args:\n"
        f"    query: a natural-language question.\n"
        f"    threshold: dense-cosine floor in [0,1] (default 0.20).\n"
        f"    max_results: cap on returned hits (default 20).\n"
        f"    lifecycle: optional lifecycle_state filter (AND-combined).\n"
        f"    authority: optional authority filter (AND-combined).\n"
        f"    memory_class: optional class filter "
        f"(corpus | written | imported | derived).\n"
        f"    content_type: optional sanctioned HARD facet filter — narrows "
        f"membership to chunks stamped with this content_type. Default None "
        f"ranks the full pool (the facet stays a soft weight).\n"
        f"    include_derived: admit derived (shelf-class) memories "
        f"(default False).\n"
        f"    include_memory: also surface facet-matching generated memory "
        f"from store.enc at query time (default True). Corpus-only when "
        f"False; memory is lower-authority evidence.\n"
        f"    include_superseded: attach a corrected memory winner's retired "
        f"predecessor content (default False; heavier store read).\n"
        f"    as_of: ISO-8601 timestamp for bi-temporal recall — returns the "
        f"version of each memory current at that time (supersession-aware). "
        f"Omit for current state."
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
        as_of: str | None = None,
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
        request_cwd = _s._extract_request_cwd(ctx)

        as_of_dt = None
        if as_of is not None:
            from daecore.memory.as_of import parse_as_of
            try:
                as_of_dt = parse_as_of(as_of)
            except ValueError as e:
                return f"ERROR: {e}"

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
            # Containment resolves from THIS request's cwd, never the shared
            # active pointer another concurrent session may have set.
            request_cwd=request_cwd,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        as_of_note = ''
        if as_of_dt is not None:
            from daecore.memory import MemoryStore
            from daecore.memory.as_of import apply_as_of
            config = _s._get_config()
            results, _sub, _drop, _exp = apply_as_of(
                results, as_of_dt, MemoryStore(config),
                # The merged stream carries memory rows, and the chain walk
                # loads their predecessors straight from the store — so the
                # containment the merge already applied has to be re-applied
                # here, resolved from THIS request's cwd, or a historical
                # timeline discloses foreign-workspace versions.
                workspace_filter=_s._workspace_containment_filter(
                    config, cwd=request_cwd,
                ),
            )
            as_of_note = (
                f"\n\n_as_of {as_of}: substituted {_sub}, dropped {_drop}, "
                f"expanded {_exp} (versions current at that time)._"
            )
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
        if as_of_note:
            body = body + as_of_note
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
        "Memory items honor the install-wide `[scope] mode` containment — "
        "`all` (the multi-workspace default) spans everything, `strict` "
        "restricts to records attributed to the active workspace, `relaxed` "
        "adds unattributed ones. Generated memory is federated: there is no "
        "per-call workspace selector.\n\n"
        "Args:\n"
        "    query: a natural-language question.\n"
        "    since: optional inclusive lower bound, ISO date (YYYY-MM-DD).\n"
        "    until: optional inclusive upper bound, ISO date (YYYY-MM-DD).\n"
        "    max_results: cap on returned items (default 20).\n"
        "    order: 'desc' (newest first, default) or 'asc' (oldest first).\n"
        "    as_of: ISO-8601 timestamp — reconstruct the stream as believed at "
        "that time (each thread shown at the version current then).\n\n"
        "Honest degradation: corpus `corpus_date` is empty until the schema-v10 "
        "refresh stamps it, so the stream is memory-only against a freshly-built "
        "index and fills in corpus dates after refresh.\n"
    )
    return _tool


def _make_history_recall_tool():
    """Build the `recall_history` tool: a parameter-less recency browse.

    Returns the most-recently-modified items across corpus + written + imported
    memory, newest first. No query, no knobs, no embedding. Derived (shelf-class)
    memory is excluded. Non-mutating: does not bump recall_count on any record.

    Complements recall_timeline (topic bi-temporal evolution, ordered by
    valid_at) and recall_memory (semantic relevance) with the RECENCY axis.
    Against a freshly-built index the result is memory-only; corpus items fill
    in once corpus_date is stamped (schema-v10+ refresh).
    """
    tool_name = 'recall_history'

    @mcp_tool_guard(tool_name, breach_check=True)
    def _tool(ctx=None) -> str:
        import daecore.server as _s
        from daecore.observability import query_log
        from daecore.server.formatting import format_history_results

        _s._check_mcp_rate_limit(tool_name, ctx)
        t0 = time.perf_counter()
        agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
        request_cwd = _s._extract_request_cwd(ctx)

        # No result cache: reads the mutable memory store (records.jsonl)
        # directly. A remember() between two calls would otherwise serve a
        # stale hit. Mirrors recall_timeline and recall_memory on this point.
        _s._profile_recall('cache_miss')
        t = time.perf_counter()
        # Containment resolves from THIS request's cwd, never the shared
        # active pointer another concurrent session may have set.
        results = _s._search_history_merged(
            _s._HISTORY_MAX_RESULTS, request_cwd=request_cwd,
        )
        _s._profile_recall('search_total', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()

        parts = format_history_results(results)
        if parts:
            body = '\n'.join(parts)
        else:
            no_match_msg = 'No recent activity found (memory store empty or corpus undated).'
            metadata = empty_result_metadata(
                query='',
                corpus_size_in_zone=0,
                warmup=False,
            )
            body = f'{no_match_msg}\n\nmetadata: {json.dumps(metadata, sort_keys=True)}'

        _s._profile_recall('format', (time.perf_counter() - t) * 1000)
        hits = len(results)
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
            query='',
            results=results or [],
            duration_ms=elapsed_ms,
            cache_hit=False,
            max_results=_s._HISTORY_MAX_RESULTS,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=None,
            expansion=None,
        )
        try:
            from daecore.observability.event_log import append_mcp_event
            _scope_cfg = _s._get_config().scope
            _scope_info = {
                "mode": _scope_cfg.mode,
                "auto_detected": _scope_cfg._auto_detected,
            }
            append_mcp_event(
                "read_audit",
                "info",
                tool=tool_name,
                records_read=hits,
                scores=[],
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
        "Parameter-less recency browse: 'what was just worked on?'\n\n"
        "Returns the most-recently-MODIFIED items across corpus + written + "
        "imported memory, newest first (up to 25 items). No query, no knobs.\n\n"
        "Ordering signal:\n"
        "  - Memory records: ordered by updated_at (true wall-clock write time).\n"
        "  - Corpus docs: ordered by corpus_date (frontmatter/git-commit date).\n\n"
        "Derived (shelf-class) memory is excluded. Non-mutating: does not bump "
        "recall_count on any record.\n\n"
        "Complements recall_timeline (topic bi-temporal evolution ordered by "
        "valid_at) and recall_memory (semantic relevance) with the RECENCY axis.\n\n"
        "Honest degradation: corpus items appear only when corpus_date is stamped "
        "(schema-v10+ index refresh); against a freshly-built index the result is "
        "memory-only, which is acceptable and never errors."
    )
    return _tool


def _register_facet_recall_tools():
    """Register the fixed recall tools: facet-routed + timeline + history.

    The entire public recall surface is fixed here — no per-source
    `recall_<name>` tools are ever registered. Ingestion is unchanged; sources
    are still parsed, indexed, and facet-stamped; agents reach them through
    these tools.
    """
    # (tool_name, content_types, reconstitute) — content_types is the single
    # routing axis, matched by set-membership. recall_risks (set ∋ trap) is
    # the unified trap recall: a resolved error and a generalized lesson are
    # both risk evidence, and reconstitution of multi-chunk error entries is a
    # property of how the source was parsed
    # (only bullet-errors entries split into sibling chunks), so it runs for
    # recall_risks and is a no-op on hits without siblings.
    _tool_specs = [
        ('recall_decisions',   ['decision'], False),
        ('recall_constraints', ['constraint'], False),
        ('recall_mechanism',   ['mechanism'], False),
        ('recall_procedure',   ['procedure'], False),
        ('recall_risks',       ['trap'], True),
    ]
    for name, types_, reconstitute in _tool_specs:
        tool_fn = _make_facet_recall_tool(
            name, types_, reconstitute=reconstitute,
        )
        mcp.tool(name=name)(tool_fn)

    mcp.tool(name='recall_timeline')(_make_timeline_recall_tool())
    mcp.tool(name='recall_history')(_make_history_recall_tool())


# Register all fixed recall tools immediately on import. The parent module
# (mcp + config) is fully initialized before this module is imported.

_register_facet_recall_tools()
