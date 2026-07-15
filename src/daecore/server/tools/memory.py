"""Memory MCP tools: recall_memory, remember, brief.

Patchable parent-module helpers (_embed, _search_source, etc.) are resolved
through the module at call time so patch.object(server, ...) in tests works.
The @mcp.tool() decorator fires at import time using the `mcp` instance created
early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import logging
import time

from mcp.server.fastmcp import Context

from daecore.memory.coordinates import EpistemicClass
from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)


def _workspace_attribution_label(workspace_id: str | None) -> str:
    """Human label for a write's origin-workspace attribution.

    Attribution degrades VISIBLY: an unresolvable request cwd yields an
    explicit "unattributed" label rather than an invented identity.
    """
    if workspace_id is None:
        return (
            'unattributed — the request cwd is not a registered workspace '
            '(run `daecore absorb` there to attribute future writes)'
        )
    try:
        from daecore.workspace.registry import load_registry

        entry = load_registry().get(workspace_id)
        if entry is not None:
            return f'{entry.display_name} ({workspace_id})'
    except Exception:  # noqa: BLE001 — labeling only; the stamp already happened
        pass
    return workspace_id


def _format_remember_success_body(
    record_id: str,
    wal_record: dict[str, object],
    *,
    workspace_label: str,
    agent_runtime: str | None,
) -> str:
    lines = [
        f"Stored `{record_id}`",
        'status: candidate | facets: classified at flush (async)',
        'durability: WAL acknowledged; background flush pending',
        f"workspace: {workspace_label}",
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
@mcp_tool_guard('recall_memory', breach_check=True)
def recall_memory(
    query: str,
    max_results: int = 20,
    include_candidates: bool = True,
    include_superseded: bool = False,
    as_of: str | None = None,
    ctx: Context | None = None,
) -> str:
    """Hybrid search over generated adaptive memory (peer source to canonical recalls).

    **Intent it answers:** what has this workspace remembered about <topic>?
    Returns lifecycle-gated memory items with their tier / state / authority
    surfaced, so the calling agent can weigh them against canonical evidence.

    **Use when:** an agent wants memory-specific introspection ("what has been
    learned about X?", "is there an active note on Y?") without going through
    the unified composer. Canonical context is NOT layered in — call
    `brief(task)` instead for canonical + memory in
    one packet with authority precedence rendered.

    **Authority:** results carry `authority='generated_memory'`. Treat as
    lower default authority than canonical corpus, but not automatically wrong
    on conflict: canon may be stale and generated memory may be correct.
    Investigate evidence, recency, and provenance before resolving.

    **State filter:** by default `recall_memory` includes candidates
    so freshly-written memories (which land in `state='candidate'` per
    Decision 3 tiered-trust) can surface and feed the promotion gate
    via `activate(query=)` — without this, the cold-start case where
    the first agent recall after a write would filter out every
    record. The lifecycle scoring already penalises CANDIDATE records
    by -0.14 so they rank lower than ACTIVE / VALIDATED ones; agents
    can read the `state` and `authority` labels on each result.
    Pass `include_candidates=False` to match the stricter
    `brief` gating (e.g., when feeding canonical-
    augmented context to a downstream consumer that should see only
    promoted memories). Overload-flagged memories are always
    suppressed regardless.

    **Workspace posture:** generated memory is federated across workspaces —
    there is no per-call workspace selector. Under the default `global`
    posture, memory attributed to the active workspace gets a soft relevance
    boost; foreign-origin memory must clear the foreign dense floor;
    unattributed memory is admitted unboosted. The sole containment policy is
    the install-wide `[scope] mode` (`strict` restricts to the active
    workspace's attributed records, `relaxed` adds unattributed ones,
    `all` — the multi-workspace default — spans everything).

    Each call activates the returned memories (recall_count++) — recall is
    itself a lifecycle event. Caching is bypassed for the same reason.

    Args:
        query: a natural-language question. Same shape constraints as
            `recall_<source>` tools; dense retrieval works best on
            question-passage shapes.
        max_results: cap on returned memories (default 20).
        include_superseded: opt-in heavy read. When True, a returned winner (a
            memory that corrected another) carries the retired original's content
            under `correction.original`, fetched by id from the store — the loser
            is reaped from the index, so it never surfaces as its own result.
            Default False; the cheap winner-side provenance (`correction`:
            corrected id + reason) is always present.
        as_of: ISO-8601 timestamp for bi-temporal recall — return each memory
            at the version current at that time (supersession-aware). Omit for
            current state.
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

    as_of_dt = None
    if as_of is not None:
        from daecore.memory.as_of import parse_as_of
        try:
            as_of_dt = parse_as_of(as_of)
        except ValueError as e:
            return f"ERROR: {e}"

    config = _s._get_config()
    scope_config = getattr(config, 'scope', None)
    scope_mode = getattr(scope_config, 'mode', 'all')
    _request_cwd = _s._extract_request_cwd(ctx)
    _active_ws = _s._resolve_active_workspace(cwd=_request_cwd)
    # Install-wide containment policy ([scope].mode) as a workspace-attribution
    # admit-set — the shared builder every memory read surface uses. The
    # active workspace and mode stay as locals because the pending-write
    # overlay and the zero-result message render them.
    _workspace_filter = _s._workspace_containment_filter(config, cwd=_request_cwd)
    # Global-posture soft scoping for the memory axis: recall_memory under the
    # `global` default boosts active-workspace-origin memory and floor-gates
    # foreign-origin memory, mirroring the corpus axis.
    _, _local_workspace_ids, _foreign_floor = _s._resolve_scoping(
        config, None, cwd=_request_cwd
    )
    store = MemoryStore(config)
    # Hybrid memory recall: the searcher + query embedding route retrieval
    # through the shared index's written/imported rows; the lexical scorer
    # is the in-function fallback when the index has no memory rows.
    try:
        _searcher = _s._get_searcher()
        _q_emb = _s._embed(query)
    except Exception:  # noqa: BLE001 — no index is a valid state here
        _searcher, _q_emb = None, None
    memory_context = retrieve_memory_context(
        store, query, limit=max_results,
        include_candidates=include_candidates,
        include_superseded=include_superseded,
        searcher=_searcher, query_embedding=_q_emb,
        local_workspace_ids=_local_workspace_ids,
        foreign_floor=_foreign_floor,
        workspace_filter=_workspace_filter,
        # An as_of query is a read-only historical view ("what was believed at
        # T?"); it must NOT reinforce or promote today's active head. Suppress
        # activation on the time-travel path; normal recall still activates.
        record_activation=(as_of_dt is None),
    )
    items = memory_context.get('items', [])

    # The WriteQueue memtable holds CURRENT, unflushed writes: they have no
    # historical interval and cannot be the belief at a past T. Skip the overlay
    # on a time-travel read so a pending write can't contaminate the historical
    # view — apply_as_of can't time-bound a row it cannot load from the durable
    # store, so an appended pending row would otherwise pass through unchanged.
    if as_of_dt is None:
        try:
            wq = _s._get_write_queue()
            raw_memtable = wq.scan(query, limit=max_results)
            filtered = _s._workspace_filter_memtable_entries(
                raw_memtable,
                scope_mode,
                _active_ws,
            )
            seen_ids = {it.get('memory_id') for it in items}
            for row in filtered:
                rid = row.get('chunk_id')
                if not rid or rid in seen_ids:
                    continue
                if row.get('scanner_flagged'):
                    # A scanner-flagged pending write is withheld from recall like
                    # its durable counterpart; it surfaces only via the operator
                    # review path.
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

    as_of_note = ''
    if as_of_dt is not None:
        # Time-travel read. Resolve the candidate set to the versions current at
        # T AND augment it with the query's supersession-chain predecessors, so a
        # term that lives ONLY in a retired version surfaces even when unrelated
        # active hits are present (resolving just the current set would silently
        # drop it — the prior `not items` gate had exactly that hole). The
        # historical scan is restricted to SUPERSEDED records so lifecycle-hidden
        # archived/quarantined memories never resurface.
        from daecore.memory.as_of import resolve_history
        items, _sub, _drop, _exp = resolve_history(
            items, query, as_of_dt, store, limit=max_results,
            # The predecessor scan is store-wide; re-apply the same
            # containment the live read used or a historical query would
            # re-admit foreign-workspace predecessors.
            workspace_filter=_workspace_filter,
        )
        as_of_note = (
            f"\n\n_as_of {as_of}: substituted {_sub}, dropped {_drop}, "
            f"expanded {_exp} (versions current at that time; supersession "
            f"predecessors included)._"
        )

    from daecore.server.formatting import format_memory_results as _format_memory_results
    parts = _format_memory_results('Generated Memory', items)
    if parts:
        body = '\n'.join(parts)
    elif _workspace_filter is not None:
        if _active_ws is not None:
            contained = f"attributed to the active workspace (`{_active_ws}`)"
            if scope_mode == 'relaxed':
                contained += " or unattributed to any workspace"
        elif scope_mode == 'relaxed':
            contained = (
                "unattributed to any workspace (no active workspace resolved; "
                "relaxed mode still admits unattributed records)"
            )
        else:
            contained = (
                "attributed to an active workspace (none resolved — strict mode "
                "admits nothing from an unregistered directory)"
            )
        body = (
            f"No matching generated memory {contained} above lifecycle "
            f"gates. `[scope].mode = \"{scope_mode}\"` contains recall to "
            "workspace-attributed records; set `[scope].mode = \"all\"` to "
            "span all generated memory, or use `brief(task)` / a targeted "
            "recall tool for canonical evidence."
        )
    else:
        body = (
            'No matching generated memory found above lifecycle gates. '
            'For canonical evidence on this topic, try `brief(task)` or a '
            'targeted recall tool (`recall_risks`, `recall_decisions`, '
            '`recall_constraints`, `recall_mechanism`, `recall_procedure`).'
        )
    if as_of_note:
        body = body + as_of_note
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
    ctx: Context | None = None,
) -> str:
    """Write, store, save, or remember durable agent memory in the store.

    **Intent it answers:** record an insight, observation, decision, or
    constraint that future recalls should be able to surface. This is the
    write counterpart to `recall_memory`.

    **Free-form write:** no type tags. The comprehension classifier reads
    the content and stamps the facet set it asserts ({trap, decision,
    constraint, mechanism, procedure}; `observation` when nothing clears
    its threshold), with the full per-facet posteriors stored on the record. Durability derives
    from the stamps — asserted facets are evergreen, observations decay on
    the short horizon — so write the insight clearly and the routing
    follows.

    **Lazy-loaded tool discovery:** if a client exposes only matched tools and
    `remember` is not visible, discover/search for "Daecore remember write
    durable memory" or "store/save agent memory", then call this tool. Do not
    use `brief` as a substitute; `brief` is retrieval-only and will not persist
    memory.

    **Trust model:** writes from this tool land in `state='candidate'`
    (per ADR Decision 3 tiered-trust). Promotion to `state='active'`
    (visible to default `recall_memory` filters) happens automatically
    when the same record surfaces under at least 2 distinct queries —
    relevance is earned, not asserted. Producer attribution is
    server-stamped from the MCP `clientInfo.name` handshake; agents
    cannot fake or omit it.

    **Workspace attribution:** the server stamps the record's origin
    workspace (`workspace_id`) from the request's working directory,
    resolved against the workspace registry. A cwd outside every registered
    workspace stores the memory unattributed — visibly, never under an
    invented identity. Attribution is provenance plus a soft ranking prior;
    it never hides the memory from other workspaces.

    **System-driven fields:** `confidence` and `tags` are not agent-settable —
    confidence derives from the classifier's facet posterior, and tags carry
    system provenance (coactivation, import). State the insight; the routing,
    durability, and confidence follow from the classification.

    Args:
        content: the memory body — coherent free-form prose. State the
            insight directly; one distinct insight per call.

    Returns: the new (or dedup-reinforced) memory record's id and a
    compact lifecycle summary.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStoreWriteError
    from daecore.store.write_queue import MemTableFullError, WriteQueue

    _s._check_mcp_rate_limit('remember', ctx)
    agent_runtime, _agent_session = _s._extract_agent_attribution(ctx)
    # Resolve write provenance from the SAME per-request cwd the relay stamps for
    # recall (recall / recall_memory call _extract_request_cwd too) -- NOT the
    # daemon-global pointer. The daemon is a singleton serving concurrent sessions
    # from different repos; resolving the workspace at the global pointer (or
    # later, at async drain time) can stamp a write under whichever repo was last
    # active. Resolve here, at request handling, and carry it on the WAL record
    # so the drainer never re-resolves against a since-changed pointer. cwd absent
    # (cold CLI / pre-cwd relay) -> the pointer, the prior behavior.
    _request_cwd = _s._extract_request_cwd(ctx)
    resolved_workspace_id = _s._resolve_active_workspace(cwd=_request_cwd)

    from daecore.memory.schema import (
        MemoryTier as _MemoryTier,
    )
    from daecore.memory.schema import (
        memory_id as _memory_id,
    )
    from daecore.memory.store import (
        TIER_CONTENT_BYTE_LIMITS as _MEM_LIMITS,
    )
    from daecore.memory.store import (
        _constrain_content as _mem_constrain,
    )

    # The id is content-addressed, tier-free, and workspace-free; constrain at
    # the widest (LONG) byte budget for the id computation. If the classified
    # tier lands narrower and truncates, the stored id can differ for oversized
    # content — the success body labels the id accordingly.
    constrained_content_for_id, _ = _mem_constrain(
        content, _MEM_LIMITS[_MemoryTier.LONG],
    )
    record_id = _memory_id(constrained_content_for_id)

    wal_record = {
        "id": record_id,
        "content": content,
        "types": None,
        "tier": None,
        "workspace_id": resolved_workspace_id,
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
        workspace_label=_workspace_attribution_label(resolved_workspace_id),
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
@mcp_tool_guard('brief', breach_check=True)
def brief(
    task: str,
    *,
    ctx: Context | None = None,
    max_corpus: int = 10,
    max_memory: int = 10,
    source_profile: str | None = None,
    as_of: str | None = None,
    format: str = 'markdown',
) -> str:
    """Retrieval-only composed, budget-aware orientation bundle for a task.

    **Use when:** the agent needs one smart context packet before planning,
    coding, reviewing, or deciding whether workspace context should affect the
    current task. Runs live/configured canonical corpus retrieval (rules, ADRs,
    docs, runbooks, design/spec canon; subject to index freshness) and generated
    memory retrieval as separate channels, applies memory lifecycle gates, then
    returns a source-aware context bundle where canonical evidence carries
    higher default authority, but conflict still requires investigation because
    canon may be stale and generated memory may be correct.

    **Does not write memory:** `brief` never persists generated memory. If the
    intent is to remember, write, store, save, or note a durable insight for
    future sessions, call `remember(content)` instead.

    Default budget is **10 corpus + 10 memory = 20 chunks total**. Corpus side
    pools all `[[sources]]` together and picks the top-`max_corpus` by composite
    score (no per-source quota). Memory side returns up to `max_memory` items
    after lifecycle gates.

    Args:
        task: the task or question, in natural language. A file's key terms
            or a pasted heading work too — phrasing need not match source
            vocabulary.
        max_corpus: total canonical-corpus chunks across all sources (default 10).
        max_memory: lifecycle-gated memory items (default 10).
        source_profile: optional retrieval profile for automatic context
            injectors. `reflex_actionable` searches trap-log sources
            (lessons/errors) only; `reflex_planning` searches
            decisions/rules/docs sources plus a small trap budget. Leave
            unset for the normal global corpus search.
        as_of: optional ISO-8601 timestamp for a bi-temporal snapshot — returns
            the corpus + memory versions current at that time (supersession-
            aware). Omit for current state.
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

    _s._check_mcp_rate_limit('brief', ctx)
    t0 = time.perf_counter()
    try:
        query = _s._clamp_query(task)
    except ValueError as e:
        return f"ERROR: {e}"
    config = _s._get_config()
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

    as_of_dt = None
    if as_of is not None:
        from daecore.memory.as_of import parse_as_of
        try:
            as_of_dt = parse_as_of(as_of)
        except ValueError as e:
            return f"ERROR: {e}"

    q = _s._embed(query)
    _request_cwd = _s._extract_request_cwd(ctx)
    if source_profile is None:
        corpus_results = _s._search_corpus(
            query,
            q,
            top_k=max_corpus,
            top_n=max(max_corpus * 4, 20),
            dense_threshold=0.20,
            cwd=_request_cwd,
        )
    else:
        corpus_results = _s._search_corpus_for_profile(
            query,
            q,
            source_profile=source_profile,
            top_k=max_corpus,
            dense_threshold=0.20,
            cwd=_request_cwd,
        )
    # Install-wide [scope].mode containment, resolved from the REQUEST cwd
    # (the shared active pointer must never decide another session's
    # containment). Resolved OUTSIDE the degradation try: the historical
    # resolve_history merge reuses it, and a failed memory read must not
    # leave it unbound.
    _ws_filter = _s._workspace_containment_filter(config, cwd=_request_cwd)
    try:
        memory_context = retrieve_memory_context(
            MemoryStore(config),
            query,
            limit=max_memory,
            workspace_filter=_ws_filter,
            searcher=_s._get_searcher(),
            query_embedding=q,
            # as_of is a read-only historical view — do not activate / promote
            # the current heads on a time-travel query.
            record_activation=(as_of_dt is None),
        )
    except (OSError, MemoryStoreWriteError) as exc:
        memory_context = {
            'items': [],
            'filtered_total': 1,
            'filtered_reasons': {
                'memory_store_unavailable': f'{exc.__class__.__name__}: {exc}',
            },
        }
    as_of_note = ''
    as_of_status = None
    if as_of_dt is not None:
        try:
            from daecore.memory.as_of import apply_as_of, resolve_history
            _as_of_store = MemoryStore(config)
            corpus_results, _sub_c, _drop_c, _exp_c = apply_as_of(
                corpus_results, as_of_dt, _as_of_store
            )
            _hist_items, _sub_m, _drop_m, _exp_m = resolve_history(
                memory_context.get('items', []), query, as_of_dt, _as_of_store,
                limit=max_memory,
                # The predecessor scan is store-wide; re-apply the same
                # containment the live read used or a historical query would
                # re-admit foreign-workspace predecessors.
                workspace_filter=_ws_filter,
            )
            memory_context['items'] = _hist_items
            as_of_status = {
                'requested': as_of,
                'applied': True,
                'substituted': _sub_c + _sub_m,
                'dropped': _drop_c + _drop_m,
                'expanded': _exp_c + _exp_m,
            }
            as_of_note = (
                f"\n\n_as_of {as_of}: substituted {as_of_status['substituted']}, "
                f"dropped {as_of_status['dropped']}, expanded "
                f"{as_of_status['expanded']} (versions current at that time)._"
            )
        except (OSError, MemoryStoreWriteError):
            # Store unavailable: a bi-temporal view needs the store, so degrade
            # to the current-state bundle rather than failing the brief — but SAY
            # SO (markdown note + bundle status), never silently: the caller asked
            # for a historical view and must not mistake current state for it.
            as_of_status = {
                'requested': as_of,
                'applied': False,
                'reason': 'memory_store_unavailable',
            }
            as_of_note = (
                f"\n\n_as_of {as_of}: could not be applied (memory store "
                f"unavailable); showing current state._"
            )
    bundle = compose_context_bundle(
        query,
        corpus_results,
        memory_context,
        max_corpus=max_corpus,
        max_memory=max_memory,
    )
    if as_of_status is not None:
        # Surface as_of status in the bundle so format='json' is honest: an
        # applied snapshot must be distinguishable from a degraded one, and the
        # markdown-only note is invisible to a programmatic caller.
        bundle['as_of'] = as_of_status
    if output_format == 'json':
        import json as _json
        body = _json.dumps(bundle, indent=2, sort_keys=True)
    else:
        body = render_context_bundle(bundle)
        if as_of_note:
            body = body + as_of_note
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
        tool='brief',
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
        'brief',
        body,
        total_hits,
        elapsed_ms,
        count_label=('context item', 'context items'),
        metrics=metrics,
        summary=summary,
    )
