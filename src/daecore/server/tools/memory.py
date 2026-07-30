"""Memory MCP tools: recall_memory, remember, brief.

Patchable parent-module helpers (_embed, _search_corpus, etc.) are resolved
through the module at call time so patch.object(server, ...) in tests works.
The @mcp.tool() decorator fires at import time using the `mcp` instance created
early in daecore.server.__init__ before this module is loaded.
"""
from __future__ import annotations

import logging
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)


def _memory_telemetry_row(
    item: dict,
    *,
    pipeline: str | None,
    score_kind: str | None,
    degradation_reason: str | None,
    shown: str,
    drop_reason: str | None = None,
) -> dict:
    """Content-free query-log row for a generated-memory disposition."""
    row = {
        'chunk_id': item.get('memory_id') or '',
        'memory_id': item.get('memory_id') or '',
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'section_path': item.get('tier'),
        'score': item.get('score'),
        'rank': item.get('rank') if shown == 'delivered' else None,
        'ranking_pipeline': item.get('ranking_pipeline') or pipeline,
        'score_kind': item.get('score_kind') or score_kind,
        'degradation_reason': degradation_reason,
        'pending_projection': item.get('pending_projection'),
        'shown': shown,
    }
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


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
    stored_record,
    *,
    workspace_label: str,
    agent_runtime: str | None,
    durable_outbox: bool,
) -> str:
    durability = (
        'canonical store + projection outbox committed (FULL)'
        if durable_outbox
        else 'canonical store committed (live projection queued in-process)'
    )
    lines = [
        f"Stored `{record_id}`",
        f"attention: {stored_record.attention.value} | facets: "
        f"{', '.join(stored_record.content_types) or 'observation'}",
        f'durability: {durability}',
        f"workspace: {workspace_label}",
        f"source: {agent_runtime or 'unknown'}",
    ]
    metadata = getattr(stored_record, 'metadata', None) or {}
    from daecore.memory.schema import has_complete_facet_stamp

    # A complete stamp is the normal case and needs no per-write commentary;
    # report only the state an operator can act on, and name the repair verb.
    if not has_complete_facet_stamp(
        stored_record.content_types,
        stored_record.facet_posteriors,
        stored_record.classifier_version,
        stored_record.tau_version,
    ):
        lines.append(
            'classification: unavailable; restamp pending '
            '(daecore memory reclassify)'
        )
    if metadata.get('scanner_flagged'):
        lines.append('scan: flagged for review')
    elif metadata.get('scanner_unavailable'):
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
    include_dormant: bool = False,
    include_superseded: bool = False,
    as_of: str | None = None,
    ctx: Context | None = None,
) -> str:
    """Hybrid search over generated adaptive memory (peer source to canonical recalls).

    **Intent it answers:** what has this Daecore installation remembered about <topic>?
    Returns recallable memory items with their origin and attention labels
    surfaced, so the calling agent can weigh them against corpus evidence.

    **Use when:** an agent wants memory-specific introspection ("what has been
    learned about X?", "is there an active note on Y?") without going through
    the unified composer. Canonical context is NOT layered in — call
    `brief(task)` instead for corpus + memory in one packet.

    **Attention filter:** by default `recall_memory` includes candidates
    so freshly-written memories (which land in `attention='candidate'` under the
    attention policy) can surface. Retrieval itself never establishes them;
    delivery credit remains disabled until its separate receipt policy ships.
    Candidate attention is a visible label, not a ranking coefficient.
    Pass `include_candidates=False` for an established-only result. Dormant
    memories remain excluded unless `include_dormant=True`; overload remains a
    durability signal and does not independently hide a candidate.

    **Workspace posture:** store-owned memory is installation-global. There is
    no per-call or configuration-level workspace membership selector, and
    workspace attribution is provenance rather than ranking evidence. Corpus
    workspace pins do not change memory candidates, scores, or order.

    The operation is read-only. Caching is bypassed because the canonical store
    can change independently of the corpus index.

    Args:
        query: a natural-language question. Same shape constraints as
            the facet recall tools; dense retrieval works best on
            question-passage shapes.
        max_results: cap on returned memories (default 20).
        include_superseded: opt-in heavy read. When True, a returned winner (a
            memory that corrected another) carries the retired original's content
            under `correction.original`, fetched by id from the store — the loser
            is reaped from the index, so it never surfaces as its own result.
            Default False; the cheap winner-side provenance (`correction`:
            corrected id + reason) is always present.
        include_dormant: opt in to dormant current records (default False).
        include_candidates: include candidate memories (default True). False
            hard-filters candidates from the final result, including historical
            substitutions.
        as_of: ISO-8601 timestamp for bi-temporal recall — return each memory
            at the version current at that time (supersession-aware). Omit for
            current state.
    """
    import daecore.server as _s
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

    store = _s._get_memory_store()
    # Hybrid memory recall: the searcher + query embedding route retrieval
    # through the shared index's written/imported rows; the lexical scorer
    # is the in-function fallback when the index has no memory rows.
    try:
        _searcher = _s._get_searcher()
    except Exception:  # noqa: BLE001 — no index is a valid state here
        _searcher = None
    _q_emb = None
    _embed_degraded = None
    if _searcher is not None:
        # In-body import for registration order (see the note in `brief`).
        # ModelStagingInProgress re-raises into the structured retryable
        # refusal; any other embedder fault degrades to the lexical lane —
        # the same two answers the recall_* tools give the same outage.
        from daecore.server.tools.recall import (
            _MEMORY_EMBEDDER_DEGRADATION,
            _embed_query_or_degrade,
        )
        _q_emb, _embed_degraded = _embed_query_or_degrade(query)
    memory_context = retrieve_memory_context(
        store, query, limit=max_results,
        include_candidates=include_candidates,
        include_dormant=include_dormant,
        include_superseded=include_superseded,
        searcher=_searcher, query_embedding=_q_emb,
    )
    items = memory_context.get('items', [])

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
            items,
            query,
            as_of_dt,
            store,
            limit=max_results,
            include_candidates=include_candidates,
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
    # Memory rows carry id, final rank (post-rank-preservation order),
    # pipeline, score kind, degradation reason, and shown state — plus one
    # computed-only row per lifecycle-dropped candidate — so a log read can
    # reconstruct why a memory did or did not surface without re-running
    # retrieval.
    _pipeline = memory_context.get('ranking_pipeline')
    _degradation = memory_context.get('degradation_reason')
    if _embed_degraded is not None and _degradation == 'searcher_unavailable':
        # The searcher is LIVE; the embedder is what failed. The context
        # helper cannot tell 'no searcher' from 'no query vector' and falls
        # back to its initializer label — which sends an operator off to
        # rebuild a healthy index while the sibling tools name the embedder
        # for the identical outage. Relabel with the reason this call
        # actually observed.
        _degradation = _MEMORY_EMBEDDER_DEGRADATION
        memory_context['degradation_reason'] = _degradation
    _score_kind = memory_context.get('score_kind')
    log_results = [
        _memory_telemetry_row(
            item,
            pipeline=_pipeline,
            score_kind=_score_kind,
            degradation_reason=_degradation,
            shown='delivered',
        )
        for item in items
    ]
    log_results.extend(
        _memory_telemetry_row(
            drop,
            pipeline=_pipeline,
            score_kind=_score_kind,
            degradation_reason=_degradation,
            shown='computed_only',
            drop_reason=str(drop.get('drop_reason') or 'not_delivered'),
        )
        for drop in memory_context.get('dropped') or []
        if isinstance(drop, dict)
    )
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
        channel_status={
            'corpus': {
                'attempted': False,
                'delivered_rows': 0,
                'computed_only_rows': 0,
                'degraded': False,
            },
            'memory': {
                'attempted': True,
                'delivered_rows': len(items),
                'computed_only_rows': sum(
                    row.get('shown') == 'computed_only'
                    for row in log_results
                ),
                'degraded': bool(memory_context.get('degraded')),
                **(
                    {'degradation_reason': str(_degradation)}
                    if _degradation
                    else {}
                ),
            },
        },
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

    **Trust model:** writes from this tool land in `attention='candidate'` under
    the tiered-trust policy. Promotion to `state='active'`
    (visible to default `recall_memory` filters) happens automatically
    when the same record surfaces under at least 2 distinct queries —
    relevance is earned, not asserted. Producer attribution is
    server-stamped from the MCP `client_info.name` handshake; agents
    cannot fake or omit it.

    **Workspace attribution:** the server stamps the record's origin
    workspace (`workspace_id`) from the request's working directory,
    resolved against the workspace registry. A cwd outside every registered
    workspace stores the memory unattributed — visibly, never under an
    invented identity. Attribution is provenance plus a soft ranking prior;
    it never hides the memory from other workspaces.

    **System-driven fields:** `facet_confidence` and `tags` are not agent-settable —
    facet confidence derives from the classifier's primary-facet posterior, and tags carry
    system provenance (coactivation, import). State the insight; the routing,
    durability, and facet confidence follow from the classification.

    Args:
        content: the memory body — coherent free-form prose. State the
            insight directly; one distinct insight per call.

    Returns: the new (or dedup-reinforced) memory record's id and a
    compact lifecycle summary.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStoreWriteError
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.engine import RememberWriteResult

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

    scanner_flagged = False
    scanner_unavailable = False

    # Fail-open w.r.t. blocking WRITES; two provenance markers let
    # the scanner surface results without preventing the write:
    #   _daecore_scanner_flagged = True     -- scanner matched a pattern
    #   _daecore_scanner_unavailable = True -- scanner absent; admitted UNSCANNED
    try:
        from daecore.security.scanner import scan_content as _scan_content
        _scan_result = _scan_content(content)
        if _scan_result.flagged:
            scanner_flagged = True
    except ImportError:
        scanner_unavailable = True
    except Exception:  # noqa: BLE001 — unexpected scan failure; flag and continue
        scanner_flagged = True

    store = _s._get_memory_store()
    remember_kwargs = {
        'attention': 'candidate',
        'workspace_id': resolved_workspace_id,
        'producer_kind': 'agent_write',
        'producer_id': agent_runtime,
        'scanner_flagged': scanner_flagged,
        'scanner_unavailable': scanner_unavailable,
    }
    prepared = prepare_memory_action(
        MemoryActionIntent.REMEMBER,
        store=store,
        content=content,
        remember_kwargs=remember_kwargs,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    assert prepared.content is not None

    try:
        outcome = store.remember(
            prepared.content,
            _return_result=True,
            **prepared.remember_kwargs(),
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
        stored = outcome.record
        _s._notify_projection_drainer()
    except (MemoryStoreWriteError, OSError) as e:
        return f"ERROR: memory write was not persisted: {e}"
    except (TypeError, ValueError) as e:
        return f"ERROR: {e}"

    body = _format_remember_success_body(
        stored.id,
        stored,
        workspace_label=_workspace_attribution_label(resolved_workspace_id),
        agent_runtime=agent_runtime,
        durable_outbox=True,
    )
    body += f'\ndisposition: {outcome.disposition.value}'
    if outcome.degradation_codes:
        body += f"\ndegraded: {', '.join(outcome.degradation_codes)}"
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
    include_dormant: bool = False,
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
        include_dormant: opt in to dormant current memories (default False).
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
    from daecore.memory import MemoryStoreWriteError
    from daecore.observability import query_log
    from daecore.retrieval.context_composer import (
        compose_context_bundle,
        render_context_bundle,
        retrieve_memory_context,
    )

    # Imported in-body: this module is loaded BEFORE `recall` so the tool
    # registration order stays as `tools/__init__` declares it.
    from daecore.server.tools.recall import (
        _CORPUS_EMBEDDER_DEGRADATION,
        _DENSE_POOL_TRUNCATED,
        _MEMORY_EMBEDDER_DEGRADATION,
        _dense_pool_degradation,
        _dense_pool_note,
        _dense_pool_status,
        _embed_query_or_degrade,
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

    # ModelStagingInProgress re-raises into the structured retryable refusal
    # (the tool runtime maps it); any other embedder fault degrades BOTH
    # channels to their lexical lanes instead of failing the one cross-source
    # call — recall_* and brief must answer the same outage the same way.
    q, embedder_degradation = _embed_query_or_degrade(query)
    _request_cwd = _s._extract_request_cwd(ctx)
    corpus_selection, _local_ws, _foreign_floor = _s._resolve_scoping(
        config, None, cwd=_request_cwd,
    )
    # Corpus and store memory are ranked together in ONE cross-encoder pass, so
    # both channels land on one comparable relevance scale. The budgets stay
    # separate because they render as two sections, and each channel resolves
    # its own scoring window so neither can starve the other out of being
    # scored.
    corpus_results, memory_hits = _s._search_brief_channels(
        query,
        q,
        source_profile=source_profile,
        max_corpus=max_corpus,
        max_memory=max_memory,
        dense_threshold=0.20,
        include_dormant=include_dormant,
        cwd=_request_cwd,
    )
    # Read after retrieval: the record describes the pool THIS query ran over.
    dense_truncation = _dense_pool_degradation()
    from daecore.server.search import MEMORY_STORE_UNAVAILABLE
    if memory_hits is MEMORY_STORE_UNAVAILABLE:
        # The fused pass ranked memory rows but hydration could not open the
        # store — a store fault, not an empty projection. Re-trying the open
        # below could succeed and relabel the outage 'no_memory_index_rows'
        # (an actionable-looking "run refresh" claim that is false), so the
        # channel is reported unavailable for THIS call instead.
        memory_context = {
            'items': [],
            'ranking_pipeline': None,
            'score_kind': None,
            'degraded': True,
            'degradation_reason': 'memory_store_unavailable',
            'dropped': [],
            'filtered_total': 1,
            'filtered_reasons': {
                'memory_store_unavailable': (
                    'the store could not be opened to hydrate ranked memory rows'
                ),
            },
        }
    else:
        try:
            # Retrieval is already done; this applies the store-side stages
            # only — lifecycle gating against the live record,
            # pending-projection union, drop accounting — plus the labeled
            # lexical fallback when the index carries no memory projection at
            # all.
            memory_context = retrieve_memory_context(
                _s._get_memory_store(),
                query,
                limit=max_memory,
                include_dormant=include_dormant,
                prefetched_hits=memory_hits,
                prefetched=True,
            )
        except (OSError, MemoryStoreWriteError) as exc:
            memory_context = {
                'items': [],
                'ranking_pipeline': None,
                'score_kind': None,
                'degraded': True,
                'degradation_reason': 'memory_store_unavailable',
                'dropped': [],
                'filtered_total': 1,
                'filtered_reasons': {
                    'memory_store_unavailable': f'{exc.__class__.__name__}: {exc}',
                },
            }
    if q is None and not memory_context.get('degraded'):
        # The embedder outage hit BOTH channels: the prefetched memory hits
        # were ranked by BM25 alone, and retrieve_memory_context (prefetched)
        # cannot see that the dense lane was absent. Mirrors the recall_*
        # stamping — a bundle claiming healthy hybrid memory recall would
        # stop the caller from retrying once the embedder recovers.
        memory_context['degraded'] = True
        memory_context['degradation_reason'] = _MEMORY_EMBEDDER_DEGRADATION
    as_of_note = ''
    as_of_status = None
    if as_of_dt is not None:
        try:
            from daecore.memory.as_of import apply_as_of, resolve_history
            _as_of_store = _s._get_memory_store()
            corpus_results, _sub_c, _drop_c, _exp_c = apply_as_of(
                corpus_results, as_of_dt, _as_of_store
            )
            _hist_items, _sub_m, _drop_m, _exp_m = resolve_history(
                memory_context.get('items', []), query, as_of_dt, _as_of_store,
                limit=max_memory,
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
    if corpus_selection.state == 'unresolved':
        # json honesty, mirroring the as_of bundle-key note below.
        bundle['corpus_workspace_unresolved'] = True
    if dense_truncation is not None:
        # Same json honesty: a completeness ceiling the markdown note names
        # must not be invisible to a programmatic caller.
        bundle[_DENSE_POOL_TRUNCATED] = _dense_pool_status(dense_truncation)
    if embedder_degradation is not None:
        # Same json honesty for the embedder outage: both channels were
        # ranked lexically and a programmatic caller must see why.
        bundle[_CORPUS_EMBEDDER_DEGRADATION] = True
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
        if corpus_selection.state == 'unresolved':
            body += (
                "\n\ncorpus_workspace_unresolved: no request workspace or "
                "active workspace could be resolved; the corpus channel "
                "was empty and the global memory channel remained enabled."
            )
        if dense_truncation is not None:
            body += _dense_pool_note(dense_truncation)
        if embedder_degradation is not None:
            body += (
                '\n\ncorpus_embedder_unavailable: the query embedder could '
                'not run, so both channels were ranked lexically (BM25). '
                'The results shown are valid but semantic matches may be '
                'missing; retry after the embedder recovers.'
            )
        if as_of_note:
            body = body + as_of_note
    total_hits = len(bundle['items'])
    delivered_corpus = list(bundle['sections'][0]['items'])
    delivered_memory = list(bundle['sections'][1]['items'])
    corpus_count = len(delivered_corpus)
    memory_count = len(delivered_memory)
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
    delivered_corpus_ids = {
        str(item.get('chunk_id') or '')
        for item in delivered_corpus
        if item.get('chunk_id')
    }
    delivered_memory_ids = {
        str(item.get('memory_id') or '')
        for item in delivered_memory
        if item.get('memory_id')
    }
    log_results = [
        {**item, 'shown': 'delivered'}
        for item in delivered_corpus
    ]
    corpus_dropped = [
        {**item, 'shown': 'computed_only', 'drop_reason': 'context_budget'}
        for item in corpus_results
        if (
            item.get('chunk_id')
            and str(item.get('chunk_id')) not in delivered_corpus_ids
        )
    ]
    log_results.extend(corpus_dropped)
    memory_pipeline = memory_context.get('ranking_pipeline')
    memory_score_kind = memory_context.get('score_kind')
    memory_degradation = memory_context.get('degradation_reason')
    log_results.extend(
        _memory_telemetry_row(
            item,
            pipeline=memory_pipeline,
            score_kind=memory_score_kind,
            degradation_reason=memory_degradation,
            shown='delivered',
        )
        for item in delivered_memory
    )
    seen_memory_drops: set[str] = set()
    for item in memory_context.get('items') or []:
        memory_id = str(item.get('memory_id') or '')
        if (
            not memory_id
            or memory_id in delivered_memory_ids
            or memory_id in seen_memory_drops
        ):
            continue
        seen_memory_drops.add(memory_id)
        log_results.append(_memory_telemetry_row(
            item,
            pipeline=memory_pipeline,
            score_kind=memory_score_kind,
            degradation_reason=memory_degradation,
            shown='computed_only',
            drop_reason='context_budget',
        ))
    for drop in memory_context.get('dropped') or []:
        if not isinstance(drop, dict):
            continue
        memory_id = str(drop.get('memory_id') or '')
        if (
            not memory_id
            or memory_id in delivered_memory_ids
            or memory_id in seen_memory_drops
        ):
            continue
        seen_memory_drops.add(memory_id)
        log_results.append(_memory_telemetry_row(
            drop,
            pipeline=memory_pipeline,
            score_kind=memory_score_kind,
            degradation_reason=memory_degradation,
            shown='computed_only',
            drop_reason=str(drop.get('drop_reason') or 'not_delivered'),
        ))
    # Mirrors the recall_* derivation: workspace-resolution failure outranks
    # the embedder outage as the REASON (it emptied the channel outright),
    # but either one degrades the channel. The durable query log must not
    # claim a healthy hybrid corpus channel through an outage the response
    # body itself discloses — the log is what degradation-rate metrics and
    # `daecore report observability` read.
    corpus_status_reason = (
        'corpus_workspace_unresolved'
        if corpus_selection.state == 'unresolved'
        else embedder_degradation
    )
    query_log.append_recall(
        tool='brief',
        query=query,
        results=log_results,
        duration_ms=elapsed_ms,
        cache_hit=cache_hit,
        max_results=max_corpus + max_memory,
        agent_runtime=agent_runtime,
        agent_session=agent_session,
        channel_status={
            'corpus': {
                'attempted': True,
                'delivered_rows': corpus_count,
                'computed_only_rows': len(corpus_dropped),
                'degraded': bool(corpus_status_reason),
                **(
                    {'degradation_reason': str(corpus_status_reason)}
                    if corpus_status_reason
                    else {}
                ),
                **(
                    {_DENSE_POOL_TRUNCATED: _dense_pool_status(dense_truncation)}
                    if dense_truncation is not None
                    else {}
                ),
            },
            'memory': {
                'attempted': True,
                'delivered_rows': memory_count,
                'computed_only_rows': len(seen_memory_drops),
                'degraded': bool(memory_context.get('degraded')),
                **(
                    {'degradation_reason': str(memory_degradation)}
                    if memory_degradation
                    else {}
                ),
            },
        },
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
