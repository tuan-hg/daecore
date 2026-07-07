"""Search helpers and MCP input validators for the Daecore server.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and
`_detect_scope` via a lazy `daecore.server` import so that test-side
assignments like `server._get_config = lambda: ...` patch the live binding
visible to these helpers at call time.

Constant sentinels (_MCP_MAX_RESULTS, _MCP_MAX_QUERY_CHARS,
_MCP_DEFAULT_THRESHOLD, _PREPARE_AGENT_SOURCE_PROFILES) are defined here
and re-exported from daecore.server.__init__ for test access.
"""
from __future__ import annotations

import uuid as _uuid_mod
from datetime import UTC

from daecore import envconf
from daecore.agentic import attach_evidence
from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)

# ---------------------------------------------------------------------------
# MCP input clamps
# ---------------------------------------------------------------------------

_MCP_MAX_RESULTS = 100
_MCP_MAX_QUERY_CHARS = 4000
_MCP_DEFAULT_THRESHOLD = 0.20
_UNKNOWN_RUNTIME = 'unknown'

# Process-lifetime session id used when a tool is invoked without an MCP
# Context (CLI invocation, eager warmup probe, tests). Generated once at
# import; repeated ctx-less calls within one process share it. Distinct
# CLI processes still get distinct ids.
_PROCESS_SESSION_ID = str(_uuid_mod.uuid4())


def _clamp_query(query) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if not query.strip():
        raise ValueError("query must be non-empty")
    return query[:_MCP_MAX_QUERY_CHARS]


def _clamp_threshold(threshold, default: float = _MCP_DEFAULT_THRESHOLD) -> float:
    try:
        t = float(threshold)
    except (TypeError, ValueError):
        return default
    # Reject NaN / Inf (truthy comparisons let them through silently).
    if t != t or t == float('inf') or t == float('-inf'):
        return default
    return max(0.0, min(1.0, t))


def _clamp_max_results(max_results, default: int = 20) -> int:
    try:
        n = int(max_results)
    except (TypeError, ValueError):
        return default
    return max(1, min(_MCP_MAX_RESULTS, n))


# ---------------------------------------------------------------------------
# Agent attribution
# ---------------------------------------------------------------------------

def _extract_agent_attribution(ctx) -> tuple[str, str]:
    """Return (agent_runtime, agent_session) from an MCP Context.

    Reads `clientInfo.name` from the MCP `initialize` handshake. The runtime
    name is normalised (`name.lower().strip()`, whitespace -> `-`) so
    `Claude Code`, `claude-code`, and `Claude  Code` collapse to
    `claude-code`.

    `agent_session` is the per-connection session id, stamped once on the
    MCP `ServerSession` instance via `_daecore_session_id` so subsequent
    calls within the same connection return the same id.

    Returns (`'unknown'`, _PROCESS_SESSION_ID) when ctx is None / session
    is None / clientInfo is absent. The process-lifetime id keeps repeated
    ctx-less calls in one process attributable to one session.
    """
    runtime = _UNKNOWN_RUNTIME
    if ctx is not None:
        sess = getattr(ctx, 'session', None)
        if sess is not None:
            try:
                params = sess.client_params
            except AttributeError:
                params = None
            if params is not None:
                info = getattr(params, 'clientInfo', None)
                name = getattr(info, 'name', None) if info is not None else None
                if name:
                    runtime = '-'.join(str(name).lower().split()) or _UNKNOWN_RUNTIME
            session_id = getattr(sess, '_daecore_session_id', None)
            if session_id is None:
                session_id = str(_uuid_mod.uuid4())
                try:
                    sess._daecore_session_id = session_id
                except Exception:
                    # Some session objects forbid attribute setting; fall
                    # back to the process-lifetime id so the field stays
                    # stable across calls within one process.
                    session_id = _PROCESS_SESSION_ID
            return runtime, session_id
    # ctx unavailable (CLI invocation, eager warmup probe, tests). Use the
    # process-lifetime id so multiple ctx-less calls share one session.
    return runtime, _PROCESS_SESSION_ID


def _extract_request_cwd(ctx) -> str | None:
    """Return the per-request launch cwd the relay stamped, or None.

    The native-free relay (``scripts/mcp_relay``) stamps its launch directory —
    the workspace the MCP host spawned it in — onto every forwarded request as
    ``params._meta.cwd`` (a transport-only, model-invisible field). The MCP
    lowlevel server surfaces ``params._meta`` as ``ctx.request_context.meta``
    (``RequestParams.Meta`` allows extra keys), readable here from the tool
    worker thread because FastMCP's ``request_context`` is a plain instance
    attribute, not a contextvar.

    Returns None on every absent/degraded path so the resolver falls back to the
    persisted active-workspace pointer (cold CLI, an old relay that does not
    stamp, a direct call, or a test ctx with ``request_context=None``).
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
    except (AttributeError, ValueError):
        # FastMCP raises ValueError("Context is not available outside of a
        # request"); a stub ctx may expose request_context=None.
        return None
    meta = getattr(request_context, 'meta', None) if request_context is not None else None
    if meta is None:
        return None
    # `meta` is a RequestParams.Meta (extra='allow') for a real request; the
    # stamped cwd lands in model_extra. Tolerate a plain dict / object too.
    cwd = None
    extra = getattr(meta, 'model_extra', None)
    if isinstance(extra, dict):
        cwd = extra.get('cwd')
    if cwd is None:
        cwd = getattr(meta, 'cwd', None)
    if cwd is None and isinstance(meta, dict):
        cwd = meta.get('cwd')
    return cwd if isinstance(cwd, str) and cwd.strip() else None


# ---------------------------------------------------------------------------
# Per-source retrieval profile caps (used by brief)
# ---------------------------------------------------------------------------

_PREPARE_AGENT_SOURCE_PROFILES: dict[str, dict[str, int]] = {
    # Reflex prompts fire automatically, so prefer durable traps / resolved
    # failures and generated memory. Handoffs are intentionally absent: they
    # are useful for resume intent, but noisy for tool-result boundaries.
    'reflex_actionable': {
        'lessons': 4,
        'errors': 3,
        'lessons_archive': 1,
        'errors_archive': 1,
    },
    # Planning prompts need rationale and active invariants first, with only a
    # small trap budget so an old operational handoff cannot dominate.
    'reflex_planning': {
        'decisions': 3,
        'rules': 2,
        'docs_general': 2,
        'implementations': 1,
        'research': 1,
        'lessons': 1,
        'errors': 1,
    },
}


# ---------------------------------------------------------------------------
# Core search helpers
# ---------------------------------------------------------------------------

def _query_variant_pairs(query_text: str, query_embedding) -> list[tuple[str, object]]:
    """Delegate to query_variant_pairs via the parent module at call time."""
    import daecore.server as _s
    from daecore.retrieval import query_variant_pairs
    return query_variant_pairs(_s._get_model(), query_text, query_embedding)


def _scope_filter_memtable_entries(
    entries: list[dict],
    scope_mode: str,
    current_scope: str,
) -> list[dict]:
    """Filter MemTable scan results by scope mode (Delta 2 — Item 9 integration).

    Modes:
      ``strict``   only entries whose scope matches current_scope
      ``relaxed``  entries matching current_scope OR with no scope set
      ``all``      no filtering

    Unknown modes fall back to ``relaxed``.
    """
    if scope_mode == "all":
        return entries
    result: list[dict] = []
    for entry in entries:
        entry_scope = entry.get("scope") or ""
        if scope_mode == "strict":
            if entry_scope == current_scope:
                result.append(entry)
        else:  # relaxed (default)
            if not entry_scope or entry_scope == current_scope:
                result.append(entry)
    return result


def _union_memtable(
    results: list[dict],
    query_text: str,
    top_k: int,
) -> list[dict]:
    """Union *results* with MemTable entries from the WriteQueue.

    Fresh writes that have not yet been flushed to SQLite are surfaced
    via ``WriteQueue.scan()`` (lexical token-overlap). Scope filter is
    applied using the current config's scope mode. Results are
    deduplicated by ``chunk_id`` (index results) or ``id`` (MemTable).
    MemTable entries are appended after index results and the combined
    list is capped at ``top_k``.
    """
    from pathlib import Path

    import daecore.server as _s

    try:
        wq = _s._get_write_queue()
    except Exception:
        return results

    config = _s._get_config()
    scope_mode = config.scope.mode
    current_scope = _s._detect_scope(Path(config.repo_root))

    raw_memtable = wq.scan(query_text, limit=top_k)
    filtered = _scope_filter_memtable_entries(raw_memtable, scope_mode, current_scope)

    seen_ids: set = {r.get("chunk_id") or r.get("id") for r in results}
    extra: list[dict] = []
    for entry in filtered:
        eid = entry.get("chunk_id") or entry.get("id")
        if eid and eid not in seen_ids:
            seen_ids.add(eid)
            extra.append(entry)

    combined = results + extra
    return combined[:top_k]


def _workspace_rowids_for(workspace_ids, config):
    """Corpus-channel workspace filter: translate a workspace-id selection into a
    rowid allow-set, or None for no narrowing.

    Confined to the corpus channel — NEVER applied to the memory/timeline
    channel, whose rows carry NULL workspace_id and are governed by their own
    scope axis. Returns None when no workspace selection is given (no
    narrowing; all workspaces are searched).
    """
    if not workspace_ids:
        return None
    import daecore.server as _s
    return _s._get_searcher()._rowids_for_workspace(tuple(workspace_ids))


def _resolve_workspace_ids(config, workspaces, *, cwd=None):
    """Map a recall ``workspaces=`` selection to a tuple of workspace_ids for the
    corpus filter, or None for "all workspaces merged" (no narrowing).

    ``cwd`` (the per-request launch directory stamped by the native-free relay)
    is threaded into the active-workspace resolution so ``scope=active`` and the
    omitted-``active``-posture path resolve the active workspace REQUEST-SCOPED
    from the cwd rather than the shared global pointer. When
    cwd is None (cold CLI / old relay / direct call) the pointer is used,
    exactly today's behavior. ``scope=active`` stays FAIL-CLOSED: it still
    raises when neither cwd nor pointer resolves to a registered workspace.

    OMITTED (``workspaces`` None/empty) -> the configured posture
    (``[recall.cross_workspace].default``): "all" -> None (merged); "active" ->
    the active workspace, or None (merged) when none is set. A BARE recall never
    errors — it falls back to the merged default.

    EXPLICIT selectors FAIL LOUD (raise ValueError) when they cannot resolve to a
    real workspace, rather than silently WIDENING to the merged corpus (a
    least-surprise + cross-workspace-disclosure trap: a typo / case mismatch /
    stale active pointer would otherwise turn a scoped recall into an all-
    workspace one) or silently returning nothing:
      * "all" / "*" -> None (merged, explicit).
      * "active" / "current" -> the active workspace; RAISES if none is set.
      * comma-separated ids / display-names -> those ids; RAISES if ANY token is
        unknown, so the bad token surfaces instead of degrading the scope.
    """
    import daecore.server as _s
    from daecore.workspace.registry import load_registry

    # Omitted -> posture default. The default path merge-falls-back so a bare
    # recall never errors; only EXPLICIT narrowing fails loud.
    if not workspaces:
        # Fallback mirrors the shipped CrossWorkspaceConfig.default ('active');
        # unreachable for a schema-built Config (cross_workspace is never None),
        # but a hand-built mock must not silently restore the pre-flip 'all'.
        posture = getattr(getattr(config, 'cross_workspace', None), 'default', 'active')
        if posture == 'active':
            active = _s._resolve_active_workspace(cwd)
            return (active,) if active else None
        return None

    token = str(workspaces).strip().lower()
    if token in ('all', '*'):
        return None
    if token in ('active', 'current'):
        active = _s._resolve_active_workspace(cwd)
        if not active:
            raise ValueError(
                "workspaces='active' but no active workspace is set — run "
                "`daecore use <id>`, name explicit workspaces, or omit "
                "workspaces= to span all workspaces."
            )
        return (active,)

    try:
        registry = load_registry()
    except ValueError:
        registry = None
    if registry is None or not registry.workspaces:
        raise ValueError(
            f"workspaces={workspaces!r} requested but no workspaces are "
            "registered. Run `daecore absorb <path>`, or omit workspaces=."
        )
    ids: list[str] = []
    unknown: list[str] = []
    for tok in str(workspaces).split(','):
        tok = tok.strip()
        if not tok:
            continue
        entry = registry.get(tok)
        if entry is None:
            matches = [w for w in registry.workspaces if w.display_name == tok]
            entry = matches[0] if len(matches) == 1 else None
        if entry is not None:
            ids.append(entry.workspace_id)
        else:
            unknown.append(tok)
    if unknown:
        available = ", ".join(
            f"{w.workspace_id} ({w.display_name})" for w in registry.workspaces
        )
        raise ValueError(
            f"unknown workspace(s) {unknown}: not in the registry. "
            f"Registered: {available}. Omit workspaces= to span all."
        )
    # Degenerate input (e.g. only commas) -> treat as omitted/merged.
    return tuple(ids) if ids else None


def _resolve_scoping(config, workspaces, *, cwd=None):
    """Resolve a recall selection into ``(hard_ws, local_ws, foreign_floor)``.

    ``cwd`` is the per-request launch directory the native-free relay stamps
    onto the request (``params._meta.cwd``). It is threaded into the active-
    workspace resolution so BOTH the hard ``scope=active`` channel and the soft
    ``global``-posture local boost track the request's actual workspace rather
    than the shared global pointer (this eliminates the concurrent
    two-repo clobber). cwd=None preserves today's pointer behavior.

    Exactly ONE of the workspace channels is ever populated — the two mechanisms
    are mutually exclusive (asserted below):

      * ``hard_ws``  — HARD isolation rowid selection (``scope=active`` /
        ``scope=<ws>``, or the ``active`` posture). Fail-closed: raises on an
        explicit-but-unresolvable selector (via `_resolve_workspace_ids`).
        Threaded as the searcher's ``workspace_rowids`` membership filter.
      * ``local_ws`` — SOFT ranking prior (the ``global`` default posture, bare
        recall only): the active workspace as a boost hint, NOT a filter.
        Threaded as ``local_workspace_ids``. ``foreign_floor`` is the dense floor
        a foreign row must clear; ``None`` means "pure relevance, floor OFF".

    The ``global`` posture is three-way:
      * active workspace set  -> ``(None, (active,), <env floor>)`` — boost + floor
      * no active workspace   -> ``(None, None, None)`` — pure relevance, floor OFF
      * any explicit selector / ``all`` -> handled by `_resolve_workspace_ids`
        (hard or None); the soft channel stays off.
    """
    hard_ws = _resolve_workspace_ids(config, workspaces, cwd=cwd)

    local_ws = None
    foreign_floor = None
    posture = getattr(
        getattr(config, 'cross_workspace', None), 'default', 'global'
    )
    # Soft boost is ONLY the bare-recall `global` posture. An explicit
    # `workspaces=` selector is always hard isolation or pure-`all` — never
    # boosted (the caller asked for a specific scope, honor it literally).
    if not workspaces and posture == 'global' and hard_ws is None:
        import daecore.server as _s
        active = _s._resolve_active_workspace(cwd)
        if active:
            local_ws = (active,)
            foreign_floor = envconf.get('DAECORE_RECALL_FOREIGN_FLOOR')

    # Mutual exclusivity is a fail-closed guard: a populated hard selection must
    # never coexist with a soft boost, or a row that should be hard-isolated could
    # be admitted via the soft path. A hard `raise` (not `assert`, which `-O`
    # strips) keeps the guard live in optimized runtimes.
    if hard_ws and local_ws:
        raise RuntimeError(
            "scoping resolved BOTH a hard isolation set and a soft boost set — "
            "refusing to recall (would risk a cross-workspace leak)"
        )
    return hard_ws, local_ws, foreign_floor


def _search_source(
    query_text: str,
    query_embedding,
    *,
    source_filter: str,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    reconstitute: bool,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
):
    import daecore.server as _s
    from daecore.retrieval.oci_ranker import QueryContext

    config = _s._get_config()
    inner_top_k = max(top_k * 3, top_k + 10) if reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        source_filter=source_filter,
        top_k=inner_top_k,
        top_n=top_n,
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_query_variant_pairs(query_text, query_embedding),
        workspace_rowids=_workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
        oci_context=QueryContext(tool=f'recall_{source_filter}'),
    )
    if reconstitute:
        raw = _reconstitute_errors_entries(raw)
    # Per-source recalls query specific corpora; MemTable entries are
    # memory-source records and must not appear under another source's
    # authority. Pending memory writes surface via `recall_memory` only.
    return attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')


def _search_corpus_by_facets(
    query_text: str,
    query_embedding,
    *,
    content_types=None,
    profile_facet=None,
    tool_name=None,
    lifecycle=None,
    authority=None,
    memory_classes=None,
    include_derived=False,
    reconstitute=False,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    workspace_ids=None,
    local_workspace_ids=None,
    foreign_floor=None,
) -> list[dict]:
    """Rank a candidate pool with a content-type facet as a SOFT weight.

    Two modes (membership-monotone, and
    posterior-not-stamp):

    - **Operation default** (`content_types` is None): rank the FULL corpus
      pool — the same corpus-class membership `_search_corpus` (brief) uses —
      with `profile_facet` applied only as a soft OCI re-rank weight. No
      content_types membership gate, so a relevant chunk that is not stamped
      with the facet still surfaces.
    - **Explicit filter** (`content_types` given): the agent-sanctioned hard
      content_type filter narrows membership via set-membership over the
      stored multi-label column; returns [] when that set is empty.

    `profile_facet` is the operation's own facet — the soft OCI weight — and
    falls back to a single requested `content_types` so direct callers keep the
    legacy facet coordinate. `lifecycle`/`authority`/`memory_classes`/
    `include_derived` narrow within the pool in either mode.

    reconstitute (resolved-error entries): merge a multi-chunk error entry
    back into ONE result — an entry split across chunks otherwise returns as
    competing fragments that eat top_k slots and starve other entries.
    Over-fetch first (merging shrinks the count), then trim.
    """
    import daecore.server as _s

    config = _s._get_config()
    if content_types:
        # Explicit, agent-sanctioned hard filter: membership narrows to the
        # requested content_type(s).
        facet_rowids = _s._get_searcher()._rowids_for_facets(
            content_types, lifecycle=lifecycle, authority=authority,
            memory_classes=memory_classes, include_derived=include_derived,
        )
    else:
        # Operation default: the full corpus-class pool (identical to brief's
        # corpus channel); the facet only re-orders, never gates membership.
        facet_rowids = _s._get_searcher()._rowids_for_facets(
            None, lifecycle=lifecycle, authority=authority,
            memory_classes=memory_classes or ['corpus'],
            include_derived=include_derived,
        )
    if not facet_rowids:
        return []
    from daecore.retrieval.oci_ranker import OPERATION_COEFFICIENTS, QueryContext

    # The operation's facet is a soft coordinate (the OCI re-rank weight), not a
    # membership gate; a single explicit content_type is the legacy fallback.
    facet = profile_facet or (
        content_types[0]
        if content_types and len(content_types) == 1
        else None
    )
    inner_top_k = max(top_k * 3, top_k + 10) if reconstitute else top_k
    searcher = _s._get_searcher()
    raw = searcher.hybrid_search(
        query_text,
        query_embedding,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_query_variant_pairs(query_text, query_embedding),
        facet_rowids=facet_rowids,
        workspace_rowids=_workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
        oci_context=QueryContext(facet=facet, tool=tool_name),
        # Per-op facet weight (lambda) scoped to THIS full-pool operation path
        # only. The reflex source-profile path keeps the global default, so the
        # shared `recall_decisions` name cannot cross-contaminate; a null or
        # non-operation tool_name degrades to the default weight.
        oci_config=searcher._oci_rank_config(per_tool=OPERATION_COEFFICIENTS),
    )
    if reconstitute:
        from daecore.retrieval.reconstitution import reconstitute_errors_entries
        raw = reconstitute_errors_entries(raw)
    return attach_evidence(list(raw[:top_k]), config, pipeline='facet_rerank')


def _order_timeline_hits(
    results: list[dict],
    *,
    since: str | None,
    until: str | None,
    order: str,
    max_results: int,
) -> list[dict]:
    """Keep dated hits, window by [since, until] inclusive, sort, cap.

    Pure post-processing over corpus results: a hit with no resolved
    `corpus_date` cannot be placed on a timeline and is dropped (until the
    v10 refresh stamps dates, this legitimately empties against a live index).
    `since`/`until` are ISO date strings compared lexically — valid because
    YYYY-MM-DD sorts chronologically. `order='asc'` is oldest-first; anything
    else (default `'desc'`) is newest-first.
    """
    dated = [r for r in results if r.get('corpus_date')]
    if since is not None:
        dated = [r for r in dated if r['corpus_date'] >= since]
    if until is not None:
        dated = [r for r in dated if r['corpus_date'] <= until]
    dated.sort(key=lambda r: r['corpus_date'], reverse=(order != 'asc'))
    return dated[:max_results]


def _search_corpus_timeline(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
) -> list[dict]:
    """Corpus hits for `query_text`, ordered by per-document `corpus_date`.

    Runs the standard corpus search, then keeps only date-bearing hits,
    windows by `since`/`until` (inclusive ISO dates), and sorts by
    `corpus_date` (`order`). Over-fetches the inner search (date filtering
    discards hits, so a tight top_k would starve the window) then caps to
    `max_results`. Corpus-side only: memory records' bi-temporal chain is a
    separate follow-up and is not merged here.
    """
    # Over-fetch so post-filtering by date still has enough candidates to fill
    # max_results; the inner cap is bounded by the MCP max-results clamp.
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    results = _search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
    )
    return _order_timeline_hits(
        results,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )


def _memory_timeline_date(record) -> str | None:
    """Resolve a record's timeline date as a `YYYY-MM-DD` string, or None.

    The bi-temporal axis is `valid_at` (when the fact became true), falling
    back to `observed_at` then `created_at`. Returned as a date string — not a
    datetime — because `_order_timeline_hits` compares it lexically against the
    corpus `corpus_date` strings, and a datetime there would raise on compare.
    `created_at` is always set, so a well-formed record is essentially always
    dated.
    """
    dt = record.valid_at or record.observed_at or record.created_at
    if dt is None:
        return None
    return dt.date().isoformat()


def _memory_timeline_items(
    query_text: str,
    *,
    since: str | None,
    until: str | None,
    max_results: int,
    scope: str | None = None,
) -> list[dict]:
    """Memory records matching `query_text`, shaped as timeline hits.

    Reads the store directly via `list_records(include_inactive=True)` — NOT
    `search_memory`/`retrieve_memory_context`, for two reasons that both matter
    on a timeline: those paths drop `SUPERSEDED` (a terminal state) and so would
    hide the historical records a timeline must show, and `retrieve_memory_context`
    activates every hit (recall_count++), which a non-mutating historical browse
    must not do. A light token-overlap filter (the same `_tokens` recall_memory
    scores on) keeps "matches topic" consistent across the two tools without
    re-running lifecycle scoring.

    Scope is applied BEFORE token matching, with the same policy as
    generated-memory recall so a strict-scope workspace never leaks another
    project's records onto its timeline. `scope=None` follows `config.scope.mode`:
    strict restricts to the detected current scope; relaxed admits the current
    scope OR records with no scope set (NOT every scope); `mode='all'` spans every
    scope. An explicit `scope='all'` is the per-call all-scopes override that skips
    filtering regardless of config; any other explicit `scope=` value filters to
    that scope (matching primary OR migration-alternate scopes via `_scope_matches`).

    Each item is stamped with a `corpus_date` string so the one shared
    `_order_timeline_hits` windows and sorts corpus and memory items together,
    and carries a `generated_memory` provenance marker + `memory_id` so the
    merged stream stays distinguishable. WriteQueue (unflushed) writes are
    intentionally excluded: they carry no bi-temporal dates, so they cannot be
    placed on the axis.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.memory.search import _scope_matches, _tokens

    config = _s._get_config()
    store = MemoryStore(config)

    # Resolve the scope predicate. Modes mirror generated-memory recall:
    #   - 'all' (explicit) or config mode 'all'  → no filtering (every scope).
    #   - strict (explicit non-'all' scope, or strict config with no explicit
    #     scope) → only records matching that scope.
    #   - relaxed (config mode relaxed/unknown with no explicit scope) → the
    #     CURRENT scope OR unscoped records. _scope_matches alone does NOT admit
    #     an empty scope, so the "OR unscoped" allowance is explicit here. This
    #     is what keeps relaxed from leaking foreign-scope records: unfiltered
    #     behaviour is reserved for the 'all' opt-in.
    scope_mode = getattr(getattr(config, 'scope', None), 'mode', 'all')
    filter_scope: str | None = None  # the scope to match against (None = unset)
    allow_unscoped = False           # admit records with no scope set
    span_all = False                 # no scope filtering at all
    if scope == 'all':
        span_all = True
    elif scope is not None:
        # An explicit non-'all' scope wins over config mode (including 'all').
        filter_scope = scope
    elif scope_mode == 'all':
        span_all = True
    elif scope_mode == 'strict':
        from pathlib import Path as _Path
        filter_scope = _s._detect_scope(_Path(config.repo_root))
    else:  # relaxed: current scope OR unscoped records
        from pathlib import Path as _Path
        filter_scope = _s._detect_scope(_Path(config.repo_root))
        allow_unscoped = True

    q_terms = _tokens(query_text)
    items: list[dict] = []
    for record in store.list_records(include_inactive=True):
        if not span_all:
            record_unscoped = not record.scope
            scoped_match = filter_scope is not None and _scope_matches(record, filter_scope)
            if not ((allow_unscoped and record_unscoped) or scoped_match):
                continue
        corpus_date = _memory_timeline_date(record)
        if corpus_date is None:
            continue
        # Cheap pre-window before the (cheaper still) token filter: a record
        # outside [since, until] never reaches the merged list, so skip it here
        # too — `_order_timeline_hits` re-applies the same bound on the union.
        if since is not None and corpus_date < since:
            continue
        if until is not None and corpus_date > until:
            continue
        r_terms = _tokens(
            ' '.join([record.content, record.scope or '', ' '.join(record.tags)])
        )
        if q_terms and not (q_terms & r_terms):
            continue
        items.append({
            'channel': 'generated_memory',
            'authority': 'generated_memory',
            'source': 'generated_memory',
            'source_path': 'generated_memory',
            'memory_id': record.id,
            'title': f'memory:{record.id}',
            'text': record.content,
            'corpus_date': corpus_date,
            'state': record.state.value,
            'tier': record.tier.value,
            'evidence': {
                'retrieval_pipeline': 'generated_memory_timeline',
                'memory_id': record.id,
                'corpus_date': corpus_date,
                'state': record.state.value,
            },
        })
        # Bound the scan contribution; the merge re-sorts and caps anyway, but
        # an unbounded home should not balloon the pre-merge list.
        if len(items) >= max_results * 5:
            break
    return items


def _search_timeline_merged(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
    scope: str | None = None,
) -> list[dict]:
    """Unified timeline: corpus `corpus_date` hits + memory bi-temporal records.

    Over-fetches BOTH surfaces, concatenates, then runs `_order_timeline_hits`
    ONCE over the union so corpus and memory items compete on equal footing at
    the date-window boundary (capping the corpus side first via
    `_search_corpus_timeline` would let it crowd out in-window memory records).
    The two surfaces are disjoint — memory records live only in the store, never
    as corpus chunks (the memory JSONL home is not a configured corpus source) —
    so no dedup is needed. Honest degradation: the memory contribution is
    best-effort (a missing/unbuildable store yields corpus-only), and corpus
    dates stay empty until the v10 refresh stamps them, so the tool is useful
    against memory today and fills in corpus dates post-refresh.
    """
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    corpus = _search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
    )
    try:
        memory_items = _memory_timeline_items(
            query_text, since=since, until=until, max_results=max_results,
            scope=scope,
        )
    except Exception:  # noqa: BLE001 — memory is best-effort; degrade to corpus-only
        memory_items = []
    return _order_timeline_hits(
        corpus + memory_items,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )


_HISTORY_MAX_RESULTS = 25  # fixed: recall_history is parameter-less


def _to_utc_iso(dt) -> str:
    """Canonical UTC ISO-8601 string for the recency sort key.

    `_search_history_merged` orders the merged stream by a plain string compare,
    so both surfaces must emit the SAME timestamp shape. Corpus carries an
    explicit `+00:00`; a memory `updated_at` may be tz-naive (legacy records) or
    tz-aware. A naive string lacks the offset and lexically sorts BEFORE a
    same-instant offset string, mis-ranking same-date memory-vs-corpus items.
    Normalizing every memory timestamp to a UTC offset keeps the compare monotone.
    """
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()


def _recent_memory_items(max_results: int) -> list[dict]:
    """Active written/imported memory records, most-recently-MODIFIED first.

    Ordered by updated_at (true wall-clock write time). Derived (shelf-class)
    records are excluded. Reads the store directly and does NOT activate the
    records (no recall_count bump — this is a non-mutating recency browse).
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.memory.index_projection import memory_class_for_record
    from daecore.memory.search import _scope_matches
    config = _s._get_config()
    try:
        records = MemoryStore(config).list_records(include_inactive=False)
    except Exception:  # noqa: BLE001 — memory best-effort; degrade to corpus-only
        return []

    # Resolve the scope predicate. Mirrors `_memory_timeline_items` EXACTLY so a
    # strict-scope workspace never leaks another project's records onto its
    # recency browse. `_recent_memory_items` is parameter-less (no per-call scope
    # override), so the ladder starts at config mode:
    #   - 'all' (the shipped global-recency default) → no filtering (every scope).
    #   - strict → only records matching the detected current scope.
    #   - relaxed → the CURRENT scope OR unscoped records (NOT every scope);
    #     `_scope_matches` alone does not admit an empty scope, so "OR unscoped"
    #     is explicit. Unfiltered behaviour stays reserved for the 'all' opt-in.
    scope_mode = getattr(getattr(config, 'scope', None), 'mode', 'all')
    filter_scope: str | None = None
    allow_unscoped = False
    span_all = False
    if scope_mode == 'all':
        span_all = True
    elif scope_mode == 'strict':
        from pathlib import Path as _Path
        filter_scope = _s._detect_scope(_Path(config.repo_root))
    else:  # relaxed: current scope OR unscoped records
        from pathlib import Path as _Path
        filter_scope = _s._detect_scope(_Path(config.repo_root))
        allow_unscoped = True

    rows = []
    for rec in records:
        if not span_all:
            record_unscoped = not rec.scope
            scoped_match = filter_scope is not None and _scope_matches(rec, filter_scope)
            if not ((allow_unscoped and record_unscoped) or scoped_match):
                continue
        klass = memory_class_for_record(rec)
        if klass == 'derived':
            continue
        updated = getattr(rec, 'updated_at', None)
        if updated is None:
            continue
        rows.append((updated, rec, klass))
    rows.sort(key=lambda t: t[0], reverse=True)
    items = []
    for updated, rec, klass in rows[:max_results]:
        state = getattr(rec, 'state', None)
        items.append({
            'title': f'memory:{rec.id}',
            'text': rec.content,
            'source_path': 'generated_memory',
            'memory_class': klass,
            'memory_id': rec.id,
            'lifecycle_state': getattr(state, 'value', None) or (str(state) if state else None),
            'last_modified': _to_utc_iso(updated),
        })
    return items


def _recent_corpus_items(max_results: int) -> list[dict]:
    """Most-recently-dated corpus documents, one row per source_path.

    corpus_date is the recency signal; NULL-dated docs are omitted. Spans all
    absorbed workspaces — recall_history shows ANY/ALL recent activity, not
    just the active workspace.
    """
    import daecore.server as _s
    searcher = _s._get_searcher()
    conn = getattr(searcher, 'conn', None)
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT source, source_path, content, MAX(corpus_date) AS corpus_date "
            "FROM chunks "
            "WHERE memory_class = 'corpus' AND corpus_date IS NOT NULL "
            "GROUP BY source_path ORDER BY corpus_date DESC LIMIT ?",
            (max_results,),
        ).fetchall()
    except Exception:  # noqa: BLE001 — corpus recency best-effort
        return []
    def _col(row, key: str, idx: int):
        # sqlite3.Row supports key access; a plain-tuple fallback keeps the
        # shape tolerant of row_factory differences.
        return row[key] if hasattr(row, 'keys') else row[idx]

    items = []
    for row in rows:
        cd = _col(row, 'corpus_date', 3)
        items.append({
            'title': _col(row, 'source_path', 1) or _col(row, 'source', 0) or '?',
            'text': _col(row, 'content', 2) or '',
            'source_path': _col(row, 'source_path', 1),
            'memory_class': 'corpus',
            'last_modified': f'{cd}T00:00:00+00:00' if cd else None,
        })
    return items


def _search_history_merged(max_results: int) -> list[dict]:
    """Most-recently-modified items across corpus + written + imported memory.

    No query or embedding — pure recency browse. Merges both surfaces, sorts
    newest-first on the ISO last_modified key, caps to max_results. Derived
    memory records are excluded (written/imported only). Corpus items appear
    only when their corpus_date is stamped (schema-v10+ index); against a
    freshly-built index the result is memory-only, which is acceptable and
    never errors.
    """
    items = [
        it for it in (_recent_memory_items(max_results) + _recent_corpus_items(max_results))
        if it.get('last_modified')
    ]
    items.sort(key=lambda it: it['last_modified'], reverse=True)
    return items[:max_results]


def _search_corpus(
    query_text: str,
    query_embedding,
    *,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    cwd=None,
):
    """Search the whole configured corpus once for global top-K context.

    Corpus-class rows ONLY: memory records live in the same index but are a
    separate channel with their own lifecycle gating and authority ceiling —
    letting them surface here would double-count them against the memory
    channel and mislabel them as canonical corpus.

    ``cwd`` (the per-request relay-stamped launch directory) is threaded into
    the active-workspace resolution so the local boost tracks the request's
    workspace; None preserves the persisted-pointer behavior for the ctx-less
    callers (salience inference, timeline merge).
    """
    import daecore.server as _s

    config = _s._get_config()
    workspace_ids, local_workspace_ids, foreign_floor = _resolve_scoping(
        config, None, cwd=cwd
    )
    needs_reconstitute = any(source.reconstitute for source in config.sources)
    inner_top_k = max(top_k * 3, top_k + 10) if needs_reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_query_variant_pairs(query_text, query_embedding),
        facet_rowids=_s._get_searcher()._rowids_for_facets(
            None, memory_classes=['corpus'],
        ),
        workspace_rowids=_workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    if needs_reconstitute:
        raw = _reconstitute_errors_entries(raw)
    return attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')


def _search_corpus_for_profile(
    query_text: str,
    query_embedding,
    *,
    source_profile: str,
    top_k: int,
    dense_threshold: float,
    cwd=None,
) -> list[dict]:
    """Search selected sources with deterministic per-source caps.

    ``cwd`` (the per-request relay-stamped launch directory) is threaded into
    the active-workspace resolution so the local boost tracks the request's
    workspace; None preserves the persisted-pointer behavior.
    """
    import daecore.server as _s

    config = _s._get_config()
    workspace_ids, local_workspace_ids, foreign_floor = _resolve_scoping(
        config, None, cwd=cwd
    )
    caps = _PREPARE_AGENT_SOURCE_PROFILES[source_profile]
    by_name = {source.name: source for source in config.sources}
    results: list[dict] = []
    for source_name, cap in caps.items():
        if len(results) >= top_k:
            break
        source = by_name.get(source_name)
        if source is None or cap <= 0:
            continue
        remaining = top_k - len(results)
        per_source_k = min(cap, remaining)
        # Call through the parent module so patch.object(server, '_search_source')
        # in tests patches the live binding visible here.
        results.extend(
            _s._search_source(
                query_text,
                query_embedding,
                source_filter=source.name,
                top_k=per_source_k,
                top_n=max(per_source_k * 4, 20),
                dense_threshold=dense_threshold,
                reconstitute=source.reconstitute,
                workspace_ids=workspace_ids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
            )
        )
    return results[:top_k]
