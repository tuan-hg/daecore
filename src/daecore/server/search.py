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


# ---------------------------------------------------------------------------
# Per-source retrieval profile caps (used by prepare_agent_context)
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


def _search_source(
    query_text: str,
    query_embedding,
    *,
    source_filter: str,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    reconstitute: bool,
):
    import daecore.server as _s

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
    )
    if reconstitute:
        raw = _reconstitute_errors_entries(raw)
    # Per-source recalls query specific corpora; MemTable entries are
    # memory-source records and must not appear under another source's
    # authority. Pending memory writes surface via `recall_memory` only.
    return attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')


def _search_corpus(
    query_text: str,
    query_embedding,
    *,
    top_k: int,
    top_n: int,
    dense_threshold: float,
):
    """Search the whole configured corpus once for global top-K context."""
    import daecore.server as _s

    config = _s._get_config()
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
) -> list[dict]:
    """Search selected sources with deterministic per-source caps."""
    import daecore.server as _s

    config = _s._get_config()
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
            )
        )
    return results[:top_k]
