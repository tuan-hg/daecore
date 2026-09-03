"""MCP input clamps and request-context extraction.

Constant sentinels (_MCP_MAX_RESULTS, _MCP_MAX_QUERY_CHARS,
_MCP_DEFAULT_THRESHOLD) are defined here and re-exported from
``daecore.server.search`` and ``daecore.server.__init__`` for read access
in test assertions. Consuming modules bind them at import time, so
overriding one in a test means patching the consuming module's binding,
not a re-export.
"""
from __future__ import annotations

from daecore.relay import CWD_META_KEY
from daecore.server.attribution import (
    extract_agent_attribution as _shared_extract_agent_attribution,
)

# ---------------------------------------------------------------------------
# MCP input clamps
# ---------------------------------------------------------------------------

_MCP_MAX_RESULTS = 100
_MCP_MAX_QUERY_CHARS = 4000
_MCP_DEFAULT_THRESHOLD = 0.20


class QueryTooLongError(ValueError):
    """A request query exceeded the explicit server boundary."""


def _clamp_query(query) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if not query.strip():
        raise ValueError("query must be non-empty")
    if len(query) > _MCP_MAX_QUERY_CHARS:
        raise QueryTooLongError(
            f"query exceeds the {_MCP_MAX_QUERY_CHARS}-character request limit"
        )
    return query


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

    Delegates to ``daecore.server.attribution`` — the single owner of the
    identity precedence (relay episode -> legacy connection scratch ->
    ``unattributed_session`` -> process id). The runtime name is the
    normalised ``client_info.name`` from the handshake or per-request client
    identity.
    """
    return _shared_extract_agent_attribution(ctx)


def _extract_request_cwd(ctx) -> str | None:
    """Return the per-request launch cwd the relay stamped, or None.

    The native-free relay (``daecore.relay``) stamps its launch directory —
    the workspace the MCP host spawned it in — onto every forwarded request as
    ``params._meta.cwd`` (a transport-only, model-invisible field). The MCP
    lowlevel server surfaces ``params._meta`` as ``ctx.request_context.meta``
    (``RequestParams.Meta`` allows extra keys), readable here from the tool
    worker thread because MCPServer's ``request_context`` is a plain instance
    attribute, not a contextvar.

    Returns None on every absent/degraded path — an old relay that does not
    stamp, a direct call, or a test ctx with ``request_context=None``. There is
    no second source to fall back to: such a request is honestly unresolved.
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
    except (AttributeError, ValueError):
        # MCPServer raises ValueError("Context is not available outside of a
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
        cwd = extra.get(CWD_META_KEY)
    if cwd is None:
        cwd = getattr(meta, CWD_META_KEY, None)
    if cwd is None and isinstance(meta, dict):
        cwd = meta.get(CWD_META_KEY)
    return cwd if isinstance(cwd, str) and cwd.strip() else None
