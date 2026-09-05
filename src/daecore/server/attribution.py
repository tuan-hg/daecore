"""Shared MCP request attribution: agent runtime + connection-episode identity.

Single owner of the (agent_runtime, agent_session) contract consumed by
search telemetry, the rate limiter, and tool_runtime. Under MCP SDK v2 the
``ServerSession`` handlers receive is a per-request proxy, so an identity
stamped on it dies with the request; the durable carriers are, in precedence
order:

1. the relay-attested connection episode in ``params._meta['daecore/episode']``
   (minted once per host<->relay attachment; survives daemon swaps),
2. for handshake-era connections, a stamp-once id in the SDK ``Connection``
   per-connection scratch ``state`` (stdio and legacy streamable HTTP),
3. the fail-closed ``unattributed_session`` constant for modern-era requests
   that carry no episode (the modern ``Connection`` is per-request, so its
   scratch would fragment exactly like the session proxy),
4. one process-lifetime id for ctx-less callers (CLI, warmup, tests).

The episode is transport-supplied and unauthenticated today: a direct client
can claim one. That grants no authority (identity here feeds telemetry and
rate-limit bucketing only) and is recorded as a named gap until route
authentication lands.
"""
from __future__ import annotations

import uuid as _uuid_mod

from daecore.relay import EPISODE_META_KEY

try:  # daemon-side only; tolerate exotic embedding without mcp_types
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS as _MODERN_VERSIONS
except Exception:  # noqa: BLE001
    _MODERN_VERSIONS = ('2026-07-28',)

CONNECTION_STATE_KEY = 'daecore_episode'
UNATTRIBUTED_SESSION = 'unattributed_session'
_UNKNOWN_RUNTIME = 'unknown'
_EPISODE_MAX_LEN = 128

# One id per daemon process for ctx-less attribution. Previously three
# modules each minted their own, so a ctx-less recall, rate-limit key, and
# tool-runtime id in one process were mutually unattributable.
_PROCESS_SESSION_ID = str(_uuid_mod.uuid4())


def extract_agent_attribution(ctx) -> tuple[str, str]:
    """Return ``(agent_runtime, agent_session)`` for an MCP Context."""
    return _runtime_name(ctx), _session_identity(ctx)


def memory_producer_id(agent_runtime: str | None) -> str:
    """Return durable authored provenance for one trusted host adapter.

    ``unknown`` is a telemetry sentinel, not a producer identity.  A request
    without MCP client information therefore records the honest generic
    ``host-agent`` subtype instead of persisting that diagnostic sentinel.
    The model-facing tool has no producer argument, so callers cannot select
    this value themselves.
    """
    normalized = str(agent_runtime or '').strip()
    if not normalized or normalized == _UNKNOWN_RUNTIME:
        return 'host-agent'
    return normalized


def telemetry_client_id(agent_runtime: str | None, agent_session: str | None) -> str:
    """The ``runtime:session`` identity every telemetry row carries.

    One spelling for read-audit, write-audit, rate-limit, timeout, and busy
    rows, so one session can be followed across all of them.
    """
    return f'{agent_runtime or _UNKNOWN_RUNTIME}:{agent_session}'


def relay_episode(ctx) -> str | None:
    """The relay-attested connection episode, or None when unattested.

    Distinct from ``agent_session``, which falls back to a minted or
    process-level identity so telemetry always has SOMETHING to group on.
    A delivery receipt needs the attested value specifically: without a
    relay episode there is no acknowledging party to bind the token to.
    """
    return _episode_from_meta(ctx)


def _runtime_name(ctx) -> str:
    if ctx is None:
        return _UNKNOWN_RUNTIME
    sess = getattr(ctx, 'session', None)
    if sess is None:
        return _UNKNOWN_RUNTIME
    try:
        params = sess.client_params
    except AttributeError:
        params = None
    if params is None:
        return _UNKNOWN_RUNTIME
    info = getattr(params, 'client_info', None)
    if info is None:
        # Wire-alias tolerance for MCP v1-shaped doubles and older clients.
        info = getattr(params, 'clientInfo', None)
    name = getattr(info, 'name', None) if info is not None else None
    if not name:
        return _UNKNOWN_RUNTIME
    return '-'.join(str(name).lower().split()) or _UNKNOWN_RUNTIME


def _session_identity(ctx) -> str:
    if ctx is None:
        return _PROCESS_SESSION_ID
    sess = getattr(ctx, 'session', None)
    if sess is None:
        return _PROCESS_SESSION_ID
    episode = _episode_from_meta(ctx)
    if episode is not None:
        return episode
    conn = getattr(sess, '_connection', None)
    if conn is None:
        # Test doubles / exotic transports without a Connection: preserve the
        # pre-v2 stamp-once-on-session semantics (stable for a stable object).
        existing = getattr(sess, '_daecore_session_id', None)
        if isinstance(existing, str) and existing:
            return existing
        minted = str(_uuid_mod.uuid4())
        try:
            sess._daecore_session_id = minted
        except Exception:  # noqa: BLE001 — slotted/frozen doubles
            return _PROCESS_SESSION_ID
        return minted
    if _is_modern(conn):
        return UNATTRIBUTED_SESSION
    state = getattr(conn, 'state', None)
    if isinstance(state, dict):
        existing = state.get(CONNECTION_STATE_KEY)
        if isinstance(existing, str) and existing:
            return existing
        minted = str(_uuid_mod.uuid4())
        try:
            state[CONNECTION_STATE_KEY] = minted
        except Exception:  # noqa: BLE001
            return UNATTRIBUTED_SESSION
        return minted
    return UNATTRIBUTED_SESSION


def _is_modern(conn) -> bool:
    version = getattr(conn, 'protocol_version', None)
    return isinstance(version, str) and version in _MODERN_VERSIONS


def _episode_from_meta(ctx) -> str | None:
    """Read the relay-stamped episode off ``request_context.meta``.

    Same access ladder as ``search._extract_request_cwd``: pydantic
    ``model_extra`` first, then plain-dict meta. No attribute tier — the key
    contains ``/`` and can never be an attribute name.
    """
    try:
        request_context = ctx.request_context
    except (AttributeError, ValueError):
        return None
    meta = getattr(request_context, 'meta', None) if request_context is not None else None
    if meta is None:
        return None
    value = None
    extra = getattr(meta, 'model_extra', None)
    if isinstance(extra, dict):
        value = extra.get(EPISODE_META_KEY)
    if value is None and isinstance(meta, dict):
        value = meta.get(EPISODE_META_KEY)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()[:_EPISODE_MAX_LEN]
