"""MCP tool rate-limit wrapper.

This module bridges the import-light limiter in ``daecore.mcp.rate_limit``
to the MCP surface. The common tool guard (``tool_runtime.run_mcp_tool``)
calls ``check_mcp_rate_limit(...)`` before any other gate, so every
registered public tool is limited by construction; over-cap requests
return a structured JSON-RPC error. Tool bodies carry no enforcement.
"""
from __future__ import annotations

import os
import threading
from typing import Any

try:
    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData
except ImportError:  # pragma: no cover - exercised only under lightweight test stubs
    class ErrorData:  # type: ignore[no-redef]
        def __init__(self, *, code: int, message: str, data: Any | None = None):
            self.code = code
            self.message = message
            self.data = data

    class McpError(Exception):  # type: ignore[no-redef]
        def __init__(self, error: ErrorData):
            super().__init__(error.message)
            self.error = error

from daecore.mcp.rate_limit import DEFAULT_CALLS_PER_MINUTE, RateLimiter
from daecore.server.attribution import (
    _PROCESS_SESSION_ID,  # noqa: F401 — shared ctx-less identity, one per process
    extract_agent_attribution,
)

RATE_LIMIT_ERROR_CODE = -32029

_LIMITER_LOCK = threading.Lock()
_LIMITERS: dict[int, RateLimiter] = {}


def check_mcp_rate_limit(
    tool_name: str,
    ctx: Any | None,
    *,
    config: Any | None = None,
) -> None:
    """Raise ``McpError`` when the caller exceeds the configured cap."""
    limit = _resolve_limit(config)
    limiter = _limiter_for(limit)
    client_id = _client_id(ctx)
    decision = limiter.check(client_id, tool_name)
    if decision.allowed:
        return

    _emit_rate_limited_event(
        tool_name=tool_name,
        client_id=client_id,
        limit=limit,
        retry_after_ms=decision.retry_after_ms,
        current_count=decision.current_count,
    )
    raise McpError(
        ErrorData(
            code=RATE_LIMIT_ERROR_CODE,
            message='Daecore MCP rate limit exceeded',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'limit_per_min': limit,
                'retry_after_ms': decision.retry_after_ms,
                'current_count': decision.current_count,
            },
        )
    )


def _resolve_limit(config: Any | None = None) -> int:
    """Resolve rate cap with env > config > default precedence."""
    if 'DAECORE_MCP_RATE_LIMIT_PER_MIN' in os.environ:
        try:
            value = int(os.environ['DAECORE_MCP_RATE_LIMIT_PER_MIN'])
            if value >= 1:
                return value
        except ValueError:
            pass
    if config is not None:
        mcp_section = getattr(config, 'mcp', None)
        if mcp_section is not None:
            cfg_value = getattr(mcp_section, 'rate_limit_per_min', None)
            if cfg_value is not None and int(cfg_value) >= 1:
                return int(cfg_value)
    return DEFAULT_CALLS_PER_MINUTE


def _limiter_for(limit: int) -> RateLimiter:
    with _LIMITER_LOCK:
        limiter = _LIMITERS.get(limit)
        if limiter is None:
            limiter = RateLimiter(calls_per_minute=limit)
            _LIMITERS[limit] = limiter
        return limiter


def reset_rate_limiters_for_tests() -> None:
    """Clear process buckets so one pytest example cannot rate-limit another."""
    with _LIMITER_LOCK:
        _LIMITERS.clear()


def _client_id(ctx: Any | None) -> str:
    """Stable rate-limit identity: ``runtime:session``.

    ``session`` follows the identity precedence in ``server.attribution``
    (relay episode -> legacy connection scratch -> ``unattributed_session`` ->
    process id), so buckets survive across requests instead of fragmenting
    per call. All ``unattributed_session`` callers of one runtime deliberately
    share one conservative bucket.
    """
    runtime, session = extract_agent_attribution(ctx)
    return f'{runtime}:{session}'


def _emit_rate_limited_event(
    *,
    tool_name: str,
    client_id: str,
    limit: int,
    retry_after_ms: int,
    current_count: int,
) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event
        append_mcp_event(
            'rate_limited',
            'warn',
            tool=tool_name,
            client_id=client_id,
            limit_per_min=limit,
            retry_after_ms=retry_after_ms,
            current_count=current_count,
            action_hint='agent should back off before retrying this MCP tool',
        )
    except Exception:  # noqa: BLE001
        pass


__all__ = [
    'RATE_LIMIT_ERROR_CODE',
    'check_mcp_rate_limit',
    'reset_rate_limiters_for_tests',
]
