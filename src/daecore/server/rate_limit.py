"""MCP tool rate-limit wrapper.

This module bridges the import-light limiter in ``daecore.mcp.rate_limit``
to MCPServer tool handlers. It keeps the policy local to the MCP surface:
tools call ``check_mcp_rate_limit(...)`` before expensive retrieval or
write work, and over-cap requests return a structured JSON-RPC error.
"""
from __future__ import annotations

import os
import threading
import uuid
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

RATE_LIMIT_ERROR_CODE = -32029

_LIMITER_LOCK = threading.Lock()
_LIMITERS: dict[int, RateLimiter] = {}
_PROCESS_SESSION_ID = str(uuid.uuid4())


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


def _client_id(ctx: Any | None) -> str:
    runtime = 'unknown'
    session = _PROCESS_SESSION_ID
    if ctx is not None:
        sess = getattr(ctx, 'session', None)
        if sess is not None:
            params = getattr(sess, 'client_params', None)
            info = getattr(params, 'client_info', None) if params is not None else None
            if info is None and params is not None:
                info = getattr(params, 'clientInfo', None)
            name = getattr(info, 'name', None) if info is not None else None
            if name:
                runtime = '-'.join(str(name).lower().split()) or 'unknown'
            existing = getattr(sess, '_daecore_session_id', None)
            if existing is None:
                existing = str(uuid.uuid4())
                try:
                    sess._daecore_session_id = existing
                except Exception:  # noqa: BLE001
                    existing = session
            session = existing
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
]
