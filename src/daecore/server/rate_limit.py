"""Per-client sliding-window limits and their MCP refusals."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from mcp.shared.exceptions import MCPError

from daecore.server.attribution import extract_agent_attribution, telemetry_client_id

DEFAULT_CALLS_PER_MINUTE: int = 60
"""Default per-(client, tool) cap.  Configurable via
``[mcp].rate_limit_per_min`` in ``~/.daecore/daecore.toml``; ``_resolve_limit``
applies the precedence (env > authority > default)."""

WINDOW_SEC: float = 60.0

# Stale-key sweep trigger. Entries within a bucket are pruned on every check,
# but the KEYS were never deleted, so a long-lived daemon accumulated one
# bucket per (client, tool) ever seen. Swept lazily once the dict grows past
# this bound; live buckets (newest entry still inside the window) survive.
EVICTION_THRESHOLD: int = 512


@dataclass
class RateLimitDecision:
    """Outcome of a single rate-limit check.

    ``allowed=True`` means the caller should proceed.  ``allowed=False``
    carries the millisecond hint the caller surfaces in the
    ``retry_after_ms`` field of the structured MCP error response.
    """

    allowed: bool
    retry_after_ms: int = 0
    current_count: int = 0


class RateLimiter:
    """Sliding-window per-(client, tool) call counter.

    Thread-safe — the lock is held only during the prune+check+append
    path, which is O(window calls) in the worst case but typically a
    handful of entries since the prune drops anything older than 60 s.
    """

    def __init__(self, *, calls_per_minute: int = DEFAULT_CALLS_PER_MINUTE) -> None:
        if calls_per_minute < 1:
            raise ValueError('calls_per_minute must be >= 1')
        self._calls_per_minute = calls_per_minute
        self._buckets: dict[tuple[str, str], list[float]] = {}
        self._lock = threading.Lock()

    @property
    def calls_per_minute(self) -> int:
        return self._calls_per_minute

    def check(
        self,
        client_id: str,
        tool_name: str,
        *,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Return whether ``(client_id, tool_name)`` may proceed.

        On allow: appends the timestamp to the bucket and returns
        ``allowed=True``.  On deny: does NOT append (over-cap calls do
        not count toward the next window) and returns ``allowed=False``
        with ``retry_after_ms`` set to the time until the oldest entry
        in the bucket falls out of the window.
        """
        now = now if now is not None else time.monotonic()
        window_start = now - WINDOW_SEC
        with self._lock:
            if len(self._buckets) > EVICTION_THRESHOLD:
                stale = [
                    k for k, entries in self._buckets.items()
                    if not entries or entries[-1] <= window_start
                ]
                for k in stale:
                    del self._buckets[k]
            key = (client_id, tool_name)
            bucket = self._buckets.setdefault(key, [])
            # Prune entries that have aged out of the window.
            bucket[:] = [t for t in bucket if t > window_start]
            if len(bucket) >= self._calls_per_minute:
                oldest = min(bucket)
                retry_after_sec = max(0.0, WINDOW_SEC - (now - oldest))
                return RateLimitDecision(
                    allowed=False,
                    retry_after_ms=int(retry_after_sec * 1000) + 1,
                    current_count=len(bucket),
                )
            bucket.append(now)
            return RateLimitDecision(
                allowed=True,
                current_count=len(bucket),
            )


RATE_LIMIT_ERROR_CODE = -32029


class MCPRateLimiter:
    """Own one serving lifetime's buckets and its structured refusals."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._limiters: dict[int, RateLimiter] = {}

    def check(
        self,
        tool_name: str,
        ctx: Any | None,
        *,
        config: Any | None = None,
    ) -> None:
        """Raise ``MCPError`` when the caller exceeds the configured cap."""
        limit = _resolve_limit(config)
        with self._lock:
            limiter = self._limiters.get(limit)
            if limiter is None:
                limiter = RateLimiter(calls_per_minute=limit)
                self._limiters[limit] = limiter
        # The telemetry identity (``runtime:session``) keeps buckets stable
        # across requests; unattributed callers of one runtime share a bucket.
        client_id = telemetry_client_id(*extract_agent_attribution(ctx))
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
        raise MCPError(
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
    except Exception:  # noqa: BLE001 - telemetry must never affect the limiter
        pass


__all__ = [
    'DEFAULT_CALLS_PER_MINUTE',
    'RateLimitDecision',
    'RateLimiter',
    'WINDOW_SEC',
    'RATE_LIMIT_ERROR_CODE',
    'MCPRateLimiter',
]
