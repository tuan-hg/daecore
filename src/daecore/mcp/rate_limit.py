"""Per-client MCP tool rate limiter.

Caps each ``(client_id, tool_name)`` pair to ``calls_per_minute`` invocations
over a sliding 60-second window.  Over-
cap calls return a structured ``RateLimitDecision`` carrying the wait
time the caller should observe before retrying; the MCP tool wrapper
translates that into a JSON-RPC error response with ``retry_after_ms``.

This module owns ONLY the in-memory limiter — the wrapper that consults
it from inside each ``@mcp.tool()`` handler, and the doctor check that
surfaces a sustained over-cap rate, live in their respective surfaces
so this stays import-light (no MCPServer, no event-log dependency).

Sliding window vs fixed window: sliding (rolling 60 s) is preferred so
a burst at the boundary of a fixed window does not bypass the cap by
straddling the reset.  The implementation keeps a per-bucket list of
recent invocation timestamps; the list is pruned on every check.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

DEFAULT_CALLS_PER_MINUTE: int = 60
"""Default per-(client, tool) cap.  Configurable via
``[mcp].rate_limit_per_min`` in ``~/.daecore/daecore.toml``; the wrapper
module resolves the precedence (env > authority > default)."""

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
        self._over_cap_events: list[float] = []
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
                self._over_cap_events.append(now)
                # Trim over-cap event log to the rolling window too.
                cutoff = now - WINDOW_SEC
                self._over_cap_events[:] = [
                    t for t in self._over_cap_events if t > cutoff
                ]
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

    def over_cap_rate(self, *, now: float | None = None) -> float:
        """Return the fraction of recent calls that hit the cap.

        Doctor's read-audit-rate-anomaly check consumes this and reports
        a warning when the rate exceeds 5%, suggesting a misbehaving
        agent stuck in a tight retry loop.
        """
        now = now if now is not None else time.monotonic()
        cutoff = now - WINDOW_SEC
        with self._lock:
            recent_over = [t for t in self._over_cap_events if t > cutoff]
            recent_total = sum(
                1
                for bucket in self._buckets.values()
                for t in bucket
                if t > cutoff
            )
            recent_total += len(recent_over)
        if recent_total == 0:
            return 0.0
        return len(recent_over) / recent_total


__all__ = [
    'DEFAULT_CALLS_PER_MINUTE',
    'RateLimitDecision',
    'RateLimiter',
    'WINDOW_SEC',
]
