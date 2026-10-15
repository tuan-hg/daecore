"""Operation admission and bounded maintenance checks for HTTP requests."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from daecore.relay_support.protocol import ATTACH_ROUTE_RENEW, HEALTH_ROUTE

# Health checks and session renewals arrive every few seconds. Recording each
# success would push everything else out of the bounded daemon event log, so
# these routes record only failures, error answers and calls slower than this.
_ROUTINE_ROUTES = frozenset({HEALTH_ROUTE, ATTACH_ROUTE_RENEW})
_SLOW_ROUTINE_MS = 1000.0


class MaintenanceAdmissionCache:
    """Keep durable-intent reads off the event loop and out of the hot path."""

    def __init__(
        self,
        reader: Callable[[], dict[str, object] | None],
        *,
        ttl_sec: float = 0.1,
    ) -> None:
        self._reader = reader
        self._ttl_sec = ttl_sec
        self._refresh_lock = asyncio.Lock()
        self._cached: dict[str, object] | None = None
        self._has_cached_value = False
        self._expires_at = 0.0

    def _fresh_value(self) -> tuple[bool, dict[str, object] | None]:
        if not self._has_cached_value or time.monotonic() >= self._expires_at:
            return False, None
        return True, None if self._cached is None else dict(self._cached)

    async def get(self) -> dict[str, object] | None:
        fresh, value = self._fresh_value()
        if fresh:
            return value
        async with self._refresh_lock:
            fresh, value = self._fresh_value()
            if fresh:
                return value
            loop = asyncio.get_running_loop()
            refreshed = await loop.run_in_executor(None, self._reader)
            self._cached = None if refreshed is None else dict(refreshed)
            self._has_cached_value = True
            self._expires_at = time.monotonic() + self._ttl_sec
            return None if self._cached is None else dict(self._cached)


def _run_http_operation(path: str, fn, *, arrived: float | None = None):
    """Execute one registered lifecycle route under central admission. A
    routine call is slow from its monotonic ``arrived`` time, so waiting for
    a worker or for admission counts too."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import HTTP_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    operation_type = HTTP_ENTRYPOINT_OPERATION_TYPES.get(
        path,
        f"daecore.http.unknown.{path.strip('/').replace('/', '.') or 'root'}",
    )
    result = None

    def notable(duration_ms: float) -> bool:
        # An expired renewal answers with an error status instead of raising.
        status = result[1] if isinstance(result, tuple) and len(result) == 2 else None
        if arrived is not None:
            duration_ms = max(duration_ms, (time.monotonic() - arrived) * 1000)
        return duration_ms >= _SLOW_ROUTINE_MS or (isinstance(status, int) and status >= 400)

    routine = path in _ROUTINE_ROUTES
    with operation_scope(operation_type, initiator=Initiator.HTTP, trace_routine_lifecycle=not routine,
                         trace_completion=notable if routine else None):
        result = fn()
    return result


def _http_operation_refusal(exc):
    from starlette.responses import JSONResponse

    return JSONResponse(exc.refusal.as_dict(), status_code=503)
