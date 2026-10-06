"""Operation admission and bounded maintenance checks for HTTP requests."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable


class _MaintenanceAdmissionCache:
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


def _run_http_operation(path: str, fn):
    """Execute one registered lifecycle route under central admission."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import HTTP_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    operation_type = HTTP_ENTRYPOINT_OPERATION_TYPES.get(
        path,
        f"daecore.http.unknown.{path.strip('/').replace('/', '.') or 'root'}",
    )
    with operation_scope(operation_type, initiator=Initiator.HTTP):
        return fn()


def _http_operation_refusal(exc):
    from starlette.responses import JSONResponse

    return JSONResponse(exc.refusal.as_dict(), status_code=503)
