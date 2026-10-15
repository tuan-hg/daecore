"""Health and attachment routes: the daemon's relay-facing HTTP surface."""
from __future__ import annotations

import json

from starlette.responses import JSONResponse

from daecore.relay_support.protocol import (
    CHALLENGE_BODY_LIMIT,
    CHALLENGE_TTL_SEC,
    HEALTH_ROUTE,
    public_health_view,
)
from daecore.server import attachments as server_attachments
from daecore.server import health as server_health
from daecore.server.auth_gate import PRINCIPAL_SCOPE_KEY
from daecore.server.http import admission as server_http_admission


async def health(request):
    # Build the snapshot OFF the event loop (like the admin routes):
    # even with the accelerator detection cached, the pidfile
    # read + drain/update lookups are blocking I/O, and /health must
    # stay responsive for concurrent /mcp requests + the drain gate.
    import asyncio as _asyncio
    import functools as _functools
    import time as _time

    from daecore.operations.errors import OperationRefusedError

    arrived = _time.monotonic()

    # Two tiers of one document: an unauthenticated reader gets the
    # identity fields the relay and launcher need to recognize a
    # Daecore daemon; the credential unlocks everything else. The
    # tier is decided first so the public read never computes the
    # posture block it would discard.
    authenticated = request.scope.get(PRINCIPAL_SCOPE_KEY) is not None
    build = _functools.partial(server_health.build_health_snapshot, include_private=authenticated)
    loop = _asyncio.get_running_loop()
    try:
        snap = await loop.run_in_executor(
            None,
            lambda: server_http_admission._run_http_operation(HEALTH_ROUTE, build, arrived=arrived),
        )
    except OperationRefusedError as exc:
        return server_http_admission._http_operation_refusal(exc)
    if not authenticated:
        return JSONResponse(public_health_view(snap))
    return JSONResponse(snap)


async def attach_acquire(request):
    return await server_attachments.handle_attach_request(request, JSONResponse, action='acquire')


async def attach_renew(request):
    return await server_attachments.handle_attach_request(request, JSONResponse, action='renew')


async def attach_release(request):
    return await server_attachments.handle_attach_request(request, JSONResponse, action='release')


async def attach_ready(request):
    return await server_attachments.handle_attach_request(request, JSONResponse, action='ready')


async def attach_challenge(request):
    """Answer a client nonce with this run's challenge answer.

    Public by design: it carries no content, proves nothing about the
    caller, and is how every credential is obtained. It bypasses the
    drain gate so a draining daemon can still be addressed by an
    authenticated frame, and it never counts as demand.
    """
    registry = server_attachments.attachment_registry()
    if registry is None:
        return JSONResponse(
            {'error': 'attachment registry unavailable', 'retryable': True},
            status_code=503,
        )
    # The only anonymous route that runs handler code reads a body,
    # so the body is bounded while it is read.
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > CHALLENGE_BODY_LIMIT:
            return JSONResponse({'error': 'invalid challenge nonce'}, status_code=400)
    try:
        payload = json.loads(bytes(body))
    except ValueError:  # a malformed body is a bad nonce
        payload = {}
    nonce = payload.get('nonce') if isinstance(payload, dict) else None
    answer = registry.issue_challenge(nonce)
    if answer is None:
        return JSONResponse({'error': 'invalid challenge nonce'}, status_code=400)
    return JSONResponse({'nonce': answer, 'ttl_sec': CHALLENGE_TTL_SEC})
