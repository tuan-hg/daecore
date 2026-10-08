"""The drain gate and the request span that closes only when a response completes."""
from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from daecore.daemon import drain
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    DRAIN_REFUSAL_ERROR,
    HEALTH_ROUTE,
    MCP_ROUTE,
)
from daecore.server import attachments as server_attachments


class DrainGateMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, maintenance_cache):
        super().__init__(app)
        self._maintenance_cache = maintenance_cache

    async def dispatch(self, request, call_next):
        controller = drain.get_controller()
        path = request.url.path
        # /admin/* and /health bypass the drain gate so the
        # explicit updater and monitoring tools stay reachable
        # while the daemon is shutting down.
        if path.startswith('/admin/') or path in {
            HEALTH_ROUTE, ATTACH_ROUTE_READY, ATTACH_ROUTE_CHALLENGE,
        }:
            # Health, readiness, and the credential challenge are
            # diagnostic or credential observations. None of them may
            # create demand or join the drain counter; only /attach
            # itself becomes a lease. A draining daemon still answers
            # challenges so an authenticated frame can reach its
            # drain refusal instead of an anonymous 401.
            return await call_next(request)
        maintenance = await self._maintenance_cache.get()
        if maintenance is not None or not controller.is_accepting_requests():
            if maintenance is not None:
                return JSONResponse(maintenance, status_code=503)
            return JSONResponse(
                {
                    'error': DRAIN_REFUSAL_ERROR,
                    'state': controller.state.value,
                },
                status_code=503,
            )
        if request.method == 'GET':
            # A streamable-HTTP GET is the long-lived server->client
            # listen stream, not work: it must neither hold the
            # demand lifetime (an idle host with an open stream would
            # make the daemon resident) nor enter the drain counter
            # (a held stream would pin wait_for_drain to its force
            # timeout). Every content tool call is a POST and gets
            # the full admitted span. New streams are still refused
            # above once a drain begins.
            return await call_next(request)
        if not controller.try_admit_request():
            return JSONResponse(
                {
                    'error': DRAIN_REFUSAL_ERROR,
                    'state': controller.state.value,
                },
                status_code=503,
            )
        # Admission opens the request span; the OUTER pure-ASGI
        # wrapper closes it once the response has fully completed.
        # BaseHTTPMiddleware's call_next returns at response START
        # (header time) — for the SSE tool surface that is BEFORE
        # the tool body runs, so ending the span here would let the
        # final-detach grace (and a drain) treat an executing tool
        # as finished and shut the daemon down mid-call.
        span = request.scope.get('daecore.request_span')
        registry = server_attachments._attachment_registry()
        try:
            if registry is not None:
                registry.begin_request()
        except BaseException:
            # Drain admission and lifetime admission form one span.
            # If lifetime accounting cannot open, release the drain
            # count immediately or every replacement will wait on a
            # request that never reached the application.
            controller.finish_request()
            raise
        if isinstance(span, dict):
            span['admitted'] = True
            return await call_next(request)
        # No outer wrapper (direct app use in tests): close inline.
        try:
            return await call_next(request)
        finally:
            controller.finish_request()
            if registry is not None:
                registry.end_request()


class RequestSpanASGI:
    """Outermost ASGI wrapper owning request-span RELEASE.

    The span ends only when the response has fully completed — the
    final body message is sent, or the request coroutine unwinds
    (client disconnect, exception) — never at header time. Release
    is idempotent and fires only for spans the drain gate admitted.
    """

    def __init__(self, app):
        self._app = app

    def __getattr__(self, name):
        # Tests and tooling reach Starlette attributes (routes,
        # add_middleware) through the wrapper.
        return getattr(self._app, name)

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            await self._app(scope, receive, send)
            return
        span = {'admitted': False, 'ended': False}
        scope['daecore.request_span'] = span
        from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite

        written = ResponseWrite() if scope.get('path') in (MCP_ROUTE, '/retrieval') and scope.get('method') == 'POST' else None
        if written is not None:
            scope[RESPONSE_WRITE_SCOPE_KEY] = written
        response_status, content_type = 0, ''

        def _end_span():
            if span['ended'] or not span['admitted']:
                return
            span['ended'] = True
            drain.get_controller().finish_request()
            registry = server_attachments._attachment_registry()
            if registry is not None:
                registry.end_request()

        async def _send(message):
            nonlocal response_status, content_type
            await send(message)
            if written is not None:
                if message.get('type') == 'http.response.start':
                    response_status = message['status']
                    content_type = dict(message.get('headers', ())).get(b'content-type', b'').decode('ascii')
                elif message.get('type') == 'http.response.body':
                    written.append(message.get('body', b''))
            if (
                message.get('type') == 'http.response.body'
                and not message.get('more_body', False)
            ):
                if written is not None:
                    await written.finish(content_type=content_type, status=response_status)
                _end_span()

        try:
            await self._app(scope, receive, _send)
        finally:
            if written is not None:
                written.close()
            _end_span()
