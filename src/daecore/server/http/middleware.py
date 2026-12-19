"""The layers around every daemon request: body first, drain gate, and a span that ends with the response."""
from __future__ import annotations

import asyncio
from contextlib import suppress

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from daecore import read_posture
from daecore._exclusive_lock import LockFault
from daecore.daemon import drain
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    DRAIN_REFUSAL_ERROR,
    HEALTH_ROUTE,
    MCP_ROUTE,
    UPDATE_WINDOW_CAPABILITY,
    UPDATE_WINDOW_VERSION,
)
from daecore.server import attachments as server_attachments

# How much of an unread request is read before its answer, and how long that may take.
_UNREAD_BODY_BYTES = 1 << 20
_UNREAD_BODY_SECONDS = 2.0


class ReadBeforeAnswerASGI:
    """Read the rest of a request before its answer begins.

    A refusal is decided from the headers, so its answer can be ready before the
    body arrives. When the client also asked to close the connection, a body that
    lands during that close makes asyncio's TLS layer abort it and drop whatever it
    has not sent, and the client sees a lost connection instead of the refusal. The
    relay sends every request that way. Both limits keep a client that withholds
    its body, or sends a huge one, from holding the answer back.
    """

    def __init__(self, app):
        self._app = app

    def __getattr__(self, name):
        # Tests and tooling reach Starlette attributes through the wrapper.
        return getattr(self._app, name)

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http' or not _declares_body(scope):
            await self._app(scope, receive, send)
            return
        unread = True

        async def watched_receive():
            nonlocal unread
            message = await receive()
            unread = message.get('type') == 'http.request' and message.get('more_body', False)
            return message

        async def read_rest():
            left = _UNREAD_BODY_BYTES
            while unread and left > 0:
                left -= len((await watched_receive()).get('body', b''))

        async def answer(message):
            if unread and message.get('type') == 'http.response.start':
                with suppress(TimeoutError):
                    await asyncio.wait_for(read_rest(), _UNREAD_BODY_SECONDS)
            await send(message)

        await self._app(scope, watched_receive, answer)


def _declares_body(scope) -> bool:
    """Whether the headers announce a body; HTTP/1.1 allows none otherwise."""
    headers = dict(scope.get('headers') or ())
    return b'transfer-encoding' in headers or headers.get(b'content-length', b'0') != b'0'


class ClientLeftASGI:
    """Close a request whose client left before any response began.

    Leaving is how a client cancels: the SDK ends the request in silence, and
    BaseHTTPMiddleware reports silence as an application error. This answers
    for the SDK, inside the drain gate, with a status nobody is left to read.
    Silence from a client that stayed remains that error.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            await self.app(scope, receive, send)
            return
        client_left = response_began = False

        async def watched_receive():
            nonlocal client_left
            message = await receive()
            client_left = client_left or message.get('type') == 'http.disconnect'
            return message

        async def watched_send(message):
            nonlocal response_began
            response_began = response_began or message.get('type') == 'http.response.start'
            await send(message)

        await self.app(scope, watched_receive, watched_send)
        if client_left and not response_began:
            await Response(status_code=499)(scope, receive, send)


def _content_call(scope) -> bool:
    return scope.get('path') in (MCP_ROUTE, '/retrieval') and scope.get('method') == 'POST'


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
            if path in {MCP_ROUTE, ATTACH_ROUTE_ACQUIRE} and request.method == 'POST':
                from daecore.server.lifecycle import get_context

                try:
                    view = await asyncio.to_thread(get_context().update_window.view)
                    if view is not None:
                        if path == ATTACH_ROUTE_ACQUIRE:
                            # Availability is observable without admitting a
                            # conversation lease or extending daemon lifetime.
                            return JSONResponse({**(maintenance or {}),
                                'capabilities': {UPDATE_WINDOW_CAPABILITY: UPDATE_WINDOW_VERSION}}, status_code=503)
                        view.begin_response()
                        span = request.scope.get('daecore.request_span')
                        if isinstance(span, dict):
                            span['frozen'] = view
                        try:
                            with read_posture.bind(view):
                                return await call_next(request)
                        finally:
                            if not isinstance(span, dict):
                                view.end_response()
                except FrozenReadRefused as exc:
                    if path == MCP_ROUTE:
                        return JSONResponse({'jsonrpc': '2.0', 'id': None, 'error': exc.error}, status_code=503)
                except LockFault as exc:
                    # Daecore's own fault, never "updating": the view is closed and the agent learns why.
                    if path == MCP_ROUTE:
                        from daecore.server.content_access import lock_fault_refusal

                        return JSONResponse({'jsonrpc': '2.0', 'id': None, 'error': lock_fault_refusal(None, exc)},
                                            status_code=500)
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
        registry = server_attachments.attachment_registry()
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
                registry.end_request(content_call=_content_call(request.scope))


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

        written = ResponseWrite() if _content_call(scope) else None
        if written is not None:
            scope[RESPONSE_WRITE_SCOPE_KEY] = written
        response_status, content_type = 0, ''

        def _end_span():
            if span['ended']:
                return
            span['ended'] = True
            if 'frozen' in span:
                span['frozen'].end_response()
            if not span['admitted']:
                return
            drain.get_controller().finish_request()
            registry = server_attachments.attachment_registry()
            if registry is not None:
                registry.end_request(content_call=written is not None)

        async def _transport_send(message):
            if 'frozen' in span:
                if written is not None:
                    written.close()
                if message.get('type') == 'http.response.body' and message.get('body'):
                    await asyncio.to_thread(span['frozen'].check_response)
                    span['frozen'].admit('health')
                elif message.get('type') == 'http.response.start':
                    span['frozen'].admit('health')
            await send(message)

        async def _observe_send(message):
            nonlocal response_status, content_type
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

        from daecore.server.publication import ASGIContentHandoff

        publication = ASGIContentHandoff(_transport_send, _observe_send, retrieval=scope.get('path') == '/retrieval')

        async def _send(message):
            if scope.get('path') in (MCP_ROUTE, '/retrieval'):
                await publication.forward(message)
            else:
                await _transport_send(message)
                await _observe_send(message)

        try:
            await self._app(scope, receive, _send)
        finally:
            if written is not None:
                written.close()
            _end_span()
