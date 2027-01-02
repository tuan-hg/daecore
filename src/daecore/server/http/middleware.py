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
# These neither create demand nor hold a drain. A draining daemon still answers a challenge, so its caller meets the
# drain refusal instead of an anonymous 401.
_OBSERVATIONS = frozenset({HEALTH_ROUTE, ATTACH_ROUTE_READY, ATTACH_ROUTE_CHALLENGE})
# Where the span's owner and the drain gate meet: a dict with what the gate admitted.
_SPAN = 'daecore.request_span'


class ReadBeforeAnswerASGI:
    """Read the rest of a request before its answer begins.

    A body that lands while its connection closes makes asyncio drop an unsent refusal, and the relay closes after
    every request. Both limits bound a client that withholds its body or sends a huge one.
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
    """Close a request whose client left before any response began, with a status nobody is left to read.

    Leaving is how a client cancels, and BaseHTTPMiddleware would report that silence as an application error.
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
        # The updater and monitoring tools stay reachable while the daemon shuts down.
        if path.startswith('/admin/') or path in _OBSERVATIONS:
            return await call_next(request)
        maintenance = await self._maintenance_cache.get()
        if maintenance is not None or not controller.is_accepting_requests():
            answer = await _window_answer(request, call_next, maintenance)
            if answer is not None:
                return answer
            return _drain_refusal(controller) if maintenance is None else JSONResponse(maintenance, status_code=503)
        if request.method == 'GET':
            # An idle host's open listen stream is not work: counted, it would keep the daemon resident or hold a
            # drain. Every content tool call is a POST.
            return await call_next(request)
        if not controller.try_admit_request():
            return _drain_refusal(controller)
        return await _run_admitted(request, call_next, controller)


def _drain_refusal(controller):
    return JSONResponse({'error': DRAIN_REFUSAL_ERROR, 'state': controller.state.value}, status_code=503)


async def _window_answer(request, call_next, maintenance):
    """What an update's read window answers while the gate is closed, or None when it has no answer."""
    path = request.url.path
    if path not in {MCP_ROUTE, ATTACH_ROUTE_ACQUIRE} or request.method != 'POST':
        return None
    from daecore.server.lifecycle import get_context

    try:
        view = await asyncio.to_thread(get_context().update_window.view)
        if view is None:
            return None
        if path == ATTACH_ROUTE_ACQUIRE:
            # Availability is observable without admitting a conversation lease or
            # extending daemon lifetime.
            return JSONResponse({**(maintenance or {}),
                                 'capabilities': {UPDATE_WINDOW_CAPABILITY: UPDATE_WINDOW_VERSION}}, status_code=503)
        return await _read_frozen(view, request, call_next)
    except (FrozenReadRefused, LockFault) as exc:
        return _window_refusal(exc) if path == MCP_ROUTE else None


def _window_refusal(exc):
    """The error of a tool call that the read window could not serve."""
    if isinstance(exc, FrozenReadRefused):
        error, status = exc.error, 503
    else:
        # Daecore's own fault, never "updating": the view is closed and the agent learns why.
        from daecore.server.tool_calls import lock_fault_refusal

        error, status = lock_fault_refusal(None, exc).error.model_dump(), 500
    return JSONResponse({'jsonrpc': '2.0', 'id': None, 'error': error}, status_code=status)


async def _read_frozen(view, request, call_next):
    """Serve one call from the update's snapshot, held until the whole response is out."""
    view.begin_response()
    span = request.scope.get(_SPAN)
    if isinstance(span, dict):
        span['frozen'] = view
    try:
        with read_posture.bind(view):
            return await call_next(request)
    finally:
        if not isinstance(span, dict):
            view.end_response()


async def _run_admitted(request, call_next, controller):
    """Run an admitted request inside its span, which ``RequestSpanASGI`` closes.

    ``call_next`` returns when the response starts, which on the SSE tool surface is before the tool body runs.
    """
    span = request.scope.get(_SPAN)
    registry = server_attachments.attachment_registry()
    try:
        if registry is not None:
            registry.begin_request()
    except BaseException:
        # Drain and lifetime admission form one span. If the second cannot open, the
        # first ends now, or every replacement waits on a request that never ran.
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
    """Ends a request's span once the response has fully completed, or when the request unwinds."""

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
        response = _SpannedResponse(scope, send)
        try:
            await self._app(scope, receive, response.forward)
        finally:
            response.close()


class _SpannedResponse:
    """One response on its way out: its content check, the record of its delivery and the end of its span."""

    def __init__(self, scope, send):
        self._scope, self._transport = scope, send
        self._span = scope[_SPAN] = {'admitted': False, 'ended': False}
        from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite

        self._written = ResponseWrite() if _content_call(scope) else None
        if self._written is not None:
            scope[RESPONSE_WRITE_SCOPE_KEY] = self._written
        self._status, self._content_type = 0, ''
        from daecore.server.publication import ASGIContentHandoff

        self._handoff = ASGIContentHandoff(self._send, self._observe, retrieval=scope.get('path') == '/retrieval')

    async def forward(self, message):
        if self._scope.get('path') in (MCP_ROUTE, '/retrieval'):
            await self._handoff.forward(message)
            return
        await self._send(message)
        await self._observe(message)

    def close(self):
        if self._written is not None:
            self._written.close()
        self._end_span()

    async def _send(self, message):
        if 'frozen' in self._span:
            await self._check_frozen(self._span['frozen'], message)
        await self._transport(message)

    async def _check_frozen(self, view, message):
        """Prove a frozen read's privacy and owner again before each piece. Its delivery is never recorded."""
        if self._written is not None:
            self._written.close()
        kind = message.get('type')
        if kind == 'http.response.body' and message.get('body'):
            await asyncio.to_thread(view.check_response)
            view.admit('health')
        elif kind == 'http.response.start':
            view.admit('health')

    async def _observe(self, message):
        if self._written is not None:
            self._note_written(self._written, message)
        if message.get('type') == 'http.response.body' and not message.get('more_body', False):
            if self._written is not None:
                await self._written.finish(content_type=self._content_type, status=self._status)
            self._end_span()

    def _note_written(self, written, message):
        if message.get('type') == 'http.response.start':
            self._status = message['status']
            self._content_type = dict(message.get('headers', ())).get(b'content-type', b'').decode('ascii')
        elif message.get('type') == 'http.response.body':
            written.append(message.get('body', b''))

    def _end_span(self):
        if self._span['ended']:
            return
        self._span['ended'] = True
        if 'frozen' in self._span:
            self._span['frozen'].end_response()
        if not self._span['admitted']:
            return
        drain.get_controller().finish_request()
        registry = server_attachments.attachment_registry()
        if registry is not None:
            registry.end_request(content_call=self._written is not None)
