"""A request is read to its end before its answer begins.

A refusal is decided from the headers. If it goes out while the body is still
arriving on a connection that is about to close, the TLS layer can abort the
close and lose the refusal, so each test follows the order of reads and sends.
"""
from __future__ import annotations

import asyncio

import pytest

from daecore.daemon import attachments, drain
from daecore.relay_support import protocol
from daecore.server import maintenance as server_maintenance
from daecore.server.http import builder, middleware
from tests.server._auth_support import ticket_header_bytes

_SECRET = 'run-secret'
_DECLARED = [(b'content-length', b'4')]


def _exchange(app, *, path='/', headers=_DECLARED, body=(b'ab', b'cd'), withheld=False):
    """Drive one POST and return its events in order, then its status."""
    events = []
    parts = list(body)

    async def receive():
        if not parts:
            events.append('waiting')
            await asyncio.Event().wait()
        part = parts.pop(0)
        events.append(part)
        return {'type': 'http.request', 'body': part, 'more_body': bool(parts) or withheld}

    async def send(message):
        events.append(message.get('status', message['type']))

    scope = {
        'type': 'http', 'http_version': '1.1', 'method': 'POST', 'path': path, 'raw_path': path.encode(),
        'query_string': b'', 'headers': headers, 'scheme': 'https', 'server': ('127.0.0.1', 7424),
        'client': ('127.0.0.1', 1234), 'root_path': '',
    }
    asyncio.run(asyncio.wait_for(app(scope, receive, send), 10))
    return events


def _answer_at_once(reads=0):
    async def app(_scope, receive, send):
        for _ in range(reads):
            await receive()
        await send({'type': 'http.response.start', 'status': 401, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'{}'})

    return middleware.ReadBeforeAnswerASGI(app)


@pytest.fixture
def service(monkeypatch):
    """The layers the daemon serves, around a content route that reads its own body."""
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    async def content(request):
        await request.body()
        return PlainTextResponse('served')

    monkeypatch.setattr(server_maintenance, 'maintenance_admission_refusal', lambda: None)
    drain.reset_controller_for_tests()
    attachments.reset_registry_for_tests()
    yield builder.wrap_http_app(Starlette(routes=[Route(protocol.MCP_ROUTE, content, methods=['POST'])]))
    drain.reset_controller_for_tests()
    attachments.reset_registry_for_tests()


@pytest.mark.parametrize('path', [protocol.MCP_ROUTE, '/retrieval', '/attach', '/admin/exit', '/no-such-route'])
def test_a_request_without_a_credential_is_read_before_it_is_refused(service, path):
    assert _exchange(service, path=path) == [b'ab', b'cd', 401, 'http.response.body']


@pytest.mark.parametrize('path', [protocol.MCP_ROUTE, '/retrieval', protocol.ATTACH_ROUTE_ACQUIRE])
def test_a_request_is_read_before_a_stopping_service_refuses_it(service, path):
    registry = attachments.install_registry(attachments.AttachmentRegistry())
    registry.install_attach_token(_SECRET)
    drain.get_controller().request_drain()

    events = _exchange(service, path=path, headers=[*_DECLARED, ticket_header_bytes(registry, _SECRET)])

    assert events[:3] == [b'ab', b'cd', 503]


@pytest.mark.parametrize('reads', [0, 1, 2])
def test_only_the_unread_part_is_read(reads):
    assert _exchange(_answer_at_once(reads)) == [b'ab', b'cd', 401, 'http.response.body']


@pytest.mark.parametrize('headers', [[], [(b'content-length', b'0')]])
def test_a_request_that_declares_no_body_is_answered_without_a_read(headers):
    assert _exchange(_answer_at_once(), headers=headers) == [401, 'http.response.body']


def test_a_chunked_request_is_read_to_its_end():
    events = _exchange(_answer_at_once(), headers=[(b'transfer-encoding', b'chunked')])
    assert events == [b'ab', b'cd', 401, 'http.response.body']


def test_a_withheld_body_cannot_hold_back_the_answer(monkeypatch):
    monkeypatch.setattr(middleware, '_UNREAD_BODY_SECONDS', 0.05)
    events = _exchange(_answer_at_once(), withheld=True)
    assert events == [b'ab', b'cd', 'waiting', 401, 'http.response.body']


def test_an_oversized_body_is_not_read_to_its_end(monkeypatch):
    monkeypatch.setattr(middleware, '_UNREAD_BODY_BYTES', 3)
    events = _exchange(_answer_at_once(), body=(b'ab', b'cd', b'ef'))
    assert events == [b'ab', b'cd', 401, 'http.response.body']


def test_a_client_that_leaves_ends_the_read():
    async def gone():
        return {'type': 'http.disconnect'}

    sent = []

    async def send(message):
        sent.append(message['type'])

    scope = {'type': 'http', 'method': 'POST', 'path': '/', 'headers': _DECLARED}
    asyncio.run(asyncio.wait_for(_answer_at_once()(scope, gone, send), 10))
    assert sent == ['http.response.start', 'http.response.body']
