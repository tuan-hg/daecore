"""GET listen streams are transport plumbing, not demand.

The streamable-HTTP GET is the long-lived server->client stream a host may
hold for its whole session. Counting it as an in-flight request would make
daemon lifetime a property of transport shape (an SSE-holding host keeps the
daemon resident with `keep_running = false`) and would pin `wait_for_drain`
to its force timeout behind a stream that never ends. Content tool calls are
POSTs and get the full admitted span; new GETs are still refused once a
drain begins.

The real wrapped ASGI app is built through `_register_admin_routes_once`
against a stub server module, and driven directly with a minimal ASGI scope.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.daemon.drain import get_controller
from daecore.retrieval.file_ingest import DOCUMENT_WORKERS
from daecore.server import attachments as server_attachments
from daecore.server import maintenance as server_maintenance
from daecore.server.http import builder as server_http
from tests.server._auth_support import ticket_header_bytes


def _build_wrapped_app(monkeypatch, observed: dict):
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    def _observe():
        registry = server_attachments.attachment_registry()
        observed['active_requests'] = (
            registry.snapshot()['active_requests'] if registry else None
        )
        observed['drain_in_flight'] = get_controller().active_request_count
        observed['packing_quiet'] = DOCUMENT_WORKERS.quiet_seconds(0)

    async def _get_stream(_request):
        _observe()
        return PlainTextResponse('stream')

    async def _post_call(request):
        _observe()
        observed['body'] = await request.body()
        return PlainTextResponse('call')

    inner = Starlette(routes=[
        Route('/mcp', _get_stream, methods=['GET']),
        Route('/mcp', _post_call, methods=['POST']),
    ])
    # Keep the maintenance admission probe off the ambient installation.
    monkeypatch.setattr(server_maintenance, 'maintenance_admission_refusal', lambda: None)
    return server_http.wrap_http_app(inner)


def _authenticated_registry(registry: AttachmentRegistry | None = None):
    """Install a registry holding the run secret every driven request presents."""
    installed = install_registry(registry if registry is not None else AttachmentRegistry())
    installed.install_attach_token('token')
    return installed


def _drive(
    app,
    method: str,
    path: str,
    *,
    body: bytes = b'',
    headers: list[tuple[bytes, bytes]] | None = None,
) -> list[dict]:
    async def _run() -> list[dict]:
        messages: list[dict] = []

        async def receive():
            return {'type': 'http.request', 'body': body, 'more_body': False}

        async def send(message):
            messages.append(dict(message))

        scope = {
            'type': 'http',
            'http_version': '1.1',
            'method': method,
            'path': path,
            'raw_path': path.encode(),
            'query_string': b'',
            # Every driven request carries one fresh ticket for the run secret;
            # the gate's own refusal matrix lives in test_auth_gate.py.
            'headers': [
                ticket_header_bytes(server_attachments.attachment_registry(), 'token'),
                *(headers or []),
            ],
            'scheme': 'http',
            'server': ('127.0.0.1', 80),
            'client': ('127.0.0.1', 1234),
            'root_path': '',
        }
        await app(scope, receive, send)
        return messages

    return asyncio.run(_run())


def _status(messages: list[dict]) -> int:
    return next(m['status'] for m in messages if m['type'] == 'http.response.start')


@pytest.fixture(autouse=True)
def _isolated_singletons(monkeypatch):
    from daecore.daemon.attachments import reset_registry_for_tests
    from daecore.daemon.drain import reset_controller_for_tests

    reset_registry_for_tests()
    reset_controller_for_tests()
    yield
    reset_registry_for_tests()
    reset_controller_for_tests()


def test_a_get_stream_holds_neither_lifetime_nor_drain(monkeypatch):
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)

    assert _status(_drive(app, 'GET', '/mcp')) == 200

    assert observed['active_requests'] == 0
    assert observed['drain_in_flight'] == 0


def test_new_sessions_and_completed_calls_restart_the_quiet_period(monkeypatch):
    clock = 1000.0
    registry = _authenticated_registry(AttachmentRegistry(monotonic=lambda: clock))
    observed = {}
    app = _build_wrapped_app(monkeypatch, observed)
    clock += 80
    assert _status(_drive(app, 'GET', '/mcp')) == 200
    assert registry.request_quiet() == (80, False)
    assert observed['packing_quiet'] == 80
    assert _status(_drive(app, 'POST', '/mcp')) == 200
    assert observed['packing_quiet'] == 0
    assert registry.request_quiet() == (0, False)
    clock += 12
    lease = registry.acquire('conversation')
    assert registry.request_quiet() == (0, True)
    clock += 5
    assert DOCUMENT_WORKERS.quiet_seconds(0) == 5
    assert registry.release(lease['attachment_id'])
    assert registry.request_quiet() == (5, False)


def test_a_post_call_holds_the_full_admitted_span(monkeypatch):
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)

    assert _status(_drive(app, 'POST', '/mcp')) == 200

    assert observed['active_requests'] == 1
    assert observed['drain_in_flight'] == 1
    # The span released once the response completed.
    registry = server_attachments.attachment_registry()
    assert registry.snapshot()['active_requests'] == 0
    assert get_controller().active_request_count == 0


def test_lifetime_admission_failure_releases_the_drain_count(monkeypatch):
    class _BrokenRegistry(AttachmentRegistry):
        def begin_request(self) -> None:
            raise RuntimeError('lifetime counter unavailable')

    _authenticated_registry(_BrokenRegistry())
    app = _build_wrapped_app(monkeypatch, {})

    with pytest.raises(RuntimeError, match='lifetime counter unavailable'):
        _drive(app, 'POST', '/mcp')

    assert get_controller().active_request_count == 0


def test_a_new_get_stream_is_refused_once_a_drain_begins(monkeypatch):
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)
    get_controller().request_drain()

    messages = _drive(app, 'GET', '/mcp')

    assert _status(messages) == 503
    assert observed == {}  # never reached the handler


@pytest.mark.parametrize('draining', [False, True])
def test_readiness_long_poll_is_observation_not_demand_or_drain(monkeypatch, draining):
    from tests.server.test_attach_endpoints import _pin_ready

    registry = _authenticated_registry()
    observed: dict = {}
    controller = get_controller()
    accepting = controller.is_accepting_requests

    def observe_admission():
        observed['active_requests'] = registry.snapshot()['active_requests']
        observed['drain_in_flight'] = controller.active_request_count
        return accepting()

    _pin_ready(monkeypatch)
    monkeypatch.setattr(controller, 'is_accepting_requests', observe_admission)
    app = _build_wrapped_app(monkeypatch, {})
    if draining:
        controller.request_drain()
    messages = _drive(
        app, 'POST', '/attach/ready', body=b'{"wait_sec": 55}',
        headers=[(b'content-type', b'application/json')],
    )

    assert _status(messages) == (503 if draining else 200)
    body = json.loads(b''.join(m.get('body', b'') for m in messages))
    if draining:
        assert body['retryable'] is True, 'the attachment handler, not middleware, refused'
    else:
        assert body['readiness']['phase'] == 'ready'
    assert observed == {'active_requests': 0, 'drain_in_flight': 0}
