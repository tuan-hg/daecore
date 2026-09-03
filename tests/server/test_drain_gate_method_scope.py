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
import types

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.daemon.drain import get_controller
from daecore.server import transport
from tests.server._auth_support import ticket_header_bytes


def _build_wrapped_app(monkeypatch, observed: dict):
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    def _observe():
        registry = transport._attachment_registry()
        observed['active_requests'] = (
            registry.snapshot()['active_requests'] if registry else None
        )
        observed['drain_in_flight'] = get_controller().active_request_count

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
    stub = types.SimpleNamespace(
        _admin_routes_registered=False,
        mcp=types.SimpleNamespace(streamable_http_app=lambda *a, **kw: inner),
    )
    monkeypatch.setattr(transport, '_server_mod', lambda: stub)
    # Keep the maintenance admission probe off the ambient installation.
    monkeypatch.setattr(transport, 'maintenance_admission_refusal', lambda: None)
    transport._register_admin_routes_once()
    return stub.mcp.streamable_http_app()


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
                ticket_header_bytes(transport._attachment_registry(), 'token'),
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


def test_a_post_call_holds_the_full_admitted_span(monkeypatch):
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)

    assert _status(_drive(app, 'POST', '/mcp')) == 200

    assert observed['active_requests'] == 1
    assert observed['drain_in_flight'] == 1
    # The span released once the response completed.
    registry = transport._attachment_registry()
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


_ACK_BODY = (
    b'{"jsonrpc":"2.0","id":"daecore-ack-1","method":"daecore/receipt/ack",'
    b'"params":{"token":"t","responseDigest":"d"}}'
)


def test_a_receipt_ack_is_admitted_during_the_settlement_window_only(monkeypatch):
    """While a planned drain's window is open the acknowledgement passes
    both the drain gate and the maintenance refusal, without becoming
    demand or drain work; outside the window it is refused like any POST."""
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)
    monkeypatch.setattr(
        transport, 'maintenance_admission_refusal',
        lambda: {'kind': 'daecore.lifecycle.maintenance', 'retryable': True},
    )
    get_controller().request_drain()
    ack_headers = [
        (b'mcp-method', b'daecore/receipt/ack'),
        (b'mcp-protocol-version', b'2026-07-28'),
        (b'content-type', b'application/json'),
    ]

    monkeypatch.setattr(transport, '_receipt_ack_window_open', lambda: False)
    assert _status(_drive(app, 'POST', '/mcp', body=_ACK_BODY, headers=ack_headers)) == 503
    assert observed == {}

    monkeypatch.setattr(transport, '_receipt_ack_window_open', lambda: True)
    messages = _drive(app, 'POST', '/mcp', body=_ACK_BODY, headers=ack_headers)

    assert _status(messages) == 200
    assert observed['active_requests'] == 0
    assert observed['drain_in_flight'] == 0
    # Another content call is still refused inside the window.
    observed.clear()
    other = [(b'mcp-method', b'tools/call'), (b'content-type', b'application/json')]
    assert _status(_drive(app, 'POST', '/mcp', body=b'{}', headers=other)) == 503
    assert observed == {}


def test_a_legacy_session_ack_is_identified_from_its_body(monkeypatch):
    """No ``Mcp-Method`` header on the handshake era: the gate reads the small
    JSON body, and the application still receives that body intact."""
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)
    get_controller().request_drain()
    monkeypatch.setattr(transport, '_receipt_ack_window_open', lambda: True)
    headers = [(b'content-type', b'application/json'), (b'mcp-session-id', b's1')]

    messages = _drive(app, 'POST', '/mcp', body=_ACK_BODY, headers=headers)

    assert _status(messages) == 200
    assert observed['body'] == _ACK_BODY
    observed.clear()
    other = b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{}}'
    assert _status(_drive(app, 'POST', '/mcp', body=other, headers=headers)) == 503
    assert observed == {}


def test_a_claimed_ack_header_over_a_tool_call_body_stays_behind_the_gate(monkeypatch):
    """The header is caller-supplied and the legacy session path never
    cross-checks it, so admission is decided by the body's own method."""
    _authenticated_registry()
    observed: dict = {}
    app = _build_wrapped_app(monkeypatch, observed)
    get_controller().request_drain()
    monkeypatch.setattr(transport, '_receipt_ack_window_open', lambda: True)
    claimed = [
        (b'mcp-method', b'daecore/receipt/ack'),
        (b'mcp-session-id', b's1'),
        (b'content-type', b'application/json'),
    ]
    tool_call = b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{}}'

    assert _status(_drive(app, 'POST', '/mcp', body=tool_call, headers=claimed)) == 503
    assert observed == {}


def test_readiness_long_poll_is_observation_not_demand_or_drain(monkeypatch):
    registry = _authenticated_registry()
    observed: dict = {}

    def _ready(_wait_sec):
        observed['active_requests'] = registry.snapshot()['active_requests']
        observed['drain_in_flight'] = get_controller().active_request_count
        return {'phase': 'ready', 'posture': 'model-free'}

    monkeypatch.setattr(transport, '_attach_ready_wait', _ready)
    app = _build_wrapped_app(monkeypatch, {})
    get_controller().request_drain()
    messages = _drive(
        app,
        'POST',
        '/attach/ready',
        body=b'{"wait_sec": 55}',
        headers=[(b'content-type', b'application/json')],
    )

    assert _status(messages) == 200
    assert observed == {'active_requests': 0, 'drain_in_flight': 0}
