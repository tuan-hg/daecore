"""Authenticated retrieval route and full-response demand-span tests."""
from __future__ import annotations

import asyncio
import json
import types

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.server import transport

_TOKEN = 'retrieval-route-token'


def _build_app(monkeypatch):
    from starlette.applications import Starlette

    inner = Starlette()
    stub = types.SimpleNamespace(
        _admin_routes_registered=False,
        mcp=types.SimpleNamespace(streamable_http_app=lambda *a, **kw: inner),
    )
    monkeypatch.setattr(transport, '_server_mod', lambda: stub)
    monkeypatch.setattr(transport, 'maintenance_admission_refusal', lambda: None)
    transport._register_admin_routes_once()
    return stub.mcp.streamable_http_app()


def _drive(
    app,
    payload,
    *,
    token=_TOKEN,
    raw_body: bytes | None = None,
    declared_length: int | None = -1,
):
    body = json.dumps(payload).encode('utf-8') if raw_body is None else raw_body
    headers = [(b'content-type', b'application/json')]
    if declared_length is not None:
        length = len(body) if declared_length == -1 else declared_length
        headers.append((b'content-length', str(length).encode()))
    if token is not None:
        from tests.server._auth_support import ticket_header_bytes

        headers.append(ticket_header_bytes(transport._attachment_registry(), token))

    async def run():
        messages = []
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))

        scope = {
            'type': 'http',
            'http_version': '1.1',
            'method': 'POST',
            'path': '/retrieval',
            'raw_path': b'/retrieval',
            'query_string': b'',
            'headers': headers,
            'scheme': 'http',
            'server': ('127.0.0.1', 7424),
            'client': ('127.0.0.1', 1234),
            'root_path': '',
        }
        await app(scope, receive, send)
        return messages

    messages = asyncio.run(run())
    status = next(
        message['status']
        for message in messages
        if message['type'] == 'http.response.start'
    )
    raw = b''.join(
        message.get('body', b'')
        for message in messages
        if message['type'] == 'http.response.body'
    )
    return status, json.loads(raw)


@pytest.fixture(autouse=True)
def _isolated_daemon_state():
    from daecore.daemon.attachments import reset_registry_for_tests
    from daecore.daemon.drain import reset_controller_for_tests

    reset_registry_for_tests()
    reset_controller_for_tests()
    yield
    reset_registry_for_tests()
    reset_controller_for_tests()


@pytest.fixture
def registry():
    installed = install_registry(AttachmentRegistry())
    installed.install_attach_token(_TOKEN)
    return installed


def test_route_runs_one_typed_request_inside_the_public_request_span(
    tmp_path,
    monkeypatch,
    registry,
) -> None:
    from daecore.server.search import service

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    observed = []

    def execute(parsed):
        observed.append(registry.snapshot()['active_requests'])
        response = RetrievalResponse.success_search(
            parsed,
            items=[], pending=[],
            selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                       'depth': 0, 'calibration_id': None, 'estimated_precision': None},
            ranking={
                'pipeline': 'hybrid_rerank',
                'fusion': 'rrf',
                'embedder': 'embedder',
                'reranker': 'reranker',
                'reranker_state': 'not_run_no_candidates',
                'generation': 1,
                'index_signature': 'a' * 16,
                'memory_pipeline': None,
                'identity': 'f' * 64,
            },
            channels={
                'corpus': {
                    'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
                },
                'memory': {
                    'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
                },
            },
        )
        return service.RetrievalExecution(request=parsed, response=response)

    monkeypatch.setattr(service, 'execute_retrieval', execute)
    app = _build_app(monkeypatch)

    status, payload = _drive(app, request.to_payload())

    assert status == 200
    assert payload['ok'] is True
    assert observed == [1]
    assert registry.snapshot()['active_requests'] == 0


def test_route_refuses_missing_attachment_identity(tmp_path, monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)
    request = RetrievalRequest.search('query', cwd=str(tmp_path))

    status, payload = _drive(app, request.to_payload(), token=None)

    # The authentication gate answers before the route: no span opened and
    # the refusal is the transport's typed envelope, not a retrieval failure.
    from daecore.relay import UNAUTHENTICATED_KIND

    assert status == 401
    assert payload == {'error': 'authentication required', 'kind': UNAUTHENTICATED_KIND}
    assert registry.snapshot()['active_requests'] == 0


def test_route_returns_a_versioned_usage_refusal(monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)

    status, payload = _drive(app, {'schema_version': 999, 'mode': 'search'})

    assert status == 400
    assert payload['schema_version'] == 3
    assert payload['ok'] is False
    assert payload['code'] == 'invalid_request'


@pytest.mark.parametrize(
    'exc, code, status_code',
    [
        ('identity', 'invalid_reference', 400),
        ('continuation', 'invalid_continuation', 400),
        ('stale', 'stale_reference', 404),
    ],
)
def test_search_errors_keep_the_search_response_mode(
    tmp_path,
    monkeypatch,
    registry,
    exc,
    code,
    status_code,
) -> None:
    from daecore.evidence_identity import MalformedEvidenceReference
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.server.search import service

    error = {
        'identity': MalformedEvidenceReference('bad reference'),
        'continuation': InvalidContinuation('bad cursor'),
        'stale': StaleEvidenceReference('stale reference'),
    }[exc]
    monkeypatch.setattr(
        service,
        'execute_retrieval',
        lambda _request: (_ for _ in ()).throw(error),
    )
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload(),
    )

    assert status == status_code
    assert payload['mode'] == 'search'
    assert payload['code'] == code


def test_route_rejects_an_oversize_declared_body_before_execution(
    tmp_path,
    monkeypatch,
    registry,
) -> None:
    from daecore.server.search import service

    monkeypatch.setattr(
        service,
        'execute_retrieval',
        lambda _request: pytest.fail('oversize input must not execute'),
    )
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload(),
        declared_length=65_537,
    )

    assert status == 413
    assert payload['code'] == 'request_too_large'


def test_route_stream_limit_holds_without_a_content_length(monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        None,
        raw_body=b'x' * 65_537,
        declared_length=None,
    )

    assert status == 413
    assert payload['code'] == 'request_too_large'
