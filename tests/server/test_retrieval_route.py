"""Authenticated retrieval route and full-response demand-span tests."""
from __future__ import annotations

import asyncio
import json

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.server import attachments as server_attachments
from daecore.server import maintenance as server_maintenance
from daecore.server.http import builder as server_http

_TOKEN = 'retrieval-route-token'


def _build_app(monkeypatch):
    from starlette.applications import Starlette

    inner = Starlette()
    monkeypatch.setattr(server_maintenance, 'maintenance_admission_refusal', lambda: None)
    return server_http.wrap_http_app(inner)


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

        headers.append(ticket_header_bytes(server_attachments._attachment_registry(), token))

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


@pytest.fixture
def registry():
    installed = install_registry(AttachmentRegistry())
    installed.install_attach_token(_TOKEN)
    return installed


def test_http_retrieval_refuses_an_active_integrity_breach(monkeypatch, registry):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home
    from daecore.server.lifecycle import get_context
    from daecore.server.reads import service

    get_context().config()
    BreachWatcher(home()).record_page_integrity_failure('storage_breach_detected')
    executed = []

    def execute(parsed):
        executed.append(parsed.mode)
        return service.RetrievalExecution(
            request=parsed, response=RetrievalResponse.failure(parsed, mode=parsed.mode, error='read executed', code='test_read'),
        )

    monkeypatch.setattr(service, 'execute_retrieval', execute)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query').to_payload())
    assert executed == [], 'the HTTP content path bypassed the integrity gate'
    assert status == 503
    assert payload['code'] == 'breach_active'
    assert 'doctor --deep' in payload['error']


@pytest.mark.parametrize('mode', ['search', 'inspect'])
def test_http_readiness_gate_precedes_model_work_and_allows_inspection(monkeypatch, registry, mode):
    import threading

    from daecore.inference import profile as execution_profile
    from daecore.inference.model import registry as model_registry
    from daecore.memory import write_classifier
    from daecore.server.lifecycle import get_context
    from daecore.server.reads import service
    from tests._helpers.evidence_ids import mem_ref

    serving = get_context()
    serving.config()
    entered, release = threading.Event(), threading.Event()
    executed = []

    def warm():
        entered.set()
        assert release.wait(5)

    def execute(parsed):
        executed.append(parsed.mode)
        return service.RetrievalExecution(
            request=parsed, response=RetrievalResponse.failure(parsed, mode=parsed.mode, error='read executed', code='test_read'),
        )

    monkeypatch.setattr(execution_profile, 'active_profile', lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(write_classifier, 'warm_write_classifier', lambda: None)
    monkeypatch.setattr(serving, 'warm', warm)
    monkeypatch.setattr(
        serving, 'cold_component', lambda: None if release.is_set() else 'recall-path',
    )
    monkeypatch.setattr(service, 'execute_retrieval', execute)
    serving.readiness.begin()
    try:
        assert entered.wait(5)
        request = RetrievalRequest.search('query') if mode == 'search' else RetrievalRequest.inspect(mem_ref('example'))
        status, payload = _drive(_build_app(monkeypatch), request.to_payload())
        if mode == 'search':
            assert executed == [], 'the HTTP search ran before model warm-up finished'
            assert status == 503 and payload['code'] == 'models_warming'
            assert payload['retryable'] is True
        else:
            assert status == 200, payload
            assert executed == ['inspect']
    finally:
        release.set()


def test_route_runs_one_typed_request_inside_the_public_request_span(
    tmp_path,
    monkeypatch,
    registry,
) -> None:
    from daecore.server.reads import service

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
    from daecore.relay_support.protocol import UNAUTHENTICATED_KIND

    assert status == 401
    assert payload == {'error': 'authentication required', 'kind': UNAUTHENTICATED_KIND}
    assert registry.snapshot()['active_requests'] == 0


def test_route_returns_a_versioned_usage_refusal(monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)

    status, payload = _drive(app, {'schema_version': 999, 'mode': 'search'})

    assert status == 400
    assert payload['schema_version'] == 5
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
    from daecore.server.reads import service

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
    from daecore.server.reads import service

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


def test_inspection_access_failure_is_retryable_over_http(monkeypatch, registry):
    from daecore.server.reads import service
    from tests._helpers.evidence_ids import corp_ref

    def unavailable(_request):
        raise service.InspectionUnavailable('workspace access could not be read; retry shortly')

    monkeypatch.setattr(service, 'execute_retrieval', unavailable)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.inspect(corp_ref('access')).to_payload())
    assert status == 503
    assert payload['ok'] is False and payload['mode'] == 'inspect'
    assert payload['code'] == 'inspection_unavailable' and payload['retryable'] is True
