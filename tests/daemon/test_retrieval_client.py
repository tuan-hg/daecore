from __future__ import annotations

import io
import json
from contextlib import contextmanager
from dataclasses import replace
from urllib.error import HTTPError

import pytest

from daecore.daemon import retrieval_client
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from tests._helpers.memory_revisions import ABSENT_REVISION


def _response(request: RetrievalRequest) -> RetrievalResponse:
    return RetrievalResponse.success_search(
        request,
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': 1, 'calibration_id': None, 'estimated_precision': None},
        items=[{
            'reference': 'corp_' + 'a' * 64,
            'memory_revision': None,
            'kind': 'corpus',
            'channel': 'corpus',
            'rank': 1,
            'score': 0.8,
            'score_kind': 'reranker',
            'excerpt': 'evidence',
            'source': 'docs',
            'source_path': 'guide.md',
            'section_path': None,
            'origin': None,
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 8, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
            'created_at': None,
        }],
        ranking={
            'pipeline': 'hybrid_rerank',
            'fusion': 'rrf',
            'embedder': 'embedder',
            'reranker': 'reranker',
            'reranker_state': 'served',
            'generation': 1,
            'index_signature': 'a' * 16,
            'memory_pipeline': None,
            'identity': 'f' * 64,
        },
        channels={
            'corpus': {
                'attempted': True, 'delivered': 1, 'degraded': False, 'reason': None,
            },
            'memory': {
                'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
            },
        },
    )


@pytest.fixture
def wire_response(monkeypatch, tmp_path):
    """Read a scratch identity, then decode HTTP bytes and settle its lease."""
    from daecore.daemon import pidfile, trust
    from daecore.relay_support import identity

    endpoint = ('https://127.0.0.1:12346/mcp', '127.0.0.1', 12346, False)
    path = tmp_path / 'daemon.pid'
    pidfile.write_pidfile(path, dict(
        schema=pidfile.PIDFILE_SCHEMA, state='running', pid=123, host=endpoint[1], port=endpoint[2],
        version='0.2.0', runtime_fingerprint='test-runtime', started_at=1.0,
        attach_token='test-token', tls_certificate='fixture-certificate',
    ))
    monkeypatch.setattr(trust, 'pidfile_path', lambda: path)
    monkeypatch.setattr(trust, 'daemon_health', lambda *a, **kw: {
        'pid': 123, 'version': '0.2.0', 'drain': {},
    })
    monkeypatch.setattr(retrieval_client, 'ensure_daemon_for_demand', lambda **kw: endpoint)
    monkeypatch.setattr(identity, 'credential_header_detail', lambda *a, **kw: ({'X-Test': 'ticket'}, ''))

    def supply(raw, *, status=200, calls=None):
        paths = []

        def open_response(request, **_kwargs):
            route = request.full_url.removeprefix('https://127.0.0.1:12346')
            paths.append(route)
            if calls is not None:
                calls.append(json.loads(request.data))
            body = {'/attach': b'{"attachment_id":"lease"}',
                    '/retrieval': raw, '/attach/release': b'{"released":true}'}[route]
            response = io.BytesIO(body)
            response.status = status if route == '/retrieval' else 200
            return response

        monkeypatch.setattr(retrieval_client, 'urlopen', open_response)
        return paths

    return supply


def test_search_delivers_ten_whole_memories_even_when_json_escaping_exceeds_eight_mib(wire_response):
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
    from daecore.memory.records.schema import validate_memory_content

    request = RetrievalRequest.search('query')
    payload = _response(request).to_payload()
    template = payload['items'][0]
    texts = [str(index) + '\x00' * (MAX_MEMORY_CONTENT_BYTES - 1) for index in range(10)]
    for text in texts:
        validate_memory_content(text)
    payload['items'] = [
        {**template, 'reference': f'mem_{index:064x}', 'memory_revision': ABSENT_REVISION,
         'kind': 'owned_memory', 'channel': 'memory',
         'rank': index + 1, 'excerpt': text, 'original_length': len(text)}
        for index, text in enumerate(texts)
    ]
    payload['selection']['depth'] = 10
    payload['channels']['corpus']['delivered'] = 0
    payload['channels']['memory']['delivered'] = 10
    # Confirm this is an admitted response, not just a large arbitrary JSON object.
    expected = RetrievalResponse.from_payload(payload)
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    assert 8 * 1024 * 1024 < len(raw) < 16 * 1024 * 1024
    paths = wire_response(raw)

    result = retrieval_client.execute_daemon_retrieval(request)

    assert result == expected
    assert [item['excerpt'] for item in result.items] == texts
    assert paths == ['/attach', '/retrieval', '/attach/release']


@pytest.mark.parametrize('mode, limit', [('search', 16 * 1024 * 1024), ('inspect', 8 * 1024 * 1024)])
def test_oversized_response_is_refused_and_releases_lease(wire_response, mode, limit):
    request = (RetrievalRequest.search('query') if mode == 'search'
               else RetrievalRequest.inspect('mem_' + 'a' * 64))
    paths = wire_response(b' ' * (limit + 1))

    with pytest.raises(retrieval_client.DaemonRetrievalError) as raised:
        retrieval_client.execute_daemon_retrieval(request)

    assert raised.value.code == 'response_too_large'
    assert raised.value.retryable is False
    assert paths == ['/attach', '/retrieval', '/attach/release']


def test_one_shot_search_acquires_and_releases_one_operation_lease(tmp_path, wire_response):
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    calls = []
    paths = wire_response(json.dumps(_response(request).to_payload()).encode(), calls=calls)
    result = retrieval_client.execute_daemon_retrieval(request)
    assert result == _response(request)
    assert paths == ['/attach', '/retrieval', '/attach/release']
    assert calls == [{'kind': 'operation'}, request.to_payload(), {'attachment_id': 'lease'}]


@pytest.mark.parametrize('seen_in', ['daemon draining', 'daemon shutting down', 'record'])
def test_a_search_that_meets_a_stopping_daemon_is_answered_by_the_next_one(tmp_path, wire_response, monkeypatch, seen_in):
    from daecore.daemon import pidfile, trust

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    paths = wire_response(json.dumps(_response(request).to_payload()).encode())
    answer, ensure = retrieval_client.urlopen, retrieval_client.ensure_daemon_for_demand
    running = pidfile.read_pidfile(trust.pidfile_path())
    reads = iter([replace(running, state='draining')] if seen_in == 'record' else [])
    monkeypatch.setattr(pidfile, 'read_pidfile', lambda *_a: next(reads, running))
    refusals = iter([seen_in] if seen_in != 'record' else [])
    prepared, events = [], []

    def open_response(http_request, **options):
        if http_request.full_url.endswith('/attach') and (refusal := next(refusals, None)):
            raise HTTPError(http_request.full_url, 503, 'draining', {}, io.BytesIO(json.dumps({'error': refusal}).encode()))
        return answer(http_request, **options)

    monkeypatch.setattr(retrieval_client, 'urlopen', open_response)
    monkeypatch.setattr(retrieval_client, 'ensure_daemon_for_demand',
                        lambda **options: prepared.append(options) or ensure(**options))
    result = retrieval_client.execute_daemon_retrieval(request, ready=lambda: events.append('ready'))
    assert result == _response(request)
    assert len(prepared) == 2 and events == ['ready']
    assert paths == ['/attach', '/retrieval', '/attach/release']


@pytest.mark.parametrize(('status', 'error', 'codes', 'asked_again'), [
    # The budget can also end inside a request, which then reports its own deadline.
    (503, 'daemon draining', {'daemon_unavailable', 'deadline_exceeded'}, True),
    (503, 'operation refused', {'attachment_refused'}, False),
    (400, 'daemon draining', {'attachment_refused'}, False),
])
def test_only_a_stopping_daemon_is_asked_again_and_never_past_the_budget(
        tmp_path, wire_response, monkeypatch, status, error, codes, asked_again):
    wire_response(b'')
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '0.5')
    monkeypatch.setattr(retrieval_client, '_STOPPING_RETRY_SECONDS', 0.01)
    asked = []

    def refuse(http_request, **_options):
        asked.append(http_request.full_url)
        raise HTTPError(http_request.full_url, status, 'refused', {}, io.BytesIO(json.dumps({'error': error}).encode()))

    monkeypatch.setattr(retrieval_client, 'urlopen', refuse)
    with pytest.raises(retrieval_client.DaemonRetrievalError) as raised:
        retrieval_client.execute_daemon_retrieval(RetrievalRequest.search('query', cwd=str(tmp_path)))
    assert raised.value.code in codes and raised.value.retryable
    assert (len(asked) > 1) is asked_again


def test_explicit_daemon_url_refuses_before_reading_attachment_credentials(
    tmp_path,
    monkeypatch,
) -> None:

    from daecore.daemon import pidfile

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    monkeypatch.setattr(
        retrieval_client,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('https://example.test/mcp', 'example.test', 443, True),
    )
    monkeypatch.setattr(
        pidfile,
        'read_pidfile',
        lambda *_args: pytest.fail('credentials must not be read'),
    )

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='local authenticated Daecore service',
    ):
        retrieval_client.execute_daemon_retrieval(request)


def test_deadline_expires_before_daemon_start(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '0')
    monkeypatch.setattr(
        retrieval_client,
        'ensure_daemon_for_demand',
        lambda **_kwargs: pytest.fail('spawn must not start after the deadline'),
    )
    request = RetrievalRequest.search('query', cwd=str(tmp_path))

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='Daecore preparation timed out before the search could start',
    ):
        retrieval_client.execute_daemon_retrieval(request)


def test_incompatible_daemon_response_still_releases_the_lease(tmp_path, wire_response):
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    paths = wire_response(b'{"not":"the contract"}')
    with pytest.raises(retrieval_client.DaemonRetrievalError, match='incompatible search response'):
        retrieval_client.execute_daemon_retrieval(request)
    assert paths == ['/attach', '/retrieval', '/attach/release']


def test_retrieval_error_survives_generator_context_unwinding(wire_response):
    request = RetrievalRequest.search('query')
    paths = wire_response(b'{"not":"the contract"}')
    observed = []

    @contextmanager
    def boundary():
        try:
            yield
        except retrieval_client.DaemonRetrievalError as exc:
            observed.append(exc)
            raise

    with pytest.raises(retrieval_client.DaemonRetrievalError) as raised, boundary():
        retrieval_client.execute_daemon_retrieval(request)

    assert observed == [raised.value]
    assert raised.value.__traceback__ is not None
    assert raised.value.code == 'invalid_response'
    assert raised.value.retryable is False
    assert str(raised.value) == raised.value.message
    assert 'incompatible search response' in str(raised.value)
    assert paths == ['/attach', '/retrieval', '/attach/release']


def test_http_status_cannot_contradict_a_success_envelope(tmp_path, wire_response):
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    paths = wire_response(json.dumps(_response(request).to_payload()).encode(), status=503)
    with pytest.raises(retrieval_client.DaemonRetrievalError, match='status contradicted'):
        retrieval_client.execute_daemon_retrieval(request)
    assert paths == ['/attach', '/retrieval', '/attach/release']


def test_response_for_another_request_is_rejected_and_releases_the_lease(tmp_path, wire_response):
    request = RetrievalRequest.search('expected query', cwd=str(tmp_path))
    other = RetrievalRequest.search('different query', cwd=str(tmp_path))
    paths = wire_response(json.dumps(_response(other).to_payload()).encode())
    with pytest.raises(retrieval_client.DaemonRetrievalError, match='belongs to another request'):
        retrieval_client.execute_daemon_retrieval(request)
    assert paths == ['/attach', '/retrieval', '/attach/release']


def test_pre_execution_failure_need_not_echo_the_request(tmp_path, wire_response):
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    refusal = RetrievalResponse.failure(
        None, mode='search', error='retrieval authentication failed', code='authentication_failed',
    )
    paths = wire_response(json.dumps(refusal.to_payload()).encode(), status=403)
    assert retrieval_client.execute_daemon_retrieval(request) == refusal
    assert paths == ['/attach', '/retrieval', '/attach/release']


@pytest.fixture
def clock_wire(monkeypatch):
    """Advance a fake clock at the actual health, challenge and HTTP boundaries."""
    from types import SimpleNamespace

    from daecore.daemon import pidfile, trust
    from daecore.relay_support import protocol

    clock = [0.0]
    calls = []
    monkeypatch.setattr(retrieval_client, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '30')
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30)
    record = SimpleNamespace(kind='current', state='running', complete_current_identity=True,
                             pid=123, fields={'host': '127.0.0.1', 'port': 12346,
                                              'attach_token': 'test-token'})
    monkeypatch.setattr(pidfile, 'read_pidfile', lambda _path: record)

    def health(*_args, **kwargs):
        calls.append(('health', kwargs['timeout']))
        clock[0] += 1
        return {'pid': 123, 'version': '0.2.0', 'drain': {}}

    monkeypatch.setattr(trust, 'daemon_health', health)

    def supply(request, *, preparation=8, outcome='success', cleanup_failure=None):
        routes = iter(('/attach', '/retrieval', '/attach/release'))

        def ensure(**kwargs):
            calls.append(('start', kwargs['budget_sec']))
            clock[0] += preparation - 2
            return ('https://127.0.0.1:12346/mcp', '127.0.0.1', 12346, False)

        def credential(*_args, **kwargs):
            route = next(routes)
            calls.append((route + ':challenge', kwargs['timeout']))
            clock[0] += {'/attach': .5, '/retrieval': 1, '/attach/release': .25}[route]
            return {'X-Test': 'ticket'}

        def open_response(http_request, *, timeout):
            from urllib.error import HTTPError, URLError

            route = http_request.full_url.removeprefix('https://127.0.0.1:12346')
            calls.append((route, timeout))
            if route == '/attach':
                clock[0] += .5
                raw = b'{"attachment_id":"lease"}'
            elif route == '/attach/release':
                clock[0] += .25
                if cleanup_failure == 'unexpected':
                    raise RuntimeError('cleanup failed')
                if cleanup_failure == 'transport':
                    raise URLError('cleanup unavailable')
                raw = b'{"released":true}'
            else:
                clock[0] += 24 if outcome != 'transport_timeout' else timeout
                calls.append(('response_at', clock[0]))
                if outcome == 'transport_timeout':
                    raise URLError(TimeoutError('socket expired'))
                if outcome == 'malformed':
                    raw = b'{'
                elif outcome == 'daemon_timeout':
                    failure = RetrievalResponse.failure(
                        request, mode=request.mode, code='deadline_exceeded', retryable=True,
                        error='Retrieval timed out after 30 seconds. Retry once; if it repeats, run `daecore doctor`.',
                    )
                    raise HTTPError(http_request.full_url, 503, 'busy', {},
                                    io.BytesIO(json.dumps(failure.to_payload()).encode()))
                else:
                    raw = json.dumps(_response(request).to_payload()).encode()
            response = io.BytesIO(raw)
            response.status = 200
            return response

        monkeypatch.setattr(retrieval_client, 'ensure_daemon_for_demand', ensure)
        monkeypatch.setattr(retrieval_client, 'credential_header', credential)
        monkeypatch.setattr(retrieval_client, 'urlopen', open_response)
        return calls, clock

    return supply


@pytest.mark.parametrize('preparation', [8, 29])
def test_preparation_does_not_consume_the_response_allowance(clock_wire, preparation):
    from daecore.relay_support import protocol

    request = RetrievalRequest.search('query')
    calls, clock = clock_wire(request, preparation=preparation)

    assert retrieval_client.execute_daemon_retrieval(request) == _response(request)
    assert calls == [
        ('start', 30), ('health', 2), ('/attach:challenge', min(2, 31 - preparation)),
        ('/attach', 30.5 - preparation), ('/retrieval:challenge', 2),
        ('/retrieval', protocol.TOOL_RESPONSE_TIMEOUT_SEC - 1),
        ('response_at', preparation + 25), ('/attach/release:challenge', 2),
        ('/attach/release', 1.75),
    ]
    assert protocol.TOOL_RESPONSE_TIMEOUT_SEC == protocol.TOOL_TIMEOUT_SEC + 15 == 45
    assert clock[0] == preparation + 25.5


@pytest.mark.parametrize('outcome', ['success', 'daemon_timeout', 'malformed', 'transport_timeout'])
@pytest.mark.parametrize('cleanup_failure', [None, 'transport', 'unexpected'])
def test_search_keeps_its_outcome_and_always_gets_fresh_cleanup(clock_wire, outcome, cleanup_failure):
    request = RetrievalRequest.search('query')
    calls, _ = clock_wire(request, outcome=outcome, cleanup_failure=cleanup_failure)
    if outcome == 'success':
        assert retrieval_client.execute_daemon_retrieval(request) == _response(request)
    elif outcome == 'daemon_timeout':
        result = retrieval_client.execute_daemon_retrieval(request)
        assert not result.ok and result.code == 'deadline_exceeded' and result.retryable
        assert result.request == request.to_payload()
        assert result.error == 'Retrieval timed out after 30 seconds. Retry once; if it repeats, run `daecore doctor`.'
    else:
        with pytest.raises(retrieval_client.DaemonRetrievalError) as raised:
            retrieval_client.execute_daemon_retrieval(request)
        assert raised.value.code == ('invalid_response' if outcome == 'malformed' else 'deadline_exceeded')
        if outcome == 'transport_timeout':
            assert str(raised.value) == (
                'Daecore did not answer before the response deadline; the request may still be running.'
            )
            assert raised.value.retryable
    assert calls[-2:] == [('/attach/release:challenge', 2), ('/attach/release', 1.75)]


@pytest.mark.parametrize('trusted_after_recovery', [True, False])
def test_completed_recovery_cannot_restart_an_expired_preparation_budget(monkeypatch, trusted_after_recovery):
    from types import SimpleNamespace

    from daecore.daemon import automatic_recovery, pidfile, spawning, trust

    clock = [0.0]
    recovered = []
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '30')
    monkeypatch.setattr(retrieval_client, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(trust, 'resolve_endpoint',
                        lambda: ('https://127.0.0.1:12346/mcp', '127.0.0.1', 12346, False))
    monkeypatch.setattr(trust, 'daemon_trusted',
                        lambda *a, **kw: bool(recovered) and trusted_after_recovery)

    def recover():
        clock[0] += 35
        recovered.append('finished')

    monkeypatch.setattr(automatic_recovery, 'attempt_automatic_maintenance_recovery', recover)
    monkeypatch.setattr(pidfile, 'read_pidfile', lambda *_: pytest.fail('preparation already expired'))
    monkeypatch.setattr(spawning, 'spawn_and_wait', lambda *a, **kw: pytest.fail('no new spawn'))
    with pytest.raises(retrieval_client.DaemonRetrievalError, match='preparation timed out') as raised:
        retrieval_client.execute_daemon_retrieval(RetrievalRequest.search('query'))
    assert raised.value.code == 'deadline_exceeded'
    assert recovered == ['finished']


@pytest.fixture
def lease_wire(wire_response, monkeypatch):
    """Answer each lease request from a script, then keep renewing; ``reached`` fires when the script runs out."""
    import threading

    from daecore.daemon import trust

    monkeypatch.setattr(trust, 'resolve_endpoint',
                        lambda: ('https://127.0.0.1:12346/mcp', '127.0.0.1', 12346, False))
    reached = threading.Event()
    calls = []

    def supply(*script):
        answers = iter(script)

        def open_response(request, **_kwargs):
            route = request.full_url.removeprefix('https://127.0.0.1:12346')
            calls.append((route, json.loads(request.data)))
            if route == '/attach/release':
                status, body = 200, {'released': True}
            else:
                status, body = next(answers, (200, {'attachment_id': 'later', 'expires_in_sec': 0.03}))
                if len(calls) >= len(script):
                    reached.set()
            if isinstance(body, Exception):
                raise body
            response = io.BytesIO(json.dumps(body).encode())
            response.status = status
            return response

        monkeypatch.setattr(retrieval_client, 'urlopen', open_response)
        return calls, reached

    monkeypatch.setattr(retrieval_client, '_HOLD_RETRY_SECONDS', 0.01)
    return supply


def _lease(name):
    return 200, {'attachment_id': name, 'expires_in_sec': 0.03}


@pytest.mark.parametrize('loss', [(404, {'error': 'unknown or expired attachment'}), (0, OSError('connection reset'))])
def test_a_hold_renews_its_lease_and_takes_a_new_one_when_it_is_lost(lease_wire, loss):
    calls, reached = lease_wire(_lease('first'), _lease('first'), loss, _lease('second'), _lease('second'))
    with pytest.raises(KeyboardInterrupt), retrieval_client.hold_running_daemon():
        assert reached.wait(10)
        raise KeyboardInterrupt
    assert calls[:5] == [
        ('/attach', {'kind': 'operation'}), ('/attach/renew', {'attachment_id': 'first'}),
        ('/attach/renew', {'attachment_id': 'first'}), ('/attach', {'kind': 'operation'}),
        ('/attach/renew', {'attachment_id': 'second'}),
    ]
    assert calls[-1] == ('/attach/release', {'attachment_id': 'second'})
    assert [route for route, _payload in calls].count('/attach/release') == 1


def test_a_refused_hold_never_stops_its_caller_and_is_tried_again(lease_wire):
    refusal = (503, {'error': 'daemon shutting down', 'retryable': True})
    calls, reached = lease_wire(refusal, _lease('granted'))
    with retrieval_client.hold_running_daemon():
        assert reached.wait(10)
    assert [route for route, _payload in calls[:2]] == ['/attach', '/attach']
    assert calls[-1] == ('/attach/release', {'attachment_id': 'granted'})


@pytest.mark.parametrize('explicit', [False, True])
def test_a_hold_never_starts_a_daemon_or_attaches_to_one_the_user_named(monkeypatch, tmp_path, explicit):
    from daecore.daemon import pidfile, spawning, trust

    monkeypatch.setattr(trust, 'resolve_endpoint',
                        lambda: ('https://example.test/mcp', 'example.test', 443, explicit))
    monkeypatch.setattr(trust, 'pidfile_path', lambda: tmp_path / 'daemon.pid')
    monkeypatch.setattr(spawning, 'spawn_and_wait', lambda *a, **kw: pytest.fail('a hold started a daemon'))
    monkeypatch.setattr(retrieval_client, 'urlopen', lambda *a, **kw: pytest.fail('a hold sent a request'))
    if explicit:
        monkeypatch.setattr(pidfile, 'read_pidfile', lambda *_a: pytest.fail('credentials must not be read'))
    with retrieval_client.hold_running_daemon():
        pass
