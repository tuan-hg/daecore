from __future__ import annotations

import pytest

from daecore.daemon import retrieval_client
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse


def _response(request: RetrievalRequest) -> RetrievalResponse:
    return RetrievalResponse.success_search(
        request,
        pending=[],
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': 1, 'calibration_id': None, 'estimated_precision': None},
        items=[{
            'reference': 'corp_' + 'a' * 64,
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
            'lifecycle': None,
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'pending_projection': False,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 8, 'truncated': False, 'corroboration_count': None,
            'created_at': None, 'revised_at': None,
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


def test_one_shot_search_acquires_and_releases_one_operation_lease(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda _host, _port, **_kwargs: ('127.0.0.1', 7424, 'token'),
    )
    calls = []

    def post(url, token, payload, **_kwargs):
        calls.append((url, token, payload))
        if url.endswith('/attach'):
            return 200, {'attachment_id': 'lease'}
        if url.endswith('/retrieval'):
            return 200, _response(request).to_payload()
        assert url.endswith('/attach/release')
        return 200, {'released': True}

    monkeypatch.setattr(retrieval_client, '_post_json', post)

    result = retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)

    assert result == _response(request)
    assert [call[2] for call in calls] == [
        {'kind': 'operation'},
        request.to_payload(),
        {'attachment_id': 'lease'},
    ]


def test_explicit_daemon_url_refuses_before_reading_attachment_credentials(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('https://example.test/mcp', 'example.test', 443, True),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda *_args: pytest.fail('credentials must not be read'),
    )

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='local authenticated daemon',
    ):
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)


def test_deadline_expires_before_daemon_start(monkeypatch, tmp_path) -> None:
    from daecore.daemon import process_control as control

    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: pytest.fail('spawn must not start after the deadline'),
    )
    request = RetrievalRequest.search('query', cwd=str(tmp_path))

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='deadline expired',
    ):
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=0)


def test_incompatible_daemon_response_still_releases_the_lease(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda _host, _port, **_kwargs: ('127.0.0.1', 7424, 'token'),
    )
    paths = []

    def post(url, _token, _payload, **_kwargs):
        paths.append(url.rsplit('/', 1)[-1])
        if url.endswith('/attach'):
            return 200, {'attachment_id': 'lease'}
        if url.endswith('/retrieval'):
            return 200, {'not': 'the contract'}
        return 200, {'released': True}

    monkeypatch.setattr(retrieval_client, '_post_json', post)

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='incompatible retrieval response',
    ):
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)
    assert paths == ['attach', 'retrieval', 'release']


def test_http_status_cannot_contradict_a_success_envelope(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda _host, _port, **_kwargs: ('127.0.0.1', 7424, 'token'),
    )
    released = []

    def post(url, _token, _payload, **_kwargs):
        if url.endswith('/attach'):
            return 200, {'attachment_id': 'lease'}
        if url.endswith('/retrieval'):
            return 503, _response(request).to_payload()
        released.append(True)
        return 200, {'released': True}

    monkeypatch.setattr(retrieval_client, '_post_json', post)

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='status contradicted',
    ):
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)
    assert released == [True]


def test_response_for_another_request_is_rejected_and_releases_the_lease(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('expected query', cwd=str(tmp_path))
    other = RetrievalRequest.search('different query', cwd=str(tmp_path))
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda _host, _port, **_kwargs: ('127.0.0.1', 7424, 'token'),
    )
    released = []

    def post(url, _token, _payload, **_kwargs):
        if url.endswith('/attach'):
            return 200, {'attachment_id': 'lease'}
        if url.endswith('/retrieval'):
            return 200, _response(other).to_payload()
        released.append(True)
        return 200, {'released': True}

    monkeypatch.setattr(retrieval_client, '_post_json', post)

    with pytest.raises(
        retrieval_client.DaemonRetrievalError,
        match='belongs to another request',
    ):
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)
    assert released == [True]


def test_pre_execution_failure_need_not_echo_the_request(tmp_path, monkeypatch) -> None:
    from daecore.daemon import process_control as control

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    refusal = RetrievalResponse.failure(
        None,
        mode='search',
        error='retrieval authentication failed',
        code='authentication_failed',
    )
    monkeypatch.setattr(
        control,
        'ensure_daemon_for_demand',
        lambda **_kwargs: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        retrieval_client,
        '_credentials',
        lambda _host, _port, **_kwargs: ('127.0.0.1', 7424, 'token'),
    )

    def post(url, _token, _payload, **_kwargs):
        if url.endswith('/attach'):
            return 200, {'attachment_id': 'lease'}
        if url.endswith('/retrieval'):
            return 403, refusal.to_payload()
        return 200, {'released': True}

    monkeypatch.setattr(retrieval_client, '_post_json', post)

    assert (
        retrieval_client.execute_daemon_retrieval(request, deadline_sec=10)
        == refusal
    )
