from __future__ import annotations

import pytest

from daecore.memory.evidence_inspection import INSPECTION_SCHEMA_VERSION
from daecore.retrieval.contracts import (
    RETRIEVAL_REQUEST_SCHEMA_VERSION,
    RetrievalContractError,
    RetrievalRequest,
    RetrievalResponse,
)


def _valid_search_payload(tmp_path) -> dict:
    request = RetrievalRequest.search('query', limit=2, cwd=str(tmp_path))
    return RetrievalResponse.success_search(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'kind': 'corpus',
            'channel': 'corpus',
            'rank': 1,
            'score': 0.8,
            'score_kind': 'reranker',
            'excerpt': 'bounded excerpt',
            'source': 'docs',
            'source_path': 'guide.md',
            'section_path': None,
            'origin': None,
            'standing': None,
            'lifecycle': None,
            'continuity_cue': None,
            'annotations': [],
            'evidence': {},
            'fused_rank': 1,
            'hybrid_rank': 1,
            'pending_projection': False,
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
                'attempted': True,
                'delivered': 1,
                'degraded': False,
                'reason': None,
            },
            'memory': {
                'attempted': True,
                'delivered': 0,
                'degraded': False,
                'reason': None,
            },
        },
    ).to_payload()


def test_search_request_round_trips_every_supported_selector(tmp_path) -> None:
    request = RetrievalRequest.search(
        'why is the daemon slow?',
        limit=17,
        workspace='daecore@abcdefgh',
        result_type='corpus',
        cwd=str(tmp_path),
    )

    assert RetrievalRequest.from_payload(request.to_payload()) == request
    assert request.corpus_selector == 'daecore@abcdefgh'


def test_identity_shaped_text_remains_a_query(tmp_path) -> None:
    request = RetrievalRequest.search('mem_' + 'a' * 64, cwd=str(tmp_path))

    assert request.mode == 'search'
    assert request.query == 'mem_' + 'a' * 64
    assert request.reference is None


@pytest.mark.parametrize(
    'updates, message',
    [
        ({'limit': 0}, 'between 1 and 50'),
        ({'limit': 51}, 'between 1 and 50'),
        ({'workspace': 'one', 'all_workspaces': True}, 'mutually exclusive'),
        ({'cwd': '.'}, 'absolute path'),
        ({'mystery': True}, 'unknown request field'),
        ({'schema_version': 999}, 'unsupported retrieval request schema'),
    ],
)
def test_search_request_fails_closed_on_invalid_wire_shapes(
    tmp_path,
    updates,
    message,
) -> None:
    payload = RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload()
    payload.update(updates)

    with pytest.raises(RetrievalContractError, match=message):
        RetrievalRequest.from_payload(payload)


def test_inspection_rejects_relevance_parameters(tmp_path) -> None:
    payload = RetrievalRequest.inspect('mem_' + 'b' * 64, cwd=str(tmp_path)).to_payload()
    payload['query'] = 'do not reinterpret this'

    with pytest.raises(RetrievalContractError, match='inspect does not accept query'):
        RetrievalRequest.from_payload(payload)


def test_request_requires_the_complete_versioned_shape(tmp_path) -> None:
    payload = RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload()
    del payload['result_type']

    with pytest.raises(RetrievalContractError, match='missing request field'):
        RetrievalRequest.from_payload(payload)


def test_response_round_trip_is_closed_and_versioned(tmp_path) -> None:
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    response = RetrievalResponse.success_search(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'kind': 'corpus',
            'channel': 'corpus',
            'rank': 1,
            'score': 0.8,
            'score_kind': 'reranker',
            'excerpt': 'bounded excerpt',
            'source': 'docs',
            'source_path': 'guide.md',
            'section_path': None,
            'origin': None,
            'standing': None,
            'lifecycle': None,
            'continuity_cue': None,
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'pending_projection': False,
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

    assert RetrievalResponse.from_payload(response.to_payload()) == response
    payload = response.to_payload()
    payload['extra'] = 'not additive until this reader knows it'
    with pytest.raises(RetrievalContractError, match='unknown response field'):
        RetrievalResponse.from_payload(payload)


def test_search_response_cannot_exceed_the_echoed_limit(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    second = dict(payload['items'][0])
    second.update(reference='corp_' + 'd' * 64, rank=2)
    payload['items'].append(second)
    payload['channels']['corpus']['delivered'] = 2
    payload['request']['limit'] = 1

    with pytest.raises(RetrievalContractError, match='exceeds the requested'):
        RetrievalResponse.from_payload(payload)


def test_search_response_ranks_must_match_wire_order(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    payload['items'][0]['rank'] = 2

    with pytest.raises(RetrievalContractError, match='contiguous'):
        RetrievalResponse.from_payload(payload)


def test_search_response_channel_counts_must_match_items(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    payload['channels']['corpus']['delivered'] = 0

    with pytest.raises(RetrievalContractError, match='delivered count'):
        RetrievalResponse.from_payload(payload)


def test_search_response_channels_must_match_the_requested_type(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    payload['request']['result_type'] = 'memory'

    with pytest.raises(RetrievalContractError, match='attempted state'):
        RetrievalResponse.from_payload(payload)


def test_search_response_references_are_unique(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    second = dict(payload['items'][0])
    second['rank'] = 2
    payload['items'].append(second)
    payload['channels']['corpus']['delivered'] = 2

    with pytest.raises(RetrievalContractError, match='duplicate references'):
        RetrievalResponse.from_payload(payload)


def test_inspection_response_refuses_a_success_shaped_empty_payload(tmp_path) -> None:
    request = RetrievalRequest.inspect('mem_' + 'd' * 64, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='unsupported inspection schema'):
        RetrievalResponse.success_inspection(request, {})


def test_inspection_response_accepts_the_typed_nested_contract(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 64, cwd=str(tmp_path))
    response = RetrievalResponse.success_inspection(request, {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'evidence_inspection',
        'reference': 'corp_' + 'e' * 64,
        'lane': 'source_projection',
        'occurrence': {},
        'context': {},
    })

    assert RetrievalResponse.from_payload(response.to_payload()) == response


def test_inspection_response_can_expand_the_requested_abbreviation(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 32, cwd=str(tmp_path))
    response = RetrievalResponse.success_inspection(request, {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'evidence_inspection',
        'reference': 'corp_' + 'e' * 64,
        'lane': 'source_projection',
        'occurrence': {},
        'context': {},
    })

    assert RetrievalResponse.from_payload(response.to_payload()) == response


def test_inspection_response_must_match_the_requested_reference(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 32, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='does not match'):
        RetrievalResponse.success_inspection(request, {
            'schema_version': INSPECTION_SCHEMA_VERSION,
            'kind': 'evidence_inspection',
            'reference': 'corp_' + 'f' * 64,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        })


def test_inspection_response_lane_must_match_the_reference_kind(tmp_path) -> None:
    request = RetrievalRequest.inspect('mem_' + 'e' * 64, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='kind and lane'):
        RetrievalResponse.success_inspection(request, {
            'schema_version': INSPECTION_SCHEMA_VERSION,
            'kind': 'evidence_inspection',
            'reference': 'mem_' + 'e' * 64,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        })


def test_inspection_response_requires_the_exact_nested_schema(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 64, cwd=str(tmp_path))
    inspection = {
        'schema_version': INSPECTION_SCHEMA_VERSION + 1,
        'kind': 'evidence_inspection',
        'reference': 'corp_' + 'e' * 64,
        'lane': 'source_projection',
        'occurrence': {},
        'context': {},
    }

    with pytest.raises(RetrievalContractError, match='unsupported inspection schema'):
        RetrievalResponse.success_inspection(request, inspection)


@pytest.mark.parametrize('score', [float('nan'), float('inf'), float('-inf')])
def test_search_response_refuses_non_finite_scores(tmp_path, score) -> None:
    request = RetrievalRequest.search(
        'query', result_type='corpus', cwd=str(tmp_path)
    )
    response = RetrievalResponse.success_search(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'kind': 'corpus',
            'channel': 'corpus',
            'rank': 1,
            'score': 0.8,
            'score_kind': 'reranker',
            'excerpt': 'bounded excerpt',
            'source': 'docs',
            'source_path': 'guide.md',
            'section_path': None,
            'origin': None,
            'standing': None,
            'lifecycle': None,
            'continuity_cue': None,
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'pending_projection': False,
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
                'attempted': False, 'delivered': 0, 'degraded': False, 'reason': None,
            },
        },
    ).to_payload()
    response['items'][0]['score'] = score

    with pytest.raises(RetrievalContractError, match='finite number'):
        RetrievalResponse.from_payload(response)


def test_search_response_requires_reference_kind_and_channel_to_agree(tmp_path) -> None:
    request = RetrievalRequest.search(
        'query', result_type='corpus', cwd=str(tmp_path)
    )
    response = RetrievalResponse.success_search(
        request,
        items=[],
        ranking={
            'pipeline': 'hybrid_fusion',
            'fusion': 'rrf',
            'embedder': 'embedder',
            'reranker': 'reranker',
            'reranker_state': 'operator_off',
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
                'attempted': False, 'delivered': 0, 'degraded': False, 'reason': None,
            },
        },
    ).to_payload()
    response['items'] = [{
        'reference': 'not-an-evidence-reference',
        'kind': 'corpus',
        'channel': 'corpus',
        'rank': 1,
        'score': 0.5,
        'score_kind': 'fusion',
        'excerpt': 'invalid identity',
        'source': None,
        'source_path': None,
        'section_path': None,
        'origin': None,
        'standing': None,
        'lifecycle': None,
        'continuity_cue': None,
        'annotations': [],
        'evidence': {},
        'fused_rank': None,
        'hybrid_rank': 1,
        'pending_projection': False,
    }]

    with pytest.raises(RetrievalContractError, match='not canonical'):
        RetrievalResponse.from_payload(response)


def test_request_schema_constant_is_current() -> None:
    assert RETRIEVAL_REQUEST_SCHEMA_VERSION == 1
