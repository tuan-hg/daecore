from __future__ import annotations

import pytest

from daecore.retrieval.contracts import (
    RETRIEVAL_RESPONSE_SCHEMA_VERSION,
    RetrievalContractError,
    RetrievalRequest,
    RetrievalResponse,
)
from tests._helpers.memory_revisions import ABSENT_REVISION


def _response(request, *, items, **kwargs):
    return RetrievalResponse.success_search(
        request, items=items, pending=[],
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': len(items), 'calibration_id': None, 'estimated_precision': None}, **kwargs,
    )


def _valid_search_payload(tmp_path) -> dict:
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    return _response(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'memory_revision': None,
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
            'annotations': [],
            'evidence': {},
            'fused_rank': 1,
            'hybrid_rank': 1,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 15, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
            'created_at': None,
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


def test_other_file_locations_are_bounded_distinct_and_closed_on_the_wire(tmp_path):
    payload = _valid_search_payload(tmp_path)
    item, = payload['items']
    files = [{'workspace_id': 'ws-a', 'source_path': path} for path in ('a.md', 'b.md', 'c.md')]
    item['provenance'] = [{'id': item['reference'], 'workspace_id': 'ws-b', 'source_path': 'guide.md'}]
    item['provenance_count'] = 6
    files[0]['source_path'] = 'guide.md'  # A file with the same path in a different workspace qualifies.
    item['also_in'] = {'count': 5, 'files': files}
    assert RetrievalResponse.from_payload(payload).items[0]['also_in'] == item['also_in']
    for bad in (
            {'count': 1, 'files': [{'workspace_id': 'ws-b', 'source_path': 'guide.md'}]},
            {'count': 0, 'files': []},
            {'count': True, 'files': files[:1]},
            {'count': 4, 'files': [*files, files[0]]},
            {'count': 3, 'files': files[:1]},
            {'count': 2, 'files': [files[0], files[0]]},
            {'count': 1, 'files': [{'workspace': 'ws-a', 'source_path': 'a.md'}]}):
        item['also_in'] = bad
        with pytest.raises(RetrievalContractError):
            RetrievalResponse.from_payload(payload)


def test_search_request_round_trips_every_supported_selector(tmp_path) -> None:
    request = RetrievalRequest.search(
        'why is the daemon slow?',
        workspaces=['daecore@abcdefgh'],
        focus='decision',
        id_prefix=['corp_'],
        cwd=str(tmp_path),
    )

    assert RetrievalRequest.from_payload(request.to_payload()) == request
    assert request.workspaces == ('daecore@abcdefgh',)
    assert request.focus == 'decision'
    assert request.id_prefix == ('corp_',)


def test_id_prefix_names_kinds_in_one_order_and_refuses_anything_else(tmp_path) -> None:
    request = RetrievalRequest.search('query', id_prefix=['imp_', 'mem_'], cwd=str(tmp_path))

    assert request.id_prefix == ('mem_', 'imp_') and request.memory_prefixes == ('mem_', 'imp_')
    assert not request.searches_corpus
    assert RetrievalRequest.search('query', id_prefix=['imp_'], cwd=str(tmp_path)).memory_prefixes == ('imp_',)
    assert RetrievalRequest.search('query', cwd=str(tmp_path)).searches_corpus
    # Every kind has one spelling: a strict caller names all three, others leave it out.
    named = RetrievalRequest.search('query', id_prefix=['corp_', 'imp_', 'mem_'], cwd=str(tmp_path))
    assert named == RetrievalRequest.search('query', cwd=str(tmp_path)) and named.id_prefix is None
    for prefixes in ([], ['doc_'], ['mem_', 'mem_'], 'mem_'):
        with pytest.raises(RetrievalContractError, match='nonempty subset'):
            RetrievalRequest.search('query', id_prefix=prefixes, cwd=str(tmp_path))
    # Memory is installation-global and workspaces choose only source passages, so a memory-only search
    # takes any valid choice; the service checks a named workspace against the registry.
    for choice in ('all', ['docs']):
        request = RetrievalRequest.search('query', id_prefix=['mem_'], workspaces=choice, cwd=str(tmp_path))
        assert not request.searches_corpus


def test_identity_shaped_text_remains_a_query(tmp_path) -> None:
    request = RetrievalRequest.search('mem_' + 'a' * 64, cwd=str(tmp_path))

    assert request.mode == 'search'
    assert request.query == 'mem_' + 'a' * 64
    assert request.reference is None


@pytest.mark.parametrize(
    'updates, message',
    [
        ({'limit': 0}, 'unknown request field'),
        ({'limit': 51}, 'unknown request field'),
        ({'workspace': 'one', 'all_workspaces': True}, 'unknown request field'),
        ({'cwd': '.'}, 'absolute path'),
        ({'mystery': True}, 'unknown request field'),
        ({'schema_version': 4}, 'unknown request field'),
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

    with pytest.raises(RetrievalContractError, match='search options do not belong to inspect'):
        RetrievalRequest.from_payload(payload)


def test_request_requires_the_complete_shape(tmp_path) -> None:
    payload = RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload()
    del payload['id_prefix']

    with pytest.raises(RetrievalContractError, match='missing request field'):
        RetrievalRequest.from_payload(payload)


def test_response_round_trip_is_closed_and_versioned(tmp_path) -> None:
    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    response = _response(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'memory_revision': None,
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
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 15, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
            'created_at': None,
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


def test_wire_does_not_reapply_the_local_fallback_tuning(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    first = payload['items'][0]
    payload['items'] = [{**first, 'reference': 'corp_' + format(i, '064x'), 'rank': i + 1} for i in range(4)]
    payload['channels']['corpus']['delivered'] = 4
    payload['selection']['depth'] = 4
    assert len(RetrievalResponse.from_payload(payload).items) == 4


@pytest.mark.parametrize('corrupt', ['precision', 'confidence_order', 'false_fallback'])
def test_calibrated_response_checks_confidence_order_and_reported_precision(tmp_path, corrupt):
    payload = _valid_search_payload(tmp_path)
    payload['items'][0].update(usefulness_probability=.75, selection_confident=True)
    payload['selection'].update(status='confident', calibration_id='a' * 64, estimated_precision=.75)
    assert RetrievalResponse.from_payload(payload).selection['estimated_precision'] == .75
    if corrupt == 'precision':
        payload['selection']['estimated_precision'] = .95
    elif corrupt == 'confidence_order':
        first = payload['items'][0]
        payload['items'] = [dict(first, rank=i + 1, reference='corp_' + format(i, '064x'),
                                 usefulness_probability=p) for i, p in enumerate([.99, .99, .99, .7])]
        payload['channels']['corpus']['delivered'] = 4
        payload['selection'].update(depth=4, estimated_precision=(.99 * 3 + .7) / 4)
        payload['items'][1]['selection_confident'] = False
    else:
        payload['items'][0]['selection_confident'] = False
    with pytest.raises(RetrievalContractError, match='precision|confidence'):
        RetrievalResponse.from_payload(payload)


def test_an_uncalibrated_response_clears_current_calibration(tmp_path):
    payload = _valid_search_payload(tmp_path)
    payload['selection']['status'] = 'calibration_unavailable'
    assert RetrievalResponse.from_payload(payload).selection['status'] == 'calibration_unavailable'
    payload['selection']['calibration_id'] = 'a' * 64
    with pytest.raises(RetrievalContractError, match='uncalibrated'):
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
    payload['request']['id_prefix'] = ['mem_', 'imp_']

    with pytest.raises(RetrievalContractError, match='attempted state'):
        RetrievalResponse.from_payload(payload)


def test_search_response_references_are_unique(tmp_path) -> None:
    payload = _valid_search_payload(tmp_path)
    second = dict(payload['items'][0])
    second['rank'] = 2
    payload['items'].append(second)
    payload['selection']['depth'] = len(payload['items'])
    payload['channels']['corpus']['delivered'] = 2

    with pytest.raises(RetrievalContractError, match='duplicate references'):
        RetrievalResponse.from_payload(payload)


def test_inspection_response_refuses_a_success_shaped_empty_payload(tmp_path) -> None:
    request = RetrievalRequest.inspect('mem_' + 'd' * 64, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='inspection kind'):
        RetrievalResponse.success_inspection(request, {})


def test_inspection_response_accepts_the_typed_nested_contract(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 64, cwd=str(tmp_path))
    response = RetrievalResponse.success_inspection(request, {
        'kind': 'evidence_inspection',
        'id': 'corp_' + 'e' * 64,
        'lane': 'source_projection',
        'occurrence': {},
        'context': {},
    })

    assert RetrievalResponse.from_payload(response.to_payload()) == response


def test_inspection_response_can_expand_the_requested_abbreviation(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 32, cwd=str(tmp_path))
    response = RetrievalResponse.success_inspection(request, {
        'kind': 'evidence_inspection',
        'id': 'corp_' + 'e' * 64,
        'lane': 'source_projection',
        'occurrence': {},
        'context': {},
    })

    assert RetrievalResponse.from_payload(response.to_payload()) == response


def test_inspection_response_must_match_the_requested_reference(tmp_path) -> None:
    request = RetrievalRequest.inspect('corp_' + 'e' * 32, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='does not match'):
        RetrievalResponse.success_inspection(request, {
            'kind': 'evidence_inspection',
            'id': 'corp_' + 'f' * 64,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        })


def test_inspection_response_lane_must_match_the_reference_kind(tmp_path) -> None:
    request = RetrievalRequest.inspect('mem_' + 'e' * 64, cwd=str(tmp_path))

    with pytest.raises(RetrievalContractError, match='kind and lane'):
        RetrievalResponse.success_inspection(request, {
            'kind': 'evidence_inspection',
            'id': 'mem_' + 'e' * 64,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        })


@pytest.mark.parametrize('score', [float('nan'), float('inf'), float('-inf')])
def test_search_response_refuses_non_finite_scores(tmp_path, score) -> None:
    request = RetrievalRequest.search(
        'query', id_prefix=['corp_'], cwd=str(tmp_path)
    )
    response = _response(
        request,
        items=[{
            'reference': 'corp_' + 'c' * 64,
            'memory_revision': None,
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
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 15, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
            'created_at': None,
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
        'query', id_prefix=['corp_'], cwd=str(tmp_path)
    )
    response = _response(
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
        'memory_revision': None,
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
        'annotations': [],
        'evidence': {},
        'fused_rank': None,
        'hybrid_rank': 1,
        'usefulness_probability': None, 'selection_confident': False,
        'search_text_id': None, 'provenance': [], 'provenance_count': 1,
        'original_length': 16, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
        'created_at': None,
        'pending_projection': False,
    }]

    with pytest.raises(RetrievalContractError, match='not canonical'):
        RetrievalResponse.from_payload(response)


@pytest.mark.parametrize(('bounds', 'problem'), [
    ({'recorded_from': '2026-10-1'}, 'YYYY-MM-DD'), ({'recorded_to': '2026-02-30'}, 'calendar'),
    ({'recorded_from': '2026-10-15', 'recorded_to': '2026-10-01'}, 'after'),
])
def test_a_search_period_is_two_inclusive_days_in_order(tmp_path, bounds, problem):
    with pytest.raises(RetrievalContractError, match=problem):
        RetrievalRequest.search('query', cwd=str(tmp_path), **bounds)
    request = RetrievalRequest.search('query', cwd=str(tmp_path), recorded_from='2026-10-01', recorded_to='2026-10-01')
    assert RetrievalRequest.from_payload(request.to_payload()) == request
    with pytest.raises(RetrievalContractError, match='inspect mode'):
        RetrievalRequest(mode='inspect', reference='mem_x', recorded_from='2026-10-01')


@pytest.mark.parametrize('field', ['mode', 'id_prefix', 'focus', 'workspaces'])
def test_malformed_request_fields_raise_the_wire_contract_error(tmp_path, field):
    payload = RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload()
    payload[field] = {'unexpected': []}
    with pytest.raises(RetrievalContractError):
        RetrievalRequest.from_payload(payload)


@pytest.mark.parametrize('field', ['kind', 'channel'])
def test_malformed_item_discriminators_do_not_escape_as_type_errors(tmp_path, field):
    payload = _valid_search_payload(tmp_path)
    payload['items'][0][field] = []
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)


@pytest.mark.parametrize('reference', [
    {'id': 'not-a-reference'},
    {'id': 'mem_' + 'a' * 64, 'memory_id': None},
    {'id': 'corp_' + 'a' * 64, 'memory_id': 'mem_' + 'a' * 64},
    {'id': 'corp_' + 'a' * 64, 'unexpected': True},
    {'id': 'corp_' + 'a' * 64, 'source_path': []},
])
def test_provenance_cannot_mislabel_or_smuggle_reference_fields(tmp_path, reference):
    payload = _valid_search_payload(tmp_path)
    payload['items'][0]['provenance'] = [reference]
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)


def test_selection_status_and_pending_objects_have_closed_types(tmp_path):
    payload = _valid_search_payload(tmp_path)
    payload['selection']['status'] = []
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)
    payload = _valid_search_payload(tmp_path)
    payload['pending'] = [None]
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)


@pytest.mark.parametrize('version', [RETRIEVAL_RESPONSE_SCHEMA_VERSION - 1, RETRIEVAL_RESPONSE_SCHEMA_VERSION + 1])
def test_retrieval_refuses_other_response_versions(tmp_path, version):
    payload = _valid_search_payload(tmp_path)
    payload['schema_version'] = version
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)


@pytest.mark.parametrize('reference, text', [
    ('doc_' + 'a' * 64, 'not a pending memory'),
    ('mem_' + 'a' * 64, '界' * (200 * 1024 // 3 + 1)),
], ids=['wrong-kind', 'oversize-utf8'])
def test_pending_memory_retains_its_identity_and_content_bounds(tmp_path, reference, text):
    payload = _valid_search_payload(tmp_path)
    payload['pending'] = [{'reference': reference, 'excerpt': text, 'memory_revision': ABSENT_REVISION,
                           'recorded_at': '2026-10-31T00:00:00Z', 'time_basis': 'recorded'}]
    with pytest.raises(RetrievalContractError):
        RetrievalResponse.from_payload(payload)
