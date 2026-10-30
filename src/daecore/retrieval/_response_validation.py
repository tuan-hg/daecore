"""Validate selection, channel accounting and response-level result rules."""
from __future__ import annotations

import math
from typing import Any

from ._contract_primitives import (
    CHANNEL_KEYS,
    CHANNEL_STATE_KEYS,
    NOTICE_KEYS,
    RANKING_KEYS,
    RESPONSE_KEYS,
    RetrievalContractError,
    closed_keys,
    exact_keys,
    integer,
    is_sha256,
    nullable_object,
    nullable_string,
    require_object,
)
from ._evidence_validation import validate_inspection, validate_item, validate_pending


def validate_selection(selection: object, items: tuple[dict, ...]) -> None:
    from daecore.retrieval.prefix_selection import SELECTOR_POLICY

    if not isinstance(selection, dict):
        raise RetrievalContractError('a search requires selection metadata')
    exact_keys(selection, frozenset({
        'policy', 'status', 'depth', 'calibration_id', 'estimated_precision',
    }), field='selection')
    status = selection['status']
    if selection['policy'] != SELECTOR_POLICY or status not in (
        'confident', 'low_confidence_best_available', 'ranking_degraded', 'reranker_not_configured',
        'calibration_unavailable', 'calibration_rejected', 'ranking_invalid', 'no_candidates',
    ):
        raise RetrievalContractError('selection policy or status is invalid')
    if status == 'no_candidates' and items:
        raise RetrievalContractError('no_candidates cannot carry evidence')
    if integer(selection['depth'], field='selection depth') != len(items):
        raise RetrievalContractError('selection depth differs from the returned prefix')
    confident = status == 'confident'
    calibrated = confident or status == 'low_confidence_best_available'
    flags = [item['selection_confident'] for item in items]
    if bool(any(flags)) != confident or flags != sorted(flags, reverse=True):
        raise RetrievalContractError('item confidence differs from the selection status')
    if calibrated:
        _calibrated_selection(selection, items)
    elif selection['calibration_id'] is not None or selection['estimated_precision'] is not None or any(
        item['usefulness_probability'] is not None for item in items
    ):
        raise RetrievalContractError('uncalibrated selection cannot claim calibrated scores')
    # The transport bounds the candidate envelope; tuning and fallback decisions
    # belong to the producer and do not silently change this wire schema.
    if len(items) > 50:
        raise RetrievalContractError('selection exceeds the candidate envelope')


def _calibrated_selection(selection, items):
    precision = selection['estimated_precision']
    if (not is_sha256(selection['calibration_id']) or type(precision) not in (int, float)
            or not math.isfinite(precision) or not 0 <= precision <= 1 or not items):
        raise RetrievalContractError('calibrated selection requires its mapping and estimated precision')
    if any(item['usefulness_probability'] is None for item in items):
        raise RetrievalContractError('calibrated items require usefulness probabilities')
    expected = math.fsum(item['usefulness_probability'] for item in items) / len(items)
    if not math.isclose(precision, expected, rel_tol=0, abs_tol=1e-12):
        raise RetrievalContractError('selection precision differs from its returned probabilities')
    probabilities = [item['usefulness_probability'] for item in items]
    if probabilities != sorted(probabilities, reverse=True):
        raise RetrievalContractError('selection probabilities differ from the ranked order')


def validate_ranking(ranking: dict[str, Any]) -> None:
    exact_keys(ranking, RANKING_KEYS, field='ranking')
    for field in RANKING_KEYS - {'generation'}:
        nullable_string(ranking.get(field), field=f'ranking {field}')
    generation = ranking.get('generation')
    if generation is not None:
        integer(generation, field='ranking generation')
    identity = ranking.get('identity')
    if not isinstance(identity, str) or len(identity) != 64 or any(
        char not in '0123456789abcdef' for char in identity
    ):
        raise RetrievalContractError('ranking identity must be a full lowercase SHA-256')


def validate_channels(channels: dict[str, Any]) -> None:
    exact_keys(channels, CHANNEL_KEYS, field='channel')
    for name, state in channels.items():
        require_object(state, field=f'{name} channel state')
        exact_keys(state, CHANNEL_STATE_KEYS, field=f'{name} channel state')
        for field in ('attempted', 'degraded'):
            if not isinstance(state.get(field), bool):
                raise RetrievalContractError(f'{name} channel {field} must be a boolean')
        integer(state.get('delivered'), field=f'{name} channel delivered')
        nullable_string(state.get('reason'), field=f'{name} channel reason')


def validate_search_semantics(
    request,
    items: tuple[dict[str, Any], ...],
    channels: dict[str, Any],
) -> None:
    """Bind returned rows and channel arithmetic to the exact request."""
    ranks = [int(item['rank']) for item in items]
    if ranks != list(range(1, len(items) + 1)):
        raise RetrievalContractError(
            'retrieval item ranks must be contiguous and match response order'
        )
    references = [str(item['reference']) for item in items]
    if len(set(references)) != len(references):
        raise RetrievalContractError('retrieval response contains duplicate references')

    requested_channels = {
        'corpus': request.searches_corpus,
        'memory': bool(request.memory_prefixes),
    }
    for name, requested in requested_channels.items():
        state = channels[name]
        if state['attempted'] and not requested:
            raise RetrievalContractError(
                f'{name} channel attempted state does not match the request'
            )
        delivered = sum(item['channel'] == name for item in items)
        if state['delivered'] != delivered:
            raise RetrievalContractError(
                f'{name} channel delivered count does not match response items'
            )
        if not state['attempted'] and (delivered or state['degraded'] or state['reason'] is not None):
            raise RetrievalContractError(f'{name} channel did not run but claims results or a failure')


def validate_notice(notice: dict[str, Any]) -> None:
    closed_keys(notice, NOTICE_KEYS, field='notice')
    if not isinstance(notice.get('code'), str) or not notice['code']:
        raise RetrievalContractError('notice code must be a non-empty string')
    nullable_string(notice.get('message'), field='notice message')
    nullable_string(notice.get('reason'), field='notice reason')
    for field in ('count', 'requested', 'served'):
        value = notice.get(field)
        if value is not None:
            integer(value, field=f'notice {field}')



def validate_header(response):
    if response.mode not in ('search', 'inspect'):
        raise RetrievalContractError('response mode is invalid')
    if not isinstance(response.ok, bool) or not isinstance(response.retryable, bool):
        raise RetrievalContractError('response booleans are invalid')
    require_object(response.request, field='response request')


def require_success(response):
    if response.error is not None or response.code is not None or response.retryable:
        raise RetrievalContractError('a successful response cannot carry failure state')


def require_failure(response):
    if not response.error or not response.code:
        raise RetrievalContractError('a failed response must carry error and code')
    if response.items or response.ranking is not None or response.channels is not None:
        raise RetrievalContractError('a failed response cannot carry search results')
    if response.notices or response.inspection is not None or response.selection is not None or response.pending:
        raise RetrievalContractError('a failed response cannot carry result details')


def validate_success(response, request):
    if response.mode == 'search':
        _search_response(response, request)
    else:
        _inspection_response(response, request)


def _search_response(response, request):
    if response.ranking is None or response.channels is None or response.inspection is not None:
        raise RetrievalContractError(
            'a successful search requires ranking and channels only'
        )
    for item in response.items:
        validate_item(item)
    validate_selection(response.selection, response.items)
    validate_pending(response.pending)
    validate_ranking(response.ranking)
    validate_channels(response.channels)
    validate_search_semantics(request, response.items, response.channels)
    for notice in response.notices:
        validate_notice(notice)


def _inspection_response(response, request):
    if (
        response.inspection is None
        or response.items
        or response.ranking is not None
        or response.selection is not None
        or response.pending
        or response.channels is not None
        or response.notices
    ):
        raise RetrievalContractError(
            'a successful inspection carries only its inspection payload'
        )
    validate_inspection(response.inspection)
    from daecore.evidence_identity import parse_canonical, parse_lookup

    requested = parse_lookup(request.reference)
    returned = parse_canonical(response.inspection['id'])
    if (
        requested.kind is not returned.kind
        or not returned.body.startswith(requested.body)
    ):
        raise RetrievalContractError(
            'inspection response does not match the requested reference'
        )


def _object_array(value, *, field):
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise RetrievalContractError(f'{field} must be an array of objects')


def decode_response(payload):
    exact_keys(payload, RESPONSE_KEYS, field='response')
    items = payload.get('items')
    notices = payload.get('notices')
    pending = payload.get('pending')
    _object_array(pending, field='pending')
    _object_array(items, field='response items')
    _object_array(notices, field='response notices')
    require_object(payload.get('request'), field='response request')
    for field in ('ranking', 'channels', 'inspection', 'selection'):
        nullable_object(payload.get(field), field=f'response {field}')
    for field in ('error', 'code'):
        nullable_string(payload.get(field), field=f'response {field}')
    return {
        'mode': payload.get('mode'),
        'ok': payload.get('ok'),
        'request': dict(payload['request']),
        'items': tuple(dict(row) for row in items),
        'ranking': dict(payload['ranking']) if payload.get('ranking') is not None else None,
        'channels': dict(payload['channels']) if payload.get('channels') is not None else None,
        'notices': tuple(dict(row) for row in notices),
        'selection': payload.get('selection'),
        'pending': tuple(dict(row) for row in pending),
        'inspection': dict(payload['inspection']) if payload.get('inspection') is not None else None,
        'error': payload.get('error'),
        'code': payload.get('code'),
        'retryable': payload.get('retryable', False),
    }
