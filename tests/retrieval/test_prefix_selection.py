"""Selection bounds weak context without changing the rerank order."""
import json
import math
from dataclasses import replace

import pytest

from daecore.retrieval.prefix_selection import (
    FALLBACK_RESULTS,
    UNCONFIRMED_RESULTS,
    Calibration,
    CalibrationBinding,
    CalibrationCatalog,
    prefix_depth,
    select_prefix,
)

BINDING = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)


def _calibration(**kwargs):
    return Calibration(**(dict(binding=BINDING, data_sha256='d' * 64, coefficients=(20., -10.)) | kwargs))


def _rows(probabilities):
    def score(p):
        return -50. if p == 0 else 50. if p == 1 else (math.log(p) - math.log1p(-p) + 10) / 20
    return [{'id': i, 'rerank_score': score(p), 'text': f'passage {i}'} for i, p in enumerate(probabilities)]


def test_threshold_keeps_a_strong_prefix_without_reordering():
    rows = _rows([.96, .84, .64, .2, .1])
    before = json.dumps(rows)
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert [item['id'] for item in result.items] == [0, 1, 2]
    assert [item['selection_confident'] for item in result.items] == [True, True, False]
    assert result.confident
    assert result.estimated_precision == pytest.approx((.96 + .84 + .64) / 3)
    assert json.dumps(rows) == before


def test_probability_floor_and_tail_boundary_use_full_precision():
    assert prefix_depth([.75] * 50) == 20
    assert prefix_depth([math.nextafter(.75, 0.)] * 50) == 0
    assert prefix_depth([.9, .7, .7 - 1e-12]) == 1
    assert prefix_depth([.95, .9, .8, .75, 0.]) == 4


def test_strong_head_cannot_subsidize_a_likely_irrelevant_tail():
    assert prefix_depth([1.] * 16 + [.1] * 4) == 16
    assert prefix_depth([1.] * 10 + [.74, .5]) == 10


@pytest.mark.parametrize('depth', range(1, 21))
def test_every_qualified_depth_is_preserved_with_a_three_item_minimum(depth):
    result = select_prefix(_rows([.76] * depth + [0.] * (50 - depth)),
                           calibration=_calibration(), binding=BINDING, healthy=True)
    assert result.confident
    assert len(result.items) == max(3, depth)
    assert [item['id'] for item in result.items] == list(range(max(3, depth)))
    assert sum(item['selection_confident'] for item in result.items) == depth


@pytest.mark.parametrize('count', [1, 2, 3, 10, 50])
def test_nearby_weak_evidence_extends_the_minimum_without_confidence(count):
    result = select_prefix(_rows([.7] * count), calibration=_calibration(), binding=BINDING, healthy=True)
    assert len(result.items) == min(5, count)
    assert len(result.expansion) == max(0, min(3, count - 5))
    assert result.status == 'low_confidence_best_available'
    assert result.estimated_precision == pytest.approx(.7)
    assert not any(item['selection_confident'] for item in result.items)


@pytest.mark.parametrize('healthy', [False, True])
def test_empty_population_has_no_confidence_verdict(healthy):
    result = select_prefix([], calibration=None, binding=None, healthy=healthy)
    assert result.items == ()
    assert result.status == 'no_candidates'
    assert result.estimated_precision is None


def test_healthy_selection_stops_at_twenty():
    result = select_prefix(_rows([.99] * 50), calibration=_calibration(), binding=BINDING, healthy=True)
    assert [item['id'] for item in result.items] == list(range(20))
    assert result.omitted_qualifying == 30


@pytest.mark.parametrize('calibrated', [True, False])
def test_a_lower_ceiling_keeps_the_threshold_and_fallback(calibrated):
    calibration = _calibration() if calibrated else None
    for probabilities, expected_depth, omitted in (
        ([.7] * 30, 5, None),
        ([.49] * 30, 3, None),
        ([.9] * 9 + [.7] * 21, 9, None),
        ([.9] * 10 + [.8] * 12 + [.7] * 8, 10, 12),
    ):
        result = select_prefix(_rows(probabilities), calibration=calibration, binding=BINDING, healthy=True, limit=10)
        assert [item['id'] for item in result.items] == list(range(expected_depth if calibrated else 10))
        assert result.omitted_qualifying == (omitted if calibrated else None)
        assert result.estimated_precision == (pytest.approx(probabilities[0]) if calibrated else None)
        assert sum(item['selection_confident'] for item in result.items) == (
            expected_depth if calibrated and probabilities[0] >= .75 else 0
        )


@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('limit', [True, 2, 21])
def test_a_delivery_ceiling_cannot_leave_the_qualified_policy(limit, fixed):
    with pytest.raises(ValueError, match='selection limit'):
        select_prefix([], calibration=None, binding=None, healthy=True, limit=limit, fixed=fixed)


@pytest.mark.parametrize('limit', [3, 8, 20])
@pytest.mark.parametrize(('qualified', 'status', 'omitted'), [
    (0, 'low_confidence_best_available', None), (1, 'confident', None), (30, 'confident', 'the rest'),
])
def test_a_fixed_count_shows_that_many_and_marks_each_by_the_threshold(limit, qualified, status, omitted):
    rows = _rows([.9] * qualified + [.1] * (45 - qualified))
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True, limit=limit, fixed=True)
    assert [item['id'] for item in result.items] == list(range(limit))
    assert [item['selection_confident'] for item in result.items] == [rank < qualified for rank in range(limit)]
    assert result.status == status
    assert result.omitted_qualifying == (None if omitted is None else qualified - limit)


@pytest.mark.parametrize('change', [
    {'healthy': False}, {'reranker_configured': False}, {'healthy': False, 'lexical_only': True},
])
@pytest.mark.parametrize('limit', [5, 15])
def test_a_fixed_count_holds_when_nothing_estimates_relevance(change, limit):
    settings = dict(calibration=_calibration(), binding=BINDING, healthy=True, limit=limit, fixed=True) | change
    result = select_prefix(_rows([.99] * 30), **settings)
    assert [item['id'] for item in result.items] == list(range(limit))
    assert not any(item['selection_confident'] for item in result.items)


@pytest.mark.parametrize('healthy', [False, True])
def test_a_fixed_count_never_invents_a_result(healthy):
    result = select_prefix(_rows([.9, .1, .1, .1]), calibration=_calibration(), binding=BINDING, healthy=healthy,
                           limit=8, fixed=True)
    assert [item['id'] for item in result.items] == [0, 1, 2, 3]


@pytest.mark.parametrize('qualified,total,omitted', [
    (0, 50, None), (19, 50, None), (20, 20, 0), (20, 50, 0), (21, 50, 1),
])
def test_limit_disclosure_counts_only_the_qualified_candidate_tail(qualified, total, omitted):
    rows = _rows([.8] * qualified + [.7] * (total - qualified))
    selected = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert selected.omitted_qualifying == omitted
    expected = 5 if qualified == 0 else min(20, qualified)
    assert [row['id'] for row in selected.items] == list(range(expected))
    assert 'omitted_qualifying' not in selected.metadata(), 'disclosure is kept apart from the selection metadata'
    degraded = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=False)
    assert degraded.omitted_qualifying is None


@pytest.mark.parametrize('change,status', [
    ({'calibration': None}, 'calibration_unavailable'),
    ({'binding': replace(BINDING, runtime_sha256='e' * 64)}, 'calibration_rejected'),
    ({'binding': replace(BINDING, model_sha256='e' * 64)}, 'calibration_rejected'),
    ({'binding': replace(BINDING, pipeline_sha256='e' * 64)}, 'calibration_rejected'),
    ({'calibration_error': 'invalid catalog'}, 'calibration_rejected'),
    ({'healthy': False}, 'ranking_degraded'),
    # A profile without a reranker is named apart from a failure, whatever else held.
    ({'reranker_configured': False}, 'reranker_not_configured'),
    ({'reranker_configured': False, 'healthy': False}, 'reranker_not_configured'),
])
def test_every_unavailable_path_returns_up_to_ten_and_clears_inherited_confidence(change, status):
    rows = _rows([.99] * 15)
    for row in rows:
        row['usefulness_probability'] = .99
        row['selection_confident'] = True
    result = select_prefix(rows, **(dict(calibration=_calibration(), binding=BINDING, healthy=True) | change))
    assert [item['id'] for item in result.items] == list(range(UNCONFIRMED_RESULTS))
    assert result.status == status
    assert result.calibration_id is None and result.estimated_precision is None
    assert all(item['usefulness_probability'] is None and not item['selection_confident'] for item in result.items)


def test_unconfirmed_ranking_is_never_padded_and_honors_a_lower_ceiling():
    assert [item['id'] for item in select_prefix(_rows([.99] * 4), calibration=None, binding=None,
                                                 healthy=False).items] == [0, 1, 2, 3]
    capped = select_prefix(_rows([.99] * 15), calibration=None, binding=None, healthy=False, limit=5)
    assert [item['id'] for item in capped.items] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize('change', [{'healthy': False}, {'reranker_configured': False}])
def test_keyword_matching_alone_returns_only_the_fallback_size(change):
    rows = _rows([.99] * 15)
    deeper = select_prefix(rows, **(dict(calibration=None, binding=None, healthy=True) | change))
    keyword = select_prefix(rows, **(dict(calibration=None, binding=None, healthy=True, lexical_only=True) | change))
    assert len(deeper.items) == UNCONFIRMED_RESULTS
    assert [item['id'] for item in keyword.items] == list(range(FALLBACK_RESULTS))
    assert keyword.status == deeper.status
    assert not any(item['selection_confident'] for item in keyword.items)


@pytest.mark.parametrize('scores', [[1., None], [float('nan')], [float('inf')], [True], [0., 1.]])
def test_invalid_or_incomplete_order_cannot_earn_confidence(scores):
    rows = [{'id': i, 'rerank_score': score} for i, score in enumerate(scores)]
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert result.status == 'ranking_invalid'
    assert [item['id'] for item in result.items] == list(range(min(UNCONFIRMED_RESULTS, len(scores))))


@pytest.mark.parametrize('probabilities', [[None], [True], [float('nan')], [1.01], [-.01], [.2, .9]])
def test_probability_inputs_cannot_bypass_the_order_or_range_contract(probabilities):
    with pytest.raises(ValueError):
        prefix_depth(probabilities)


def test_logistic_extremes_are_finite_and_monotonic():
    values = [_calibration().probability(s) for s in [-1e100, -2., 0., .5, 1., 2., 1e100]]
    assert values == sorted(values)
    assert values[0] == 0 and values[-1] == 1
    assert all(0 <= value <= 1 for value in values)


@pytest.mark.parametrize('change', [
    {'coefficients': (1.,)}, {'coefficients': (-1., 0.)}, {'coefficients': [1., 0.]},
    {'coefficients': (float('nan'), 0.)}, {'coefficients': (1., True)},
    {'data_sha256': 'unbound'}, {'policy_sha256': 'f' * 64}, {'coefficients': (0., 2.)},
])
def test_invalid_mapping_cannot_activate(change):
    with pytest.raises(ValueError):
        _calibration(**change)


def test_receipt_round_trip_preserves_identity_and_rejects_unknown_policy():
    calibration = _calibration()
    payload = json.loads(json.dumps(calibration.to_payload()))
    restored = Calibration.from_payload(payload)
    assert restored == calibration and restored.identity == calibration.identity
    with pytest.raises(ValueError, match='unsupported'):
        Calibration.from_payload(payload | {'policy': 'different selection'})
    with pytest.raises(ValueError, match='fields'):
        Calibration.from_payload(payload | {'override': True})


def test_catalog_selects_only_the_exact_serving_binding():
    first = _calibration()
    second = replace(first, binding=replace(BINDING, runtime_sha256='e' * 64))
    catalog = CalibrationCatalog((second, first))
    restored = CalibrationCatalog.from_payload(json.loads(json.dumps(catalog.to_payload())))
    assert restored.for_binding(BINDING) == first
    assert restored.for_binding(second.binding) == second
    for field in ('model_sha256', 'runtime_sha256', 'pipeline_sha256'):
        assert restored.for_binding(replace(BINDING, **{field: 'f' * 64})) is None
    assert catalog.to_payload() == CalibrationCatalog((first, second)).to_payload()


@pytest.mark.parametrize('corrupt', ['empty', 'duplicate', 'unknown', 'schema', 'mapping_schema', 'selector'])
def test_catalog_refuses_ambiguous_or_invalid_entries(corrupt):
    payload = CalibrationCatalog((_calibration(),)).to_payload()
    if corrupt == 'empty':
        payload['calibrations'] = []
    elif corrupt == 'duplicate':
        payload['calibrations'] *= 2
    elif corrupt == 'unknown':
        payload['override'] = True
    elif corrupt == 'schema':
        payload['schema'] = True
    elif corrupt == 'selector':
        payload['calibrations'][0]['policy_sha256'] = 'f' * 64
    else:
        payload['calibrations'][0]['schema'] = 1
    with pytest.raises(ValueError):
        CalibrationCatalog.from_payload(payload)


def test_packaged_loader_reads_once_and_never_borrows_another_provider(tmp_path, monkeypatch):
    from daecore.retrieval import prefix_selection as selector

    path = tmp_path / 'data' / 'rerank_calibration.json'
    path.parent.mkdir()
    first = _calibration()
    second = replace(first, binding=replace(BINDING, runtime_sha256='e' * 64))
    path.write_text(json.dumps(CalibrationCatalog((first, second)).to_payload()), encoding='utf-8')
    monkeypatch.setattr(selector, 'files', lambda _: tmp_path)
    selector._registered_calibrations.cache_clear()
    try:
        assert selector.registered_calibration(None) is None
        assert selector.registered_calibration(BINDING) == first
        path.unlink()
        assert selector.registered_calibration(second.binding) == second
        assert selector.registered_calibration(replace(BINDING, runtime_sha256='f' * 64)) is None
    finally:
        selector._registered_calibrations.cache_clear()


def test_missing_package_keeps_an_explicit_unconfirmed_fallback(tmp_path, monkeypatch):
    from daecore.retrieval import prefix_selection as selector

    monkeypatch.setattr(selector, 'files', lambda _: tmp_path)
    selector._registered_calibrations.cache_clear()
    try:
        result = select_prefix(_rows([.99] * 12), calibration=selector.registered_calibration(BINDING),
                               binding=BINDING, healthy=True)
        assert result.status == 'calibration_unavailable' and len(result.items) == UNCONFIRMED_RESULTS
        assert not result.confident
    finally:
        selector._registered_calibrations.cache_clear()


@pytest.mark.parametrize('content', ['{', '{}'])
def test_rejected_package_is_visible_and_a_corrected_asset_is_retried(tmp_path, monkeypatch, content):
    from daecore.retrieval import prefix_selection as selector

    path = tmp_path / 'data' / 'rerank_calibration.json'
    path.parent.mkdir()
    path.write_text(content, encoding='utf-8')
    monkeypatch.setattr(selector, 'files', lambda _: tmp_path)
    selector._registered_calibrations.cache_clear()
    try:
        with pytest.raises(selector.CalibrationRejectedError):
            selector.registered_calibration(BINDING)
        assert selector.calibration_status()['status'] == 'rejected'
        path.write_text(json.dumps(CalibrationCatalog((_calibration(),)).to_payload()), encoding='utf-8')
        assert selector.registered_calibration(BINDING) == _calibration()
        assert selector.calibration_status() == {'status': 'loaded', 'mappings': 1}
    finally:
        selector._registered_calibrations.cache_clear()


def test_improving_the_first_score_cannot_shrink_the_delivered_prefix():
    results = [select_prefix(_rows(p), calibration=_calibration(), binding=BINDING, healthy=True)
               for p in ([.74, .73, .72], [.76, .73, .72])]
    assert [len(result.items) for result in results] == [3, 3]
    assert [item['selection_confident'] for item in results[1].items] == [True, False, False]


def test_minimum_never_fabricates_missing_candidates():
    for count in (0, 1, 2):
        result = select_prefix(_rows([.99] * count), calibration=_calibration(), binding=BINDING, healthy=True)
        assert len(result.items) == count


def test_policy_identity_does_not_read_source_bytes(monkeypatch):
    from pathlib import Path

    from daecore.retrieval import prefix_selection as selector

    expected = selector.selector_policy_sha256()
    monkeypatch.setattr(Path, 'read_bytes', lambda _: pytest.fail('runtime policy depends on a source file'))
    selector.selector_policy_sha256.cache_clear()
    assert selector.selector_policy_sha256() == expected


def test_close_matches_extend_delivery_without_extending_confidence():
    p = [.95, .87, .76, .74, .72, .71, .68, .65, .64]
    rows = _rows(p)
    before = json.dumps(rows)
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert [a['id'] for a in result.items] == list(range(5))
    assert [a['id'] for a in result.expansion] == [5, 6, 7]
    assert [a['selection_confident'] for a in result.items + result.expansion] == [True] * 3 + [False] * 5
    assert result.estimated_precision == pytest.approx(sum(p[:5]) / 5)
    assert result.omitted_qualifying is None
    assert json.dumps(rows) == before


@pytest.mark.parametrize('scores,shown,held', [
    ([.96, .89, .82, .76, .74, .72, .71, .68, .65, .41], 6, 3),
    ([.93, .90, .82, .74, .74, .74], 3, 0),
    ([.99, .80, .76, .73, .65, .64], 4, 0),
    ([.70, .59, .54, .51, .49, .49], 4, 0),
    ([.70, .60, .55, .50, .50, .50, .50, .50], 5, 3),
    ([.81] * 16 + [.76] + [.74] * 10, 19, 1),
    ([.76] * 19 + [.74] * 10, 20, 0),
    ([.76] * 20 + [.74] * 10, 20, 0),
])
def test_extension_stops_at_first_gap_floor_or_total_limit(scores, shown, held):
    result = select_prefix(_rows(scores), calibration=_calibration(), binding=BINDING, healthy=True)
    assert (len(result.items), len(result.expansion)) == (shown, held)
    assert [a['id'] for a in result.items + result.expansion] == list(range(shown + held))
    assert result.confident == (scores[0] >= .75)
    assert all(a['selection_confident'] is False for a in result.expansion)


def test_extension_respects_explicit_and_unconfirmed_depths():
    args = dict(calibration=_calibration(), binding=BINDING)
    rows = _rows([.73] * 24)
    fixed = select_prefix(rows, **args, healthy=True, limit=4, fixed=True)
    fault = select_prefix(rows, **args, healthy=False)
    assert (len(fixed.items), fixed.expansion) == (4, ())
    assert (len(fault.items), fault.expansion) == (10, ())
