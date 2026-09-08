"""Selection preserves the ranking and refuses unqualified confidence."""
import json
from dataclasses import replace

import pytest

from daecore.retrieval.prefix_selection import Calibration, CalibrationBinding, select_prefix

BINDING = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)


def _calibration(**kwargs):
    values = dict(
        binding=BINDING, data_sha256='d' * 64, method='isotonic',
        coefficients=(0., 1.), probabilities=(0., 1.), oof_brier=0.1,
        oof_decision_cost=1., fixed_decision_costs=(2., 3., 4., 5.),
    )
    return Calibration(**(values | kwargs))


def _rows(scores):
    return [{'id': i, 'rerank_score': score, 'text': f'passage {i}'} for i, score in enumerate(scores)]


def test_smallest_equal_utility_depth_preserves_input_and_full_precision():
    rows = _rows([.9, .250000000001, .25, .249999999999, 0.])
    before = json.dumps(rows)
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert [item['id'] for item in result.items] == [0, 1]
    assert result.confident
    assert result.items[-1]['usefulness_probability'] == .250000000001
    assert json.dumps(rows) == before


@pytest.mark.parametrize('count', [1, 2, 3, 10, 50])
def test_nonpositive_utility_returns_only_three_without_confidence(count):
    result = select_prefix(_rows([.25] * count), calibration=_calibration(), binding=BINDING, healthy=True)
    assert len(result.items) == min(3, count)
    assert result.status == 'low_confidence_best_available'
    assert result.utility == 0
    assert not any(item['selection_confident'] for item in result.items)


@pytest.mark.parametrize('healthy', [False, True])
def test_empty_population_has_no_confidence_verdict(healthy):
    result = select_prefix([], calibration=None, binding=None, healthy=healthy)
    assert result.items == ()
    assert result.status == 'no_candidates'
    assert result.utility is None


def test_healthy_selection_stops_at_twenty():
    rows = _rows([.99] * 50)
    result = select_prefix(rows, calibration=_calibration(), binding=BINDING, healthy=True)
    assert [item['id'] for item in result.items] == list(range(20))


@pytest.mark.parametrize('change,status', [
    ({'calibration': None}, 'calibration_unavailable'),
    ({'binding': replace(BINDING, runtime_sha256='e' * 64)}, 'calibration_mismatch'),
    ({'binding': replace(BINDING, model_sha256='e' * 64)}, 'calibration_mismatch'),
    ({'binding': replace(BINDING, pipeline_sha256='e' * 64)}, 'calibration_mismatch'),
    ({'healthy': False}, 'ranking_degraded'),
])
def test_fallback_preserves_top_five_without_reusing_probabilities(change, status):
    rows = _rows([.9] * 10)
    for row in rows:
        row['usefulness_probability'] = .99
        row['selection_confident'] = True
    args = dict(calibration=_calibration(), binding=BINDING, healthy=True) | change
    result = select_prefix(rows, **args)
    assert [item['id'] for item in result.items] == list(range(5))
    assert result.status == status
    assert result.calibration_id is None
    assert all(item['usefulness_probability'] is None and not item['selection_confident'] for item in result.items)


@pytest.mark.parametrize('scores', [[1., None], [float('nan')], [float('inf')], [True], [0., 1.]])
def test_invalid_or_incomplete_order_cannot_earn_confidence(scores):
    result = select_prefix(_rows(scores), calibration=_calibration(), binding=BINDING, healthy=True)
    assert result.status == 'ranking_invalid'
    assert [item['id'] for item in result.items] == list(range(len(scores)))


def test_platt_extremes_and_isotonic_knots_are_monotonic():
    for calibration in (_calibration(), _calibration(method='platt', coefficients=(2., -1.), probabilities=())):
        values = [calibration.probability(score) for score in [-1e100, -2., 0., .5, 1., 2., 1e100]]
        assert values == sorted(values)
        assert all(0 <= value <= 1 for value in values)


@pytest.mark.parametrize('change', [
    {'fixed_decision_costs': (1., 2., 3., 4.)},
    {'fixed_decision_costs': (2.,)},
    {'coefficients': (1., 0.)},
    {'probabilities': (.9, .1)},
    {'method': 'platt', 'coefficients': (-1., 0.), 'probabilities': ()},
    {'oof_brier': float('nan')},
    {'oof_decision_cost': True},
    {'data_sha256': 'unbound'},
])
def test_invalid_or_nonwinning_calibration_cannot_activate(change):
    with pytest.raises(ValueError):
        _calibration(**change)


def test_receipt_round_trip_preserves_identity_and_rejects_unknown_policy():
    calibration = _calibration()
    payload = json.loads(json.dumps(calibration.to_payload()))
    restored = Calibration.from_payload(payload)
    assert restored == calibration
    assert restored.identity == calibration.identity
    with pytest.raises(ValueError, match='unsupported'):
        Calibration.from_payload(payload | {'policy': 'different selection'})
    with pytest.raises(ValueError, match='fields'):
        Calibration.from_payload(payload | {'override': True})
