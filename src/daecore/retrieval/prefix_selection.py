"""Choose a prefix of the final ranking using a qualified usefulness mapping.

Calibration changes how much evidence is returned, never its order. Receipts
bind the model bytes, runtime realization and retrieval contract; a different
provider or candidate policy cannot inherit another experiment's confidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal

MAX_SELECTED = 20
WEAK_RETURN_COST = 0.25
FIXED_DEPTHS = (3, 5, 10, 20)
SELECTOR_POLICY = 'usefulness-prefix'


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def calibrated_probability(score: float, *, method: str, coefficients: tuple[float, ...],
                           probabilities: tuple[float, ...]) -> float:
    """The single score mapping used for held-out evaluation and serving."""
    if not _finite(score):
        raise ValueError('calibration requires a finite reranker score')
    if method == 'platt':
        slope, intercept = coefficients
        value = slope * score + intercept
        if value >= 0:
            return 1 / (1 + math.exp(-value))
        exponential = math.exp(value)
        return exponential / (1 + exponential)
    right = bisect_right(coefficients, score)
    if right == 0:
        return probabilities[0]
    if right == len(coefficients):
        return probabilities[-1]
    left = right - 1
    fraction = (score - coefficients[left]) / (
        coefficients[right] - coefficients[left]
    )
    return probabilities[left] + fraction * (
        probabilities[right] - probabilities[left]
    )


@dataclass(frozen=True)
class CalibrationBinding:
    model_sha256: str
    runtime_sha256: str
    pipeline_sha256: str

    def __post_init__(self) -> None:
        if not all(_digest(value) for value in asdict(self).values()):
            raise ValueError('calibration requires exact model, runtime and pipeline digests')


@dataclass(frozen=True)
class Calibration:
    binding: CalibrationBinding
    data_sha256: str
    method: Literal['platt', 'isotonic']
    # Platt: (nonnegative slope, intercept). Isotonic: increasing score knots
    # with nondecreasing probabilities, interpolated just as during fitting.
    coefficients: tuple[float, ...]
    probabilities: tuple[float, ...]
    oof_brier: float
    oof_decision_cost: float
    fixed_decision_costs: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.binding, CalibrationBinding) or not _digest(self.data_sha256):
            raise ValueError('calibration identity is incomplete')
        if not isinstance(self.coefficients, tuple) or not isinstance(self.probabilities, tuple):
            raise ValueError('calibration parameters must be immutable')
        if not isinstance(self.fixed_decision_costs, tuple):
            raise ValueError('calibration qualification must be immutable')
        numbers = (*self.coefficients, *self.probabilities, self.oof_brier,
                   self.oof_decision_cost, *self.fixed_decision_costs)
        if not all(_finite(value) for value in numbers):
            raise ValueError('calibration parameters and metrics must be finite numbers')
        if self.method == 'platt':
            if len(self.coefficients) != 2 or self.coefficients[0] < 0 or self.probabilities:
                raise ValueError('Platt calibration requires a nonnegative slope and intercept')
        elif self.method == 'isotonic':
            if not self.coefficients or len(self.coefficients) != len(self.probabilities):
                raise ValueError('isotonic calibration requires paired score and probability knots')
            if any(a >= b for a, b in zip(self.coefficients, self.coefficients[1:], strict=False)):
                raise ValueError('isotonic score knots must increase')
            if any(a > b for a, b in zip(self.probabilities, self.probabilities[1:], strict=False)):
                raise ValueError('isotonic probabilities must not decrease')
            if not all(0 <= p <= 1 for p in self.probabilities):
                raise ValueError('calibrated probabilities must be within zero and one')
        else:
            raise ValueError('unknown calibration method')
        if not 0 <= self.oof_brier <= 1 or self.oof_decision_cost < 0:
            raise ValueError('calibration qualification metrics are invalid')
        if len(self.fixed_decision_costs) != len(FIXED_DEPTHS) or any(
            value < 0 for value in self.fixed_decision_costs
        ):
            raise ValueError('qualification requires costs for fixed depths 3, 5, 10 and 20')
        if self.oof_decision_cost >= min(self.fixed_decision_costs):
            raise ValueError('adaptive selection did not beat every fixed-depth baseline')

    def probability(self, score: float) -> float:
        return calibrated_probability(score, method=self.method, coefficients=self.coefficients,
                                      probabilities=self.probabilities)

    def to_payload(self) -> dict:
        return {'schema': 1, 'policy': SELECTOR_POLICY, **asdict(self)}

    @property
    def identity(self) -> str:
        payload = json.dumps(self.to_payload(), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    @classmethod
    def from_payload(cls, payload: object) -> Calibration:
        if not isinstance(payload, dict) or set(payload) != {
            'schema', 'policy', 'binding', 'data_sha256', 'method', 'coefficients',
            'probabilities', 'oof_brier', 'oof_decision_cost', 'fixed_decision_costs',
        }:
            raise ValueError('invalid calibration receipt fields')
        if type(payload['schema']) is not int or payload['schema'] != 1 or payload['policy'] != SELECTOR_POLICY:
            raise ValueError('unsupported calibration receipt')
        try:
            binding = CalibrationBinding(**payload['binding'])
            return cls(
                binding=binding, data_sha256=payload['data_sha256'], method=payload['method'],
                coefficients=tuple(payload['coefficients']), probabilities=tuple(payload['probabilities']),
                oof_brier=payload['oof_brier'], oof_decision_cost=payload['oof_decision_cost'],
                fixed_decision_costs=tuple(payload['fixed_decision_costs']),
            )
        except (TypeError, KeyError) as exc:
            raise ValueError('malformed calibration receipt') from exc


@lru_cache(maxsize=1)
def registered_calibration() -> Calibration | None:
    """Read the release's immutable qualification once, never an operator override.

    The file is absent until a calibration wins its qualification. Missing or
    invalid evidence disables confidence; mismatched bindings are refused by
    the selector. Candidate and installed packages own separate cached reads.
    """
    try:
        payload = json.loads(files('daecore').joinpath('data/rerank_calibration.json').read_text(encoding='utf-8'))
        return Calibration.from_payload(payload)
    except (OSError, ValueError, TypeError):
        return None


@dataclass(frozen=True)
class SelectedPrefix:
    items: tuple[dict, ...]
    status: str
    calibration_id: str | None = None
    utility: float | None = None

    @property
    def confident(self) -> bool:
        return self.status == 'confident'

    def metadata(self) -> dict:
        return {
            'policy': SELECTOR_POLICY, 'status': self.status, 'depth': len(self.items),
            'calibration_id': self.calibration_id, 'utility': self.utility,
        }


def prefix_depth(probabilities: list[float]) -> tuple[int, float]:
    """Utility-optimal depth before the low-confidence top-three fallback."""
    if not all(_finite(p) and 0 <= p <= 1 for p in probabilities):
        raise ValueError('selection requires probabilities within zero and one')
    best_depth, best_utility = 0, 0.0
    increments = []
    for depth, probability in enumerate(probabilities[:MAX_SELECTED], start=1):
        increments.append(probability - WEAK_RETURN_COST)
        utility = math.fsum(increments)
        if utility > best_utility:
            best_depth, best_utility = depth, utility
    return best_depth, best_utility


def select_prefix(
    ranked: list[dict], *, calibration: Calibration | None,
    binding: CalibrationBinding | None, healthy: bool,
) -> SelectedPrefix:
    """Select without sorting, mutating inputs or trusting partial rerank scores."""
    if not ranked:
        return SelectedPrefix((), 'no_candidates')
    status = None
    if not healthy:
        status = 'ranking_degraded'
    elif calibration is None:
        status = 'calibration_unavailable'
    elif binding != calibration.binding:
        status = 'calibration_mismatch'
    scores = [item.get('rerank_score') for item in ranked]
    if status is None and (
        not all(_finite(score) for score in scores)
        or any(a < b for a, b in zip(scores, scores[1:], strict=False))
    ):
        status = 'ranking_invalid'
    if status is not None:
        return SelectedPrefix(tuple({**item, 'usefulness_probability': None,
                                     'selection_confident': False} for item in ranked[:5]), status)

    probabilities = [calibration.probability(score) for score in scores[:MAX_SELECTED]]
    best_depth, best_utility = prefix_depth(probabilities)
    confident = best_depth > 0
    depth = best_depth if confident else min(3, len(ranked))
    return SelectedPrefix(
        tuple({**item, 'usefulness_probability': probabilities[i],
               'selection_confident': confident} for i, item in enumerate(ranked[:depth])),
        'confident' if confident else 'low_confidence_best_available',
        calibration.identity, best_utility,
    )
