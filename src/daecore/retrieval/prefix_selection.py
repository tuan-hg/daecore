"""Return a strong prefix of the final ranking, with a small explicit fallback.

The score mapping estimates passage relevance, not query answerability or agent
use. One realization-specific threshold selects an unchanged prefix.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib.resources import files

from daecore import read_posture
from daecore.digests import is_sha256

MAX_SELECTED = 20
FALLBACK_RESULTS = 3
# Without calibrated reranker scores nothing estimates relevance, so the
# fusion order is shown deeper, marked unconfirmed and never padded. This is
# outside the calibrated policy: FALLBACK_RESULTS stays its healthy minimum,
# and caps the list when the query embedder did not run, so keyword matching
# alone found the candidates.
UNCONFIRMED_RESULTS = 10
MIN_RESULT_USEFULNESS = 0.75
FIXED_DEPTHS = (3, 5, 10, 20)
SELECTOR_POLICY = 'relevance-threshold'


@lru_cache(maxsize=1)
def selector_policy_sha256() -> str:
    """Bind release data to the decision contract, independent of source packaging."""
    contract = {
        'schema': 1, 'policy': SELECTOR_POLICY, 'mapping': 'sigmoid(slope*score+intercept)',
        'minimum_usefulness': MIN_RESULT_USEFULNESS, 'minimum_results': FALLBACK_RESULTS,
        'maximum_results': MAX_SELECTED, 'order': 'unchanged-prefix',
        'confidence': 'per-item-threshold', 'empty': 'no-candidates',
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def calibrated_probability(score: float, *, coefficients: tuple[float, float]) -> float:
    """The same monotonic logistic mapping used in evaluation and serving."""
    if not _finite(score):
        raise ValueError('calibration requires a finite reranker score')
    slope, intercept = coefficients
    value = slope * score + intercept
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


@dataclass(frozen=True)
class CalibrationBinding:
    model_sha256: str
    runtime_sha256: str
    pipeline_sha256: str

    def __post_init__(self) -> None:
        if not all(is_sha256(value) for value in asdict(self).values()):
            raise ValueError('calibration requires exact model, runtime and pipeline digests')


@dataclass(frozen=True)
class Calibration:
    """A measured score mapping; evaluation outcomes belong in its report."""

    binding: CalibrationBinding
    data_sha256: str
    coefficients: tuple[float, float]
    policy_sha256: str = field(default_factory=selector_policy_sha256)

    def __post_init__(self) -> None:
        if not isinstance(self.binding, CalibrationBinding) or not is_sha256(self.data_sha256):
            raise ValueError('calibration identity is incomplete')
        if self.policy_sha256 != selector_policy_sha256():
            raise ValueError('calibration belongs to a different selector policy')
        if (not isinstance(self.coefficients, tuple) or len(self.coefficients) != 2
                or not all(_finite(value) for value in self.coefficients) or self.coefficients[0] <= 0):
            raise ValueError('calibration requires a finite positive slope and finite intercept')

    def probability(self, score: float) -> float:
        return calibrated_probability(score, coefficients=self.coefficients)

    def to_payload(self) -> dict:
        return {'schema': 3, 'policy': SELECTOR_POLICY, **asdict(self)}

    @property
    def identity(self) -> str:
        payload = json.dumps(self.to_payload(), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    @classmethod
    def from_payload(cls, payload: object) -> Calibration:
        if not isinstance(payload, dict) or set(payload) != {
            'schema', 'policy', 'binding', 'data_sha256', 'coefficients', 'policy_sha256',
        }:
            raise ValueError('invalid calibration receipt fields')
        if type(payload['schema']) is not int or payload['schema'] != 3 or payload['policy'] != SELECTOR_POLICY:
            raise ValueError('unsupported calibration receipt')
        try:
            return cls(
                binding=CalibrationBinding(**payload['binding']), data_sha256=payload['data_sha256'],
                coefficients=tuple(payload['coefficients']), policy_sha256=payload['policy_sha256'],
            )
        except (TypeError, KeyError) as exc:
            raise ValueError('malformed calibration receipt') from exc


@dataclass(frozen=True)
class CalibrationCatalog:
    """Release mappings for distinct, exactly bound serving realizations."""

    calibrations: tuple[Calibration, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.calibrations, tuple) or not self.calibrations or any(
            not isinstance(value, Calibration) for value in self.calibrations
        ):
            raise ValueError('a calibration catalog requires measured mappings')
        bindings = [value.binding for value in self.calibrations]
        if len(set(bindings)) != len(bindings):
            raise ValueError('duplicate calibration binding')

    def for_binding(self, binding: CalibrationBinding) -> Calibration | None:
        return next((value for value in self.calibrations if value.binding == binding), None)

    def to_payload(self) -> dict:
        ordered = sorted(self.calibrations, key=lambda value: (
            value.binding.model_sha256, value.binding.runtime_sha256, value.binding.pipeline_sha256,
        ))
        return {'schema': 1, 'calibrations': [value.to_payload() for value in ordered]}

    @classmethod
    def from_payload(cls, payload: object) -> CalibrationCatalog:
        if (not isinstance(payload, dict) or set(payload) != {'schema', 'calibrations'}
                or type(payload['schema']) is not int or payload['schema'] != 1
                or not isinstance(payload['calibrations'], list)):
            raise ValueError('invalid calibration catalog')
        return cls(tuple(Calibration.from_payload(value) for value in payload['calibrations']))


class CalibrationRejectedError(ValueError):
    """A present release asset could not establish its declared calibration."""


@lru_cache(maxsize=1)
def _registered_calibrations() -> CalibrationCatalog | None:
    """Cache immutable valid/absent package data; exceptions remain retryable."""
    try:
        payload = json.loads(files('daecore').joinpath('data/rerank_calibration.json').read_text(encoding='utf-8'))
        return CalibrationCatalog.from_payload(payload)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError) as exc:
        reason = f'Packaged relevance calibration rejected: {exc}'
        if not read_posture.active():
            logging.getLogger(__name__).warning(reason)
        raise CalibrationRejectedError(reason) from exc


def calibration_status() -> dict:
    """Inspect the package without constructing any inference session."""
    try:
        catalog = _registered_calibrations()
    except CalibrationRejectedError as exc:
        return {'status': 'rejected', 'reason': str(exc)}
    return {'status': 'not_packaged' if catalog is None else 'loaded',
            'mappings': 0 if catalog is None else len(catalog.calibrations)}


def registered_calibration(binding: CalibrationBinding | None) -> Calibration | None:
    if binding is None:
        return None
    catalog = _registered_calibrations()
    return catalog.for_binding(binding) if catalog is not None else None


@dataclass(frozen=True)
class SelectedPrefix:
    items: tuple[dict, ...]
    status: str
    calibration_id: str | None = None
    estimated_precision: float | None = None
    # None means the limit did not bind; zero means it bound without a
    # confirmed qualifying tail in this candidate pool. Never a store count.
    omitted_qualifying: int | None = None

    @property
    def confident(self) -> bool:
        return self.status == 'confident'

    def metadata(self) -> dict:
        return {
            'policy': SELECTOR_POLICY, 'status': self.status, 'depth': len(self.items),
            'calibration_id': self.calibration_id, 'estimated_precision': self.estimated_precision,
        }


def prefix_depth(probabilities: list[float]) -> int:
    """Count the qualifying prefix; the caller applies the minimum delivery size."""
    if (not all(_finite(p) and 0 <= p <= 1 for p in probabilities)
            or any(a < b for a, b in zip(probabilities, probabilities[1:], strict=False))):
        raise ValueError('selection requires descending probabilities within zero and one')
    return next((rank for rank, p in enumerate(probabilities[:MAX_SELECTED])
                 if p < MIN_RESULT_USEFULNESS), min(MAX_SELECTED, len(probabilities)))


def select_prefix(
    ranked: list[dict], *, calibration: Calibration | None,
    binding: CalibrationBinding | None, healthy: bool, calibration_error: str | None = None,
    limit: int = MAX_SELECTED, fixed: bool = False, reranker_configured: bool = True,
    lexical_only: bool = False,
) -> SelectedPrefix:
    """Select without sorting, mutating inputs or trusting partial rerank scores.

    A reader may request a lower delivery ceiling within the qualified policy;
    this changes neither the score mapping nor the relevance threshold. With
    reranking turned off, fusion order is served by design, which is named
    apart from a reranker that should have served and did not. An unconfirmed
    selection of candidates that keyword matching alone found (``lexical_only``)
    returns only the fallback size.

    A ``fixed`` limit is the number the user chose: that many return whenever
    that many were found, whatever their estimated relevance and even when it is
    unconfirmed. Each item still says whether it met the threshold.
    """
    if type(limit) is not int or not FALLBACK_RESULTS <= limit <= MAX_SELECTED:
        raise ValueError(f'selection limit must be between {FALLBACK_RESULTS} and {MAX_SELECTED}')
    fewest = limit if fixed else FALLBACK_RESULTS
    if not ranked:
        return SelectedPrefix((), 'no_candidates')
    status = None
    if not reranker_configured:
        status = 'reranker_not_configured'
    elif not healthy:
        status = 'ranking_degraded'
    elif calibration_error:
        status = 'calibration_rejected'
    elif calibration is None:
        status = 'calibration_unavailable'
    elif binding != calibration.binding:
        status = 'calibration_rejected'
    scores = [item.get('rerank_score') for item in ranked]
    if status is None and (
        not all(_finite(score) for score in scores)
        or any(a < b for a, b in zip(scores, scores[1:], strict=False))
    ):
        status = 'ranking_invalid'
    if status is not None:
        depth = fewest if lexical_only else max(fewest, UNCONFIRMED_RESULTS)
        return SelectedPrefix(tuple({**item, 'usefulness_probability': None, 'selection_confident': False}
                                    for item in ranked[:min(limit, depth)]), status)
    probabilities = [calibration.probability(score) for score in scores[:limit]]
    selected = prefix_depth(probabilities)
    confident = selected > 0
    depth = min(len(ranked), max(fewest, selected))
    return SelectedPrefix(
        tuple({**item, 'usefulness_probability': probabilities[i],
               'selection_confident': i < selected} for i, item in enumerate(ranked[:depth])),
        'confident' if confident else 'low_confidence_best_available',
        calibration.identity, math.fsum(probabilities[:depth]) / depth,
        (sum(calibration.probability(score) >= MIN_RESULT_USEFULNESS
             for score in scores[limit:]) if selected == limit else None),
    )
