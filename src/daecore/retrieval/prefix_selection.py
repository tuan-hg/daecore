"""Select a ranked prefix and separate close matches from confident results."""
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
# Keyword-only fallback stays at three even when the reranker is unavailable.
UNCONFIRMED_RESULTS = 10
MIN_RESULT_USEFULNESS = 0.75
EXTENSION_FLOOR = 0.50
MAX_ADJACENT_DROP = 0.05
AUTOMATIC_EXTRA = 2
OPTIONAL_EXTRA = 3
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
        'extension': {'anchor': 'after-minimum', 'floor': EXTENSION_FLOOR, 'adjacent_drop': MAX_ADJACENT_DROP,
                      'automatic': AUTOMATIC_EXTRA, 'optional': OPTIONAL_EXTRA},
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _valid_coefficients(pair) -> bool:
    return isinstance(pair, tuple) and len(pair) == 2 and all(map(_finite, pair)) and pair[0] > 0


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
        if not _valid_coefficients(self.coefficients):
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
        if not _valid_mapping_version(payload):
            raise ValueError('unsupported calibration receipt')
        try:
            return cls(
                binding=CalibrationBinding(**payload['binding']), data_sha256=payload['data_sha256'],
                coefficients=tuple(payload['coefficients']), policy_sha256=payload['policy_sha256'],
            )
        except (TypeError, KeyError) as exc:
            raise ValueError('malformed calibration receipt') from exc


def _valid_mapping_version(payload):
    return type(payload['schema']) is int and payload['schema'] == 3 and payload['policy'] == SELECTOR_POLICY


def _catalog_entries(payload):
    if not isinstance(payload, dict) or set(payload) != {'schema', 'calibrations'}:
        raise ValueError('invalid calibration catalog')
    if type(payload['schema']) is not int or payload['schema'] != 1:
        raise ValueError('invalid calibration catalog')
    return payload['calibrations']


@dataclass(frozen=True)
class CalibrationCatalog:
    """Release mappings for distinct, exactly bound serving realizations."""

    calibrations: tuple[Calibration, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.calibrations, tuple) or not self.calibrations:
            raise ValueError('a calibration catalog requires measured mappings')
        if not all(isinstance(value, Calibration) for value in self.calibrations):
            raise ValueError('a calibration catalog requires measured mappings')
        if len({value.binding for value in self.calibrations}) != len(self.calibrations):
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
        entries = _catalog_entries(payload)
        if not isinstance(entries, list):
            raise ValueError('invalid calibration catalog')
        return cls(tuple(Calibration.from_payload(value) for value in entries))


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
    expansion: tuple[dict, ...] = ()

    @property
    def confident(self) -> bool:
        return self.status == 'confident'

    def metadata(self) -> dict:
        return {
            'policy': SELECTOR_POLICY, 'status': self.status, 'depth': len(self.items),
            'calibration_id': self.calibration_id, 'estimated_precision': self.estimated_precision,
        }


def _descending(values) -> bool:
    return all(a >= b for a, b in zip(values, values[1:], strict=False))


def _probability(value) -> bool:
    return _finite(value) and 0 <= value <= 1


def prefix_depth(probabilities: list[float]) -> int:
    """Count the confident prefix. Neither minimum fill nor expansion earns confidence."""
    if not all(map(_probability, probabilities)) or not _descending(probabilities):
        raise ValueError('selection requires descending probabilities within zero and one')
    return next((i for i, p in enumerate(probabilities[:MAX_SELECTED]) if p < MIN_RESULT_USEFULNESS),
                min(MAX_SELECTED, len(probabilities)))


def _extension_end(probabilities, start):
    end = min(len(probabilities), start + AUTOMATIC_EXTRA + OPTIONAL_EXTRA)
    for i in range(start, end):
        # Absorb roundoff from the logistic mapping at the inclusive five-point boundary.
        if probabilities[i] < EXTENSION_FLOOR or probabilities[i - 1] - probabilities[i] > MAX_ADJACENT_DROP + 1e-15:
            return i
    return end


@dataclass(frozen=True, slots=True)
class SelectionDepths:
    """Exclusive ends of the confident, delivered and optionally available prefixes."""

    qualified: int
    delivered: int
    available: int


def selection_depths(probabilities: list[float], *, fixed: bool = False) -> SelectionDepths:
    """Use the same decision for serving and measurement, after the caller's limit."""
    qualified = prefix_depth(probabilities)
    capped = probabilities[:MAX_SELECTED]
    if fixed:
        return SelectionDepths(qualified, len(capped), len(capped))
    base = min(len(capped), max(FALLBACK_RESULTS, qualified))
    end = _extension_end(capped, base)
    return SelectionDepths(qualified, min(end, base + AUTOMATIC_EXTRA), end)


def _calibrated(ranked, calibration, limit, fixed):
    probabilities = [calibration.probability(item['rerank_score']) for item in ranked[:limit]]
    depths = selection_depths(probabilities, fixed=fixed)
    qualified, depth, end = depths.qualified, depths.delivered, depths.available
    items = tuple({**ranked[i], 'usefulness_probability': probabilities[i], 'selection_confident': i < qualified}
                  for i in range(end))
    omitted = None
    if qualified == limit:
        omitted = sum(calibration.probability(item['rerank_score']) >= MIN_RESULT_USEFULNESS for item in ranked[limit:])
    return SelectedPrefix(
        items[:depth], 'confident' if qualified else 'low_confidence_best_available',
        calibration.identity, math.fsum(probabilities[:depth]) / depth, omitted, items[depth:],
    )


def _ranking_failure(configured, healthy, calibration_error, calibration):
    if not configured:
        return 'reranker_not_configured'
    if not healthy:
        return 'ranking_degraded'
    if calibration_error:
        return 'calibration_rejected'
    if calibration is None:
        return 'calibration_unavailable'
    return None


def _score_failure(ranked, binding, calibration):
    if binding != calibration.binding:
        return 'calibration_rejected'
    scores = [item.get('rerank_score') for item in ranked]
    if not all(map(_finite, scores)) or not _descending(scores):
        return 'ranking_invalid'
    return None


def select_prefix(
    ranked: list[dict], *, calibration: Calibration | None,
    binding: CalibrationBinding | None, healthy: bool, calibration_error: str | None = None,
    limit: int = MAX_SELECTED, fixed: bool = False, reranker_configured: bool = True,
    lexical_only: bool = False,
) -> SelectedPrefix:
    """Keep order and per-item confidence. Fixed counts bypass adaptive delivery."""
    if type(limit) is not int or not FALLBACK_RESULTS <= limit <= MAX_SELECTED:
        raise ValueError(f'selection limit must be between {FALLBACK_RESULTS} and {MAX_SELECTED}')
    if not ranked:
        return SelectedPrefix((), 'no_candidates')
    status = _ranking_failure(reranker_configured, healthy, calibration_error, calibration)
    if status is None:
        status = _score_failure(ranked, binding, calibration)
    if status is None:
        return _calibrated(ranked, calibration, limit, fixed)
    depth = FALLBACK_RESULTS if lexical_only else UNCONFIRMED_RESULTS
    count = limit if fixed else min(limit, depth)
    return SelectedPrefix(tuple({**item, 'usefulness_probability': None, 'selection_confident': False}
                                for item in ranked[:count]), status)
