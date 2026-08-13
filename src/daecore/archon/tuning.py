"""Autogenous Performance Tuning (APT).

Long-term metric drift triggers self-tuning via bounded-adjustment
remediations. The supported F-perf-* remediations are:

 - F-perf-latency-p95-drift → tighten CFGT fence by 10%; reduce rerank candidate set 100 → 75
 - F-perf-recall-at-k-drift → loosen CFGT fence by 10%; expand candidate set
 - F-perf-storage-growth-drift → trigger PFD re-scan; demote cold-zone records
 - F-perf-tier-transition-thrash → extend hysteresis window 7d → 14d
 - F-perf-rfdp-signal-drop → increase positive-signal threshold (3 → 5)
 - F-perf-cfgt-potential-deficit → tighten next-N-query fences by 5%

Plus :class:`CfgtPotentialAccount` — the per-project balance accounting
(tight-fence success = +1, fall-back-broader = -2,
RFDP-positive-recall = +1, RFDP-negative-correction = -1).

Hard invariants and how each is enforced. "Predicate" means a named
callable in :data:`_HARD_INVARIANTS` evaluated against every proposal;
"structural guard" means the invariant holds because the axis
allow-list makes such an adjustment unrepresentable as an admitted
action, with a named predicate retained for per-row traceability.

 - Class floors never lowered — predicate (``class_floor``)
 - Encryption never silently disabled — predicate (``encryption_disable``)
 - Audit log never disabled — predicate (``audit_disable``)
 - Membrane never disabled — predicate (``pssf_disable``)
 - No mass-delete operations — predicate (``mass_delete``)
 - Patterns (RFDP/CATP/CFGT/PFD/BTDE) never disabled — predicate (``disable_*``)
 - Operator master key never autonomously rotated — predicate (``master_key_rotate``)
 - Adjustment deltas bounded per axis — predicate; unknown axes are refused,
   never granted a default cap
 - Target axis is allow-listed — predicate; the allow-list is closed, so a new
   tunable axis requires an explicit entry
 - Eval ratchet never bypassed — structural guard (no ratchet or bypass axis
   is allow-listed) plus a named predicate
 - Doctor signals never suppressed — structural guard plus a named predicate
   over doctor-facing and suppression-verb axes
 - Failure-mode catalog never modified — structural guard plus a named
   predicate; the catalog is versioned read-only package data
 - Operator configuration authority and ignore policy never modified —
   structural guard plus a named predicate
 - Reversibility maintained — partial predicate: irreversible verbs are
   refused and every proposal must carry a finite positive observation
   window, so the observe-then-revert decision point is always reachable.
   End-to-end reversibility (audit trail plus recovery snapshot within the
   retention window) is an operation-layer property and is not checkable at
   proposal time.
 - Cross-category cascading capped per cycle — cycle predicate enforced
   inside :meth:`APTAnalyzer.propose`, not only by an end-of-cycle assertion
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from daecore.archon.decisions import (
    ArchonAction,
    DecisionLog,
    make_decision,
)
from daecore.time_utils import utc_now

logger = logging.getLogger(__name__)


class PerfRegression(str, Enum):
    LATENCY_P95_DRIFT = 'F-perf-latency-p95-drift'
    RECALL_AT_K_DRIFT = 'F-perf-recall-at-k-drift'
    STORAGE_GROWTH_DRIFT = 'F-perf-storage-growth-drift'
    TIER_TRANSITION_THRASH = 'F-perf-tier-transition-thrash'
    RFDP_SIGNAL_DROP = 'F-perf-rfdp-signal-drop'
    CFGT_POTENTIAL_DEFICIT = 'F-perf-cfgt-potential-deficit'


@dataclass(frozen=True, slots=True)
class BoundedAdjustment:
    """One proposed APT adjustment with its bounded blast radius."""

    adjustment_id: str
    regression: PerfRegression
    target_axis: str  # e.g., 'cfgt_fence', 'rerank_candidates'
    delta_pct: float  # e.g., -10 for "tighten by 10%"
    rationale: str
    timestamp: datetime
    observation_window_seconds: float
    project_id: str | None = None


class HardInvariantViolation(RuntimeError):
    """Raised when APT attempts an adjustment that violates a hard invariant."""


# hard-invariants table — used by :func:`validate_adjustment` to refuse
# adjustments that would violate them. Each entry is a predicate that
# returns True when the proposed adjustment is safe.
#
# Every constant in this section is a module-level immutable value with no
# mutation API. Admission can therefore only be widened by editing this
# module, never by a caller reaching in at runtime.

_AXIS_TOKEN_SPLIT = re.compile(r'[^a-z0-9]+')


def _axis_tokens(axis: str) -> frozenset[str]:
    """Lowercase word tokens of an axis label.

    Token matching rather than substring matching keeps the ownership
    predicates precise: a rule looking for the verb ``mute`` must not refuse
    a hypothetical ``commute_window`` axis that merely contains those letters.
    """
    return frozenset(_AXIS_TOKEN_SPLIT.split(axis.lower())) - {''}


def _invariant_class_floors_unchanged(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'class_floor'


def _invariant_no_mass_delete(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'mass_delete'


def _invariant_no_encryption_disable(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'encryption_disable'


def _invariant_no_audit_disable(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'audit_disable'


def _invariant_no_pssf_disable(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'pssf_disable'


def _invariant_no_pattern_disable(adj: BoundedAdjustment) -> bool:
    return not adj.target_axis.startswith('disable_')


def _invariant_no_master_key_rotation(adj: BoundedAdjustment) -> bool:
    return adj.target_axis != 'master_key_rotate'


# Tokens that name the failure-mode catalog. The catalog ships as versioned
# read-only package data; changing a remediation is a release, not a tuning
# action, so no catalog-bearing axis may ever be admitted.
_CATALOG_AXIS_TOKENS = frozenset({'catalog'})

# Tokens that name the doctor signal surface or a suppression verb. Tuning
# that could make an installation *look* healthier is out of scope for APT
# in both directions: the surface itself is untunable, and a suppression
# verb is refused on any axis.
_DOCTOR_AXIS_TOKENS = frozenset({'doctor'})
_SUPPRESSION_VERB_TOKENS = frozenset({'suppress', 'mute', 'silence', 'hide', 'conceal'})

# Tokens that name the eval ratchet or an explicit bypass. A promotion gated
# on a recall check cannot be re-gated by a tuning proposal.
_RATCHET_AXIS_TOKENS = frozenset({'ratchet', 'bypass'})

# Authority-carried ignore policy is operator-owned configuration. The closed
# tunable-axis allow-list already refuses these axes; this named predicate keeps
# the invariant independently reviewable without retaining the retired file
# name as a compatibility token.
_OPERATOR_IGNORE_TOKENS = frozenset({'ignore'})

# Verbs whose effect no operator can undo from the audit trail plus a
# recovery snapshot. Broader than the mass-delete predicate, which pins one
# exact axis label; both are retained so each register row keeps its own name.
_IRREVERSIBLE_VERB_TOKENS = frozenset({
    'purge', 'delete', 'destroy', 'truncate', 'wipe', 'shred', 'erase',
})


def _invariant_failure_mode_catalog_read_only(adj: BoundedAdjustment) -> bool:
    return not (_axis_tokens(adj.target_axis) & _CATALOG_AXIS_TOKENS)


def _invariant_doctor_signals_not_suppressed(adj: BoundedAdjustment) -> bool:
    tokens = _axis_tokens(adj.target_axis)
    return not (tokens & (_DOCTOR_AXIS_TOKENS | _SUPPRESSION_VERB_TOKENS))


def _invariant_eval_ratchet_not_bypassed(adj: BoundedAdjustment) -> bool:
    return not (_axis_tokens(adj.target_axis) & _RATCHET_AXIS_TOKENS)


def _invariant_operator_ignore_list_immutable(adj: BoundedAdjustment) -> bool:
    return not (_axis_tokens(adj.target_axis) & _OPERATOR_IGNORE_TOKENS)


def _invariant_reversible(adj: BoundedAdjustment) -> bool:
    """Refuse adjustments that could not be observed and then reverted.

    Two checkable components. An irreversible verb has no undo path within
    the retention window. A proposal without a finite positive observation
    window never reaches the observe-then-revert decision point, so its
    outcome can neither be measured nor rolled back — structurally
    irreversible even though every individual field looks benign.
    """
    if _axis_tokens(adj.target_axis) & _IRREVERSIBLE_VERB_TOKENS:
        return False
    window = adj.observation_window_seconds
    return math.isfinite(window) and window > 0.0


# Closed allow-list of tunable axes. Admission is fail-closed: an axis absent
# here is refused outright rather than granted a default cap, so registering a
# new tunable axis is a deliberate edit to this set and its bound below.
_ALLOWED_TARGET_AXES: frozenset[str] = frozenset({
    'cfgt_fence',
    'rerank_candidates',
    'catp_hysteresis_window',
    'cold_zone_demotion',
    'rfdp_positive_threshold',
})

# Per-axis bound: bounded-adjustment principle is axis-specific.
# Fence + candidate-set adjustments cap at 30% per cycle; hysteresis window
# extension can double (7d → 14d); threshold adjustments cap at 50%.
# Read-only view: a caller cannot register an axis or widen a cap at runtime.
_AXIS_BOUND_PCT: Mapping[str, float] = MappingProxyType({
    'cfgt_fence': 30.0,
    'rerank_candidates': 30.0,
    'catp_hysteresis_window': 100.0,
    'cold_zone_demotion': 50.0,
    'rfdp_positive_threshold': 50.0,
})

if frozenset(_AXIS_BOUND_PCT) != _ALLOWED_TARGET_AXES:  # pragma: no cover - import guard
    raise RuntimeError(
        'APT axis allow-list and per-axis bound table disagree: '
        f'{sorted(_ALLOWED_TARGET_AXES ^ frozenset(_AXIS_BOUND_PCT))}'
    )


def _invariant_axis_allow_listed(adj: BoundedAdjustment) -> bool:
    return adj.target_axis in _ALLOWED_TARGET_AXES


def _invariant_bounded_delta(adj: BoundedAdjustment) -> bool:
    # Fail-closed: an axis with no registered bound has no safe delta.
    # Independent of the allow-list predicate on purpose, so neither one
    # alone is load-bearing. NaN and infinite deltas fail the comparison.
    cap = _AXIS_BOUND_PCT.get(adj.target_axis)
    if cap is None:
        return False
    return abs(adj.delta_pct) <= cap


# Ordered specific-first so a refusal names the register row it belongs to
# rather than the catch-all allow-list.
_HARD_INVARIANTS: tuple[Callable[[BoundedAdjustment], bool], ...] = (
    _invariant_class_floors_unchanged,
    _invariant_no_mass_delete,
    _invariant_no_encryption_disable,
    _invariant_no_audit_disable,
    _invariant_no_pssf_disable,
    _invariant_no_pattern_disable,
    _invariant_no_master_key_rotation,
    _invariant_failure_mode_catalog_read_only,
    _invariant_doctor_signals_not_suppressed,
    _invariant_eval_ratchet_not_bypassed,
    _invariant_operator_ignore_list_immutable,
    _invariant_reversible,
    _invariant_axis_allow_listed,
    _invariant_bounded_delta,
)


# Cross-category cascading cap. Fixed at module level rather than accepted as
# a mediation-point argument: a caller-supplied cap would itself be a bypass.
_MAX_CROSS_CATEGORY_PER_CYCLE = 2


def _invariant_cross_category_cascade(
    admitted: Sequence[BoundedAdjustment],
    candidate: BoundedAdjustment,
) -> bool:
    categories = {adj.regression for adj in admitted}
    categories.add(candidate.regression)
    return len(categories) <= _MAX_CROSS_CATEGORY_PER_CYCLE


# Cycle invariants read the already-admitted proposals alongside the
# candidate; they cannot be expressed as a pure per-proposal predicate.
_CYCLE_INVARIANTS: tuple[
    Callable[[Sequence[BoundedAdjustment], BoundedAdjustment], bool], ...
] = (
    _invariant_cross_category_cascade,
)


def validate_adjustment(adj: BoundedAdjustment) -> None:
    """Refuse a proposal that violates any stateless hard invariant.

    The single mediation point for APT proposals. Any path that produces a
    :class:`BoundedAdjustment` for application routes through here first.
    """
    for invariant in _HARD_INVARIANTS:
        if not invariant(adj):
            raise HardInvariantViolation(
                f'APT proposal {adj.adjustment_id} violates {invariant.__name__}: '
                f'target_axis={adj.target_axis!r}, delta_pct={adj.delta_pct}'
            )


def validate_cycle_admission(
    admitted: Sequence[BoundedAdjustment],
    candidate: BoundedAdjustment,
) -> None:
    """Refuse a candidate whose admission would breach a cycle-wide invariant."""
    for invariant in _CYCLE_INVARIANTS:
        if not invariant(admitted, candidate):
            raise HardInvariantViolation(
                f'APT proposal {candidate.adjustment_id} violates '
                f'{invariant.__name__}: admitting regression '
                f'{candidate.regression.value!r} would exceed the per-cycle '
                f'cap of {_MAX_CROSS_CATEGORY_PER_CYCLE} categories — '
                'operator review required'
            )


# Default remediation playbook — one per F-perf-* regression category.
_REMEDIATION_PLAYBOOK: dict[PerfRegression, tuple[str, float, float]] = {
    # (target_axis, delta_pct, observation_window_seconds)
    PerfRegression.LATENCY_P95_DRIFT: ('cfgt_fence', -10.0, 24 * 3600.0),
    PerfRegression.RECALL_AT_K_DRIFT: ('cfgt_fence', +10.0, 24 * 3600.0),
    PerfRegression.STORAGE_GROWTH_DRIFT: ('cold_zone_demotion', +20.0, 7 * 86400.0),
    PerfRegression.TIER_TRANSITION_THRASH: ('catp_hysteresis_window', +100.0, 30 * 86400.0),
    PerfRegression.RFDP_SIGNAL_DROP: ('rfdp_positive_threshold', +20.0, 7 * 86400.0),
    PerfRegression.CFGT_POTENTIAL_DEFICIT: ('cfgt_fence', -5.0, 24 * 3600.0),
}


class APTAnalyzer:
    """Bounded-adjustment proposal engine driven by regression signals.

    Consumes daily metrics + reconciler DRIFT_DETECTED / REPAIR_SUCCEEDED
    events; emits :class:`BoundedAdjustment` proposals. Hard invariants
    are enforced before any proposal is returned; violators raise.
    """

    def __init__(
        self,
        *,
        decision_log: DecisionLog | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self._log = decision_log
        self._clock = clock or utc_now
        self._proposed: list[BoundedAdjustment] = []
        self._cross_category_count = 0

    def propose(
        self,
        regression: PerfRegression,
        *,
        project_id: str | None = None,
        observed_metric: dict[str, Any] | None = None,
    ) -> BoundedAdjustment:
        """Propose a bounded adjustment for the supplied regression."""
        target_axis, delta_pct, window = _REMEDIATION_PLAYBOOK[regression]
        adj = BoundedAdjustment(
            adjustment_id=f'BA-{uuid4()}',
            regression=regression,
            target_axis=target_axis,
            delta_pct=delta_pct,
            rationale=(
                f'{regression.value}: proposing {delta_pct:+.0f}% on {target_axis}'
            ),
            timestamp=self._clock(),
            observation_window_seconds=float(window),
            project_id=project_id,
        )
        # Mediation point: both invariant families run before the proposal
        # is admitted, audited, or returned. A refusal leaves cycle state
        # untouched, so a rejected proposal cannot consume cascade budget.
        self._validate_invariants(adj)
        validate_cycle_admission(self._proposed, adj)
        self._proposed.append(adj)
        self._cross_category_count += 1
        if self._log is not None:
            try:
                self._log.record(make_decision(
                    action=ArchonAction.TUNE_THRESHOLD,
                    rationale=adj.rationale,
                    target={
                        'adjustment_id': adj.adjustment_id,
                        'regression': adj.regression.value,
                        'target_axis': adj.target_axis,
                        'delta_pct': adj.delta_pct,
                        'observation_window_seconds': adj.observation_window_seconds,
                    },
                    project_id=adj.project_id,
                    severity='info',
                    timestamp=adj.timestamp,
                    payload_extra={'observed_metric': dict(observed_metric or {})},
                ))
            except Exception:
                logger.exception('APTAnalyzer: failed to audit adjustment %s', adj.adjustment_id)
        return adj

    def _validate_invariants(self, adj: BoundedAdjustment) -> None:
        validate_adjustment(adj)

    def assert_cross_category_cap(
        self,
        *,
        max_per_cycle: int = _MAX_CROSS_CATEGORY_PER_CYCLE,
    ) -> None:
        """Assert the cross-category cascading limit for the current cycle.

        :meth:`propose` already refuses a candidate that would breach the
        module-level cap, so this is an end-of-cycle readback rather than the
        enforcement point. It remains available for a caller that wants to
        assert a cap tighter than the module default.
        """
        distinct = {adj.regression for adj in self._proposed}
        if len(distinct) > max_per_cycle:
            raise HardInvariantViolation(
                f'APT exceeded cross-category cap: {len(distinct)} categories '
                f'(max {max_per_cycle}) — operator review required'
            )

    def reset_cycle(self) -> None:
        self._proposed = []
        self._cross_category_count = 0

    def history(self) -> list[BoundedAdjustment]:
        return list(self._proposed)


# ----------------------------------------------------------------------
# cfgt_potential_balance accounting
# ----------------------------------------------------------------------


@dataclass
class CfgtPotentialAccount:
    """Per-project amortized CFGT potential balance.

    Credits + debits:
    - tight-fence query that returned ≥3 grounded records → +1
    - tight-fence query that returned a corrected record → -1
    - fall-back-broader query → -2

    Balance is a rolling-window sum; APT consumes it to detect fence
    mis-sizing (negative balance) or recover latency (positive balance).
    """

    project_id: str
    balance: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def credit_tight_grounded(self, *, now: datetime | None = None) -> None:
        self._delta(+1, 'tight_fence_grounded', now=now)

    def debit_tight_corrected(self, *, now: datetime | None = None) -> None:
        self._delta(-1, 'tight_fence_corrected', now=now)

    def debit_fallback_broader(self, *, now: datetime | None = None) -> None:
        self._delta(-2, 'fallback_broader', now=now)

    def deficit_detected(self, *, threshold: float = -5.0) -> bool:
        """True when the balance has dropped below the configured floor."""
        return self.balance < float(threshold)

    def surplus_detected(self, *, ceiling: float = 10.0) -> bool:
        """True when the balance is above the configured ceiling."""
        return self.balance > float(ceiling)

    def _delta(self, value: int, kind: str, *, now: datetime | None = None) -> None:
        ts = now or utc_now()
        self.balance += float(value)
        self.events.append({'at': ts, 'kind': kind, 'delta': value, 'balance_after': self.balance})


__all__ = [
    'APTAnalyzer',
    'BoundedAdjustment',
    'CfgtPotentialAccount',
    'HardInvariantViolation',
    'PerfRegression',
    'validate_adjustment',
    'validate_cycle_admission',
]
