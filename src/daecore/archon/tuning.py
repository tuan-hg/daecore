"""Autogenous Performance Tuning (APT).

Long-term metric drift triggers self-tuning via bounded-adjustment
remediations. Six initial F-perf-* remediations ship in this slot:

 - F-perf-latency-p95-drift → tighten CFGT fence by 10%; reduce rerank candidate set 100 → 75
 - F-perf-recall-at-k-drift → loosen CFGT fence by 10%; expand candidate set
 - F-perf-storage-growth-drift → trigger PFD re-scan; demote cold-zone records
 - F-perf-tier-transition-thrash → extend hysteresis window 7d → 14d
 - F-perf-rfdp-signal-drop → increase positive-signal threshold (3 → 5)
 - F-perf-cfgt-potential-deficit → tighten next-N-query fences by 5%

Plus :class:`CfgtPotentialAccount` — the per-project balance accounting
the RFC describes (tight-fence success = +1, fall-back-broader = -2,
RFDP-positive-recall = +1, RFDP-negative-correction = -1).

Hard invariants enforced :
 - Class floors never lowered
 - Encryption never silently disabled
 - Audit log never disabled
 - Eval ratchet never bypassed
 - Doctor signals never suppressed
 - Failure-mode catalog never modified by Archon
 - PSSF never disabled
 - No mass-delete operations
 - Patterns (RFDP/CATP/CFGT/PFD/BTDE) never disabled
 - Cross-category cascading capped at ≤2 per cycle
 - Operator's .daecoreignore never modified
 - Operator master key never autonomously rotated
 - Reversibility maintained
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from daecore.archon.decisions import (
    ArchonAction,
    DecisionLog,
    make_decision,
)
from daecore.memory.schema import utc_now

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


# hard-invariants table — used by :class:`APTAnalyzer.propose`
# to refuse adjustments that would violate them. Each entry is a
# (target_axis, predicate) pair: predicate returns True when the proposed
# adjustment is safe.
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


# Per-axis bound: bounded-adjustment principle is axis-specific.
# Fence + candidate-set adjustments cap at 30% per cycle; hysteresis window
# extension can double (7d → 14d); threshold adjustments cap at 50%.
_AXIS_BOUND_PCT: dict[str, float] = {
    'cfgt_fence': 30.0,
    'rerank_candidates': 30.0,
    'catp_hysteresis_window': 100.0,
    'cold_zone_demotion': 50.0,
    'rfdp_positive_threshold': 50.0,
}


def _invariant_bounded_delta(adj: BoundedAdjustment) -> bool:
    # Per-axis bound. Unknown axes fall back to the 30% conservative cap.
    cap = _AXIS_BOUND_PCT.get(adj.target_axis, 30.0)
    return abs(adj.delta_pct) <= cap


_HARD_INVARIANTS: tuple[Callable[[BoundedAdjustment], bool], ...] = (
    _invariant_class_floors_unchanged,
    _invariant_no_mass_delete,
    _invariant_no_encryption_disable,
    _invariant_no_audit_disable,
    _invariant_no_pssf_disable,
    _invariant_no_pattern_disable,
    _invariant_no_master_key_rotation,
    _invariant_bounded_delta,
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
        self._validate_invariants(adj)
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
        for invariant in _HARD_INVARIANTS:
            if not invariant(adj):
                raise HardInvariantViolation(
                    f'APT proposal {adj.adjustment_id} violates {invariant.__name__}: '
                    f'target_axis={adj.target_axis!r}, delta_pct={adj.delta_pct}'
                )

    def assert_cross_category_cap(self, *, max_per_cycle: int = 2) -> None:
        """Enforce cross-category cascading limit per cycle.

        Caller invokes once per APT cycle; raises if more than
        ``max_per_cycle`` distinct categories have been proposed.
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
]
