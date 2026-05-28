"""BiTemporalSkewReconciler — promotes the prior stub into the framework.

Wraps the existing rule-based detector
:func:`bi_temporal_skew_stub.reconcile_bi_temporal_skew` so the broader
reconciler framework can iterate it like any other reconciler.

Skew remediation policy is deferred to the multi-machine sync phase;
this reconciler currently surfaces the condition and returns
``REPAIR_BLOCKED_EXTERNAL`` for cross-machine restores that produce
future-valid records.
"""
from __future__ import annotations

from typing import Any

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)
from daecore.archon.reconcilers.bi_temporal_skew_stub import (
    reconcile_bi_temporal_skew,
)


class BiTemporalSkewReconciler(ReconcilerBase):
    reconciler_id = 'BiTemporalSkewReconciler'
    catalog_categories = ('schema_migration', 'archon_bus')
    cadence = ReconcilerCadence.HYBRID

    def __init__(self, candidate_records: list[dict[str, Any]] | None = None):
        self._candidates = list(candidate_records or [])

    def add_candidate(self, record: dict[str, Any]) -> None:
        """Enqueue a record for the next evaluate cycle."""
        self._candidates.append(dict(record))

    def evaluate(self) -> ReconcilerEvaluation:
        # No candidates → IN_SYNC.
        if not self._candidates:
            return self._evaluation(
                ReconcilerState.IN_SYNC,
                detail='no bi-temporal candidates queued for review',
            )
        skewed: list[dict[str, Any]] = []
        for record in self._candidates:
            verdict = reconcile_bi_temporal_skew(record)
            if verdict.get('status') == 'operator_review':
                skewed.append({
                    'record_id': verdict.get('record_id'),
                    'reason': verdict.get('reason'),
                })
        # Drain the candidate queue: each evaluate processes the
        # snapshot once. Future cross-machine sync will keep a durable
        # queue; v1 leaves remediation to the operator review-queue.
        self._candidates = []
        if not skewed:
            return self._evaluation(
                ReconcilerState.IN_SYNC,
                detail='candidates evaluated; no skew detected',
            )
        return self._evaluation(
            ReconcilerState.REPAIR_BLOCKED_EXTERNAL,
            drift_evidence={'skewed_records': skewed},
            detail=(
                f'{len(skewed)} record(s) carry valid_at < observed_at skew; '
                f'remediation deferred to multi-machine sync policy'
            ),
        )


__all__ = ['BiTemporalSkewReconciler']
