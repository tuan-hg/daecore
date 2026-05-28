"""FeedbackConsumptionReconciler stub for feedback analytics.

Feedback analytics provide the per-zone scorecards and warmup-flag gating;
until then this stub emits ``IN_SYNC`` every cycle.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class FeedbackConsumptionReconciler(ReconcilerBase):
    reconciler_id = 'FeedbackConsumptionReconciler'
    catalog_categories = ('periodic_feedback',)
    cadence = ReconcilerCadence.HYBRID

    def evaluate(self) -> ReconcilerEvaluation:
        return self._evaluation(
            ReconcilerState.IN_SYNC,
            detail='stub — populated when Periodic Feedback ships',
        )


__all__ = ['FeedbackConsumptionReconciler']
