"""FeedbackConsumptionReconciler stub for feedback analytics.

Feedback analytics provide the per-zone scorecards and warmup-flag gating;
until then this stub emits ``NOT_OBSERVING`` every cycle (it has no observation
supplier) rather than a dishonest ``IN_SYNC``.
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
            ReconcilerState.NOT_OBSERVING,
            detail='stub — no observation supplier until Periodic Feedback ships',
        )


__all__ = ['FeedbackConsumptionReconciler']
