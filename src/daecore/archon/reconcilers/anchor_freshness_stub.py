"""AnchorFreshnessReconciler stub for memory-anchor freshness.

Memory Anchors provide the binding lifecycle and refactor classifier; until
then this stub emits ``NOT_OBSERVING`` every cycle (it has no observation
supplier) rather than a dishonest ``IN_SYNC``, while keeping the framework
completeness invariant.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class AnchorFreshnessReconciler(ReconcilerBase):
    reconciler_id = 'AnchorFreshnessReconciler'
    catalog_categories = ('memory_anchors',)
    cadence = ReconcilerCadence.HYBRID

    def evaluate(self) -> ReconcilerEvaluation:
        return self._evaluation(
            ReconcilerState.NOT_OBSERVING,
            detail='stub — no observation supplier until Memory Anchors Core ships',
        )


__all__ = ['AnchorFreshnessReconciler']
