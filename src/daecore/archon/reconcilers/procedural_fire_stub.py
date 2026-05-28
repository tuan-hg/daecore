"""ProceduralFireReconciler stub for procedural-memory signals.

Procedural Memory provides the fire matcher and per-rule stats; until
then this stub emits ``IN_SYNC`` every cycle.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class ProceduralFireReconciler(ReconcilerBase):
    reconciler_id = 'ProceduralFireReconciler'
    catalog_categories = ('procedural_memory',)
    cadence = ReconcilerCadence.EVENT_DRIVEN

    def evaluate(self) -> ReconcilerEvaluation:
        return self._evaluation(
            ReconcilerState.IN_SYNC,
            detail='stub — populated when Procedural Memory v1 ships',
        )


__all__ = ['ProceduralFireReconciler']
