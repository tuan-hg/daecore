"""SalienceReconciler stub for the Salience efferent engine.

The Salience engine provides the fire matcher and per-rule stats; until
then this stub emits ``IN_SYNC`` every cycle.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class SalienceReconciler(ReconcilerBase):
    reconciler_id = 'SalienceReconciler'
    catalog_categories = ('salience',)
    cadence = ReconcilerCadence.EVENT_DRIVEN

    def evaluate(self) -> ReconcilerEvaluation:
        return self._evaluation(
            ReconcilerState.IN_SYNC,
            detail='stub — populated when the Salience engine ships',
        )


__all__ = ['SalienceReconciler']
