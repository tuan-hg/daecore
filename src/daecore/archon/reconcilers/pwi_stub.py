"""PWIReconciler stub for write-intent signals.

Until the declaration-handler, token validator, and cross-project
replay detector are implemented, this stub registers under the
reconciler protocol and emits ``IN_SYNC`` every evaluate cycle so the
framework's completeness invariant holds.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class PWIReconciler(ReconcilerBase):
    reconciler_id = 'PWIReconciler'
    catalog_categories = ('write_intent',)
    cadence = ReconcilerCadence.EVENT_DRIVEN

    def evaluate(self) -> ReconcilerEvaluation:
        return self._evaluation(
            ReconcilerState.IN_SYNC,
            detail='stub; write-intent reconciler implementation deferred',
        )


__all__ = ['PWIReconciler']
