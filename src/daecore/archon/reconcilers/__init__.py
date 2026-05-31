"""Archon reconciler framework + v1 reconciler set.

Nine reconcilers register on the framework:

  * Fully populated: :class:`DoctorSignalReconciler`,
    :class:`ChainIntegrityReconciler`, :class:`SalienceReconciler`.
  * Wrapper retrofits over pre-existing mechanisms:
    :class:`EncryptionReconciler` (encrypted-store doctor checks),
    :class:`EventSchemaReconciler` (semantic conventions).
  * Promotion of the bi-temporal stub: :class:`BiTemporalSkewReconciler`.
  * Stubs awaiting native implementations: :class:`PWIReconciler`,
    :class:`AnchorFreshnessReconciler`, :class:`FeedbackConsumptionReconciler`.
"""
from __future__ import annotations

from daecore.archon.reconcilers._base import (
    DriftEvent,
    Reconciler,
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerRegistry,
    ReconcilerState,
    subscribe_reconciler_audit,
)
from daecore.archon.reconcilers.anchor_freshness_stub import AnchorFreshnessReconciler
from daecore.archon.reconcilers.bi_temporal_skew import BiTemporalSkewReconciler
from daecore.archon.reconcilers.bi_temporal_skew_stub import reconcile_bi_temporal_skew
from daecore.archon.reconcilers.chain_integrity import ChainIntegrityReconciler
from daecore.archon.reconcilers.doctor_signal import (
    DoctorFindingSnapshot,
    DoctorSignalReconciler,
)
from daecore.archon.reconcilers.encryption import EncryptionReconciler
from daecore.archon.reconcilers.event_schema import EventSchemaReconciler
from daecore.archon.reconcilers.feedback_consumption_stub import FeedbackConsumptionReconciler
from daecore.archon.reconcilers.pwi_stub import PWIReconciler
from daecore.archon.reconcilers.salience import SalienceReconciler


def build_default_registry(bus=None) -> ReconcilerRegistry:
    """Build a :class:`ReconcilerRegistry` populated with all 9 v1 reconcilers.

    Daemon startup calls this; tests can construct the registry directly
    for finer-grained assertions.
    """
    registry = ReconcilerRegistry(bus=bus)
    # Fully populated.
    registry.register(DoctorSignalReconciler())
    registry.register(ChainIntegrityReconciler())
    # Wrapper retrofits.
    registry.register(EncryptionReconciler())
    registry.register(EventSchemaReconciler())
    # Promotion from the bi-temporal stub.
    registry.register(BiTemporalSkewReconciler())
    # Stubs awaiting native implementations.
    registry.register(PWIReconciler())
    registry.register(AnchorFreshnessReconciler())
    registry.register(FeedbackConsumptionReconciler())
    # Native hybrid reconciler: periodic under-fire + event-driven
    # cross-project breach on salience.fired. Engine injected by the daemon.
    registry.register(SalienceReconciler())
    return registry


__all__ = [
    'AnchorFreshnessReconciler',
    'BiTemporalSkewReconciler',
    'ChainIntegrityReconciler',
    'DoctorFindingSnapshot',
    'DoctorSignalReconciler',
    'DriftEvent',
    'EncryptionReconciler',
    'EventSchemaReconciler',
    'FeedbackConsumptionReconciler',
    'PWIReconciler',
    'Reconciler',
    'ReconcilerBase',
    'ReconcilerCadence',
    'ReconcilerEvaluation',
    'ReconcilerRegistry',
    'ReconcilerState',
    'SalienceReconciler',
    'build_default_registry',
    'reconcile_bi_temporal_skew',
    'subscribe_reconciler_audit',
]
