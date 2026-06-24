"""Archon reconciler framework + v1 reconciler set.

Seven reconcilers register on the framework:

  * Fully populated: :class:`DoctorSignalReconciler`,
    :class:`ChainIntegrityReconciler`.
  * Wrapper retrofits over pre-existing mechanisms:
    :class:`EncryptionReconciler` (encrypted-store doctor checks),
    :class:`EventSchemaReconciler` (semantic conventions).
  * Promotion of the bi-temporal stub: :class:`BiTemporalSkewReconciler`.
  * Stubs awaiting native implementations:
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

# Declarative manifest of every reconciler ``build_default_registry`` is
# expected to register. Completeness tests derive their cardinality and
# id-set assertions from this single source of truth.
EXPECTED_RECONCILER_IDS = (
    'FeedbackConsumptionReconciler',
    'EventSchemaReconciler',
    'EncryptionReconciler',
    'BiTemporalSkewReconciler',
    'DoctorSignalReconciler',
    'AnchorFreshnessReconciler',
    'ChainIntegrityReconciler',
)


def build_default_registry(bus=None) -> ReconcilerRegistry:
    """Build a :class:`ReconcilerRegistry` populated with all 7 v1 reconcilers.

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
    registry.register(AnchorFreshnessReconciler())
    registry.register(FeedbackConsumptionReconciler())
    return registry


__all__ = [
    'EXPECTED_RECONCILER_IDS',
    'AnchorFreshnessReconciler',
    'BiTemporalSkewReconciler',
    'ChainIntegrityReconciler',
    'DoctorFindingSnapshot',
    'DoctorSignalReconciler',
    'DriftEvent',
    'EncryptionReconciler',
    'EventSchemaReconciler',
    'FeedbackConsumptionReconciler',
    'Reconciler',
    'ReconcilerBase',
    'ReconcilerCadence',
    'ReconcilerEvaluation',
    'ReconcilerRegistry',
    'ReconcilerState',
    'build_default_registry',
    'reconcile_bi_temporal_skew',
    'subscribe_reconciler_audit',
]
