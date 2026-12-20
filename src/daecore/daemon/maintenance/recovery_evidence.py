"""Build the evidence shared by recovery adjudication and independent validation."""
from __future__ import annotations

from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.records import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.operations.recovery_contracts import OperationRecoveryPlan, operation_evidence_sha256


def is_provisional(manifest: MaintenanceManifest) -> bool:
    return (
        manifest.frozen_identity is None
        and manifest.selected_identity is None
        and manifest.reopen_verification_sha256 is None
        and not manifest.recovery_lineage
        and manifest.phase in {MaintenancePhase.ENTERING, MaintenancePhase.RECOVERY_REQUIRED}
    )


def clear_intent(intent: MaintenanceIntent) -> str:
    return operation_evidence_sha256({
        "schema_version": 1,
        "operation_type": intent.operation,
        "intent_correlation_id": intent.correlation_id,
        "intent_hash": intent.intent_hash,
        "disposition": "clear-intent-only",
    })


def _lineage(intent: MaintenanceIntent, manifest: MaintenanceManifest) -> dict[str, object]:
    return {
        "schema_version": 1,
        "operation_type": manifest.operation_type,
        "intent_correlation_id": intent.correlation_id,
        "manifest_hash": manifest.manifest_hash,
        "operation_journal_kind": manifest.operation_journal_kind,
        "operation_journal_id": manifest.operation_journal_id,
    }


def abort_provisional(intent: MaintenanceIntent, manifest: MaintenanceManifest) -> str:
    return operation_evidence_sha256({
        **_lineage(intent, manifest),
        "disposition": "abort-provisional-entry",
    })


def identity_label(disposition: RecoveryDisposition) -> str:
    return "selected" if disposition is RecoveryDisposition.ROLL_FORWARD else "frozen"


def identity(intent: MaintenanceIntent, manifest: MaintenanceManifest, selected_label: str, selected_sha256: str) -> str:
    return operation_evidence_sha256({
        **_lineage(intent, manifest),
        "selected_identity": selected_label,
        "selected_identity_sha256": selected_sha256,
    })


def journal_verification(plan: OperationRecoveryPlan) -> str | None:
    if plan.verification_mode == "preselected":
        return operation_evidence_sha256(plan.verification_evidence())
    return None
