"""Evidence-derived recovery decisions for installation maintenance."""

from __future__ import annotations

from typing import Any

from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryAdjudicationError,
    MaintenanceRecoveryDecision,
    RecoveryDecisionKind,
    _mint_decision,
    operation_recovery_request,
)
from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.manifest import read_maintenance_manifest
from daecore.daemon.maintenance.records import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.daemon.maintenance.verification import (
    installation_identity_sha256,
    operation_evidence_sha256,
)
from daecore.operations.contract import Posture
from daecore.operations.recovery import (
    inspect_operation_recovery,
    operation_requires_journal_recovery,
)
from daecore.operations.recovery_contracts import (
    OperationRecoveryError,
    OperationRecoveryPlan,
)
from daecore.operations.registry import descriptor_for


def _validate_policy_binding(manifest: MaintenanceManifest) -> None:
    descriptor = descriptor_for(manifest.operation_type)
    if descriptor is None:
        raise MaintenanceRecoveryAdjudicationError(
            "the owning maintenance operation is not registered in this runtime"
        )
    # Bind at per-operation granularity: the recorded whole-registry
    # generation is diagnostic lineage, not an admission gate — an unrelated
    # registry change must not strand an in-flight recovery.
    if (
        manifest.descriptor_schema_version != descriptor.schema_version
        or manifest.descriptor_hash != descriptor.descriptor_hash
        or descriptor.minimum_posture is not Posture.OFFLINE
        or descriptor.resource_claim.profile != manifest.resource_profile
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "the installed runtime does not match the policy that opened "
            "maintenance; recover with the runtime version that opened it"
        )


def _identity_decision(
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest,
    selected_label: str,
    selected_sha256: str,
    disposition: RecoveryDisposition,
) -> MaintenanceRecoveryDecision:
    evidence = operation_evidence_sha256({
        "schema_version": 1,
        "operation_type": manifest.operation_type,
        "intent_correlation_id": intent.correlation_id,
        "manifest_hash": manifest.manifest_hash,
        "operation_journal_kind": manifest.operation_journal_kind,
        "operation_journal_id": manifest.operation_journal_id,
        "selected_identity": selected_label,
        "selected_identity_sha256": selected_sha256,
    })
    return _mint_decision(
        kind=RecoveryDecisionKind.SELECT_IDENTITY,
        operation_type=manifest.operation_type,
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
        expected_manifest_hash=manifest.manifest_hash,
        operation_journal_kind=manifest.operation_journal_kind,
        operation_journal_id=manifest.operation_journal_id,
        disposition=disposition,
        resume_phase=MaintenancePhase.VERIFYING,
        evidence_sha256=evidence,
        expected_identity_sha256=selected_sha256,
        operation_verification_sha256=evidence,
        reason=(
            "current installation identity exactly matches the sealed "
            f"{selected_label} identity"
        ),
    )


def _operation_journal_decision(
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest,
    plan: OperationRecoveryPlan,
) -> MaintenanceRecoveryDecision:
    if plan.request != operation_recovery_request(manifest):
        raise MaintenanceRecoveryAdjudicationError(
            "the operation recovery adapter selected a different journal lineage"
        )
    disposition = RecoveryDisposition(plan.disposition)
    resume_phase = MaintenancePhase(plan.resume_phase)
    preselected = plan.verification_mode == "preselected"
    operation_verification_sha256 = (
        operation_evidence_sha256(plan.verification_evidence())
        if preselected
        else None
    )
    return _mint_decision(
        kind=RecoveryDecisionKind.APPLY_OPERATION_JOURNAL,
        operation_type=manifest.operation_type,
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
        expected_manifest_hash=manifest.manifest_hash,
        operation_journal_kind=manifest.operation_journal_kind,
        operation_journal_id=manifest.operation_journal_id,
        disposition=disposition,
        resume_phase=resume_phase,
        evidence_sha256=plan.evidence_sha256,
        expected_identity_sha256=(
            plan.expected_identity_sha256 if preselected else None
        ),
        operation_verification_sha256=operation_verification_sha256,
        reason=plan.reason,
        operation_plan=plan,
    )


def adjudicate_maintenance_recovery(
    config: Any,
    *,
    intent: MaintenanceIntent,
) -> MaintenanceRecoveryDecision:
    """Derive one recovery action; ambiguity remains fenced."""
    manifest = read_maintenance_manifest()
    if manifest is None:
        evidence = operation_evidence_sha256({
            "schema_version": 1,
            "operation_type": intent.operation,
            "intent_correlation_id": intent.correlation_id,
            "intent_hash": intent.intent_hash,
            "disposition": "clear-intent-only",
        })
        return _mint_decision(
            kind=RecoveryDecisionKind.CLEAR_INTENT_ONLY,
            operation_type=intent.operation,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            expected_manifest_hash=None,
            operation_journal_kind=None,
            operation_journal_id=None,
            disposition=None,
            resume_phase=None,
            evidence_sha256=evidence,
            expected_identity_sha256=None,
            operation_verification_sha256=None,
            reason=(
                "the operation manifest is absent; only the exact provisional "
                "intent remains"
            ),
        )

    if (
        manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or manifest.operation != intent.operation
        or manifest.operation_type != intent.operation
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance intent and operation manifest lineage do not match"
        )
    if manifest.frozen_identity is None:
        if (
            manifest.selected_identity is not None
            or manifest.reopen_verification_sha256 is not None
            or manifest.recovery_lineage
            or manifest.phase
            not in {
                MaintenancePhase.ENTERING,
                MaintenancePhase.RECOVERY_REQUIRED,
            }
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "maintenance has no coherent frozen installation identity"
            )
        evidence = operation_evidence_sha256({
            "schema_version": 1,
            "operation_type": manifest.operation_type,
            "intent_correlation_id": intent.correlation_id,
            "manifest_hash": manifest.manifest_hash,
            "operation_journal_kind": manifest.operation_journal_kind,
            "operation_journal_id": manifest.operation_journal_id,
            "disposition": "abort-provisional-entry",
        })
        return _mint_decision(
            kind=RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY,
            operation_type=manifest.operation_type,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            expected_manifest_hash=manifest.manifest_hash,
            operation_journal_kind=manifest.operation_journal_kind,
            operation_journal_id=manifest.operation_journal_id,
            disposition=None,
            resume_phase=None,
            evidence_sha256=evidence,
            expected_identity_sha256=None,
            operation_verification_sha256=None,
            reason=(
                "the operation never reached the frozen boundary; its exact "
                "provisional manifest and intent can be removed"
            ),
        )

    # Policy binding gates every decision that touches data (identity
    # selection, roll forward/back, journal apply) — but NOT the
    # abort-provisional branch above: an entry that never reached the frozen
    # boundary is pure artifact cleanup, and requiring the original runtime
    # version just to abort nothing would re-create the stranding this gate
    # placement exists to avoid.
    _validate_policy_binding(manifest)
    current = capture_installation_identity(config)
    current_sha256 = installation_identity_sha256(current)
    request = operation_recovery_request(manifest)
    selected_sha256 = (
        installation_identity_sha256(manifest.selected_identity)
        if manifest.selected_identity is not None else None
    )
    requires_journal = operation_requires_journal_recovery(
        request, selected_identity_sha256=selected_sha256,
        recovery_started_fenced=any(
            adoption.prior_phase is MaintenancePhase.FENCED
            for adoption in manifest.recovery_lineage
        ),
        journal_recovery_started=any(
            adoption.resume_phase in {MaintenancePhase.CUTOVER, MaintenancePhase.ROLLBACK}
            for adoption in manifest.recovery_lineage
        ),
    )
    if manifest.selected_identity is not None and not requires_journal:
        if current_sha256 == selected_sha256:
            return _identity_decision(
                intent=intent,
                manifest=manifest,
                selected_label="selected",
                selected_sha256=selected_sha256,
                disposition=RecoveryDisposition.ROLL_FORWARD,
            )

    frozen_sha256 = installation_identity_sha256(manifest.frozen_identity)
    try:
        plan = inspect_operation_recovery(
            config,
            request,
        )
    except OperationRecoveryError as exc:
        if current_sha256 == frozen_sha256 and not requires_journal:
            return _identity_decision(
                intent=intent,
                manifest=manifest,
                selected_label="frozen",
                selected_sha256=frozen_sha256,
                disposition=RecoveryDisposition.ROLL_BACK,
            )
        raise MaintenanceRecoveryAdjudicationError(
            "current installation identity matches neither the sealed frozen state "
            "nor a previously verified selected state, and the owning operation "
            f"journal cannot prove one continuation: {exc}"
        ) from exc
    return _operation_journal_decision(
        intent=intent,
        manifest=manifest,
        plan=plan,
    )


__all__ = [
    "adjudicate_maintenance_recovery",
]
