"""Evidence-derived recovery decisions for installation maintenance."""

from __future__ import annotations

from typing import Any

from daecore.daemon.maintenance import recovery_evidence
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
from daecore.daemon.maintenance.verification import installation_identity_sha256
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
    # A change to another operation's policy must not strand this recovery.
    retained = manifest.descriptor_schema_version, manifest.descriptor_hash, manifest.resource_profile
    current = descriptor.schema_version, descriptor.descriptor_hash, descriptor.resource_claim.profile
    if descriptor.minimum_posture is not Posture.OFFLINE or current != retained:
        raise MaintenanceRecoveryAdjudicationError(
            "the installed runtime does not match the policy that opened "
            "maintenance; recover with the runtime version that opened it"
        )


def _identity_decision(
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest,
    selected_sha256: str,
    disposition: RecoveryDisposition,
) -> MaintenanceRecoveryDecision:
    selected_label = recovery_evidence.identity_label(disposition)
    evidence = recovery_evidence.identity(intent, manifest, selected_label, selected_sha256)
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
        operation_verification_sha256=recovery_evidence.journal_verification(plan),
        reason=plan.reason,
        operation_plan=plan,
    )


def _intent_cleanup(intent: MaintenanceIntent) -> MaintenanceRecoveryDecision:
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
        evidence_sha256=recovery_evidence.clear_intent(intent),
        expected_identity_sha256=None,
        operation_verification_sha256=None,
        reason=(
            "the operation manifest is absent; only the exact provisional "
            "intent remains"
        ),
    )


def _abort_provisional(intent: MaintenanceIntent, manifest: MaintenanceManifest) -> MaintenanceRecoveryDecision:
    if not recovery_evidence.is_provisional(manifest):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance has no coherent frozen installation identity"
        )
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
        evidence_sha256=recovery_evidence.abort_provisional(intent, manifest),
        expected_identity_sha256=None,
        operation_verification_sha256=None,
        reason=(
            "the operation never reached the frozen boundary; its exact "
            "provisional manifest and intent can be removed"
        ),
    )


def _requires_journal(request, manifest, selected_sha256):
    return operation_requires_journal_recovery(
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


def adjudicate_maintenance_recovery(
    config: Any,
    *,
    intent: MaintenanceIntent,
) -> MaintenanceRecoveryDecision:
    """Keep maintenance fenced unless the evidence proves one recovery action."""
    manifest = read_maintenance_manifest()
    if manifest is None:
        return _intent_cleanup(intent)

    lineage = manifest.intent_hash, manifest.intent_correlation_id, manifest.operation, manifest.operation_type
    if lineage != (intent.intent_hash, intent.correlation_id, intent.operation, intent.operation):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance intent and operation manifest lineage do not match"
        )
    if manifest.frozen_identity is None:
        return _abort_provisional(intent, manifest)

    # Before freezing, cleanup can safely finish even if the original policy has changed.
    _validate_policy_binding(manifest)
    return _recover_frozen(config, intent, manifest)


def _recover_frozen(config, intent: MaintenanceIntent, manifest: MaintenanceManifest) -> MaintenanceRecoveryDecision:
    current = capture_installation_identity(config)
    current_sha256 = installation_identity_sha256(current)
    request = operation_recovery_request(manifest)
    selected_sha256 = (
        installation_identity_sha256(manifest.selected_identity)
        if manifest.selected_identity is not None else None
    )
    requires_journal = _requires_journal(request, manifest, selected_sha256)
    if manifest.selected_identity is not None and not requires_journal:
        if current_sha256 == selected_sha256:
            return _identity_decision(
                intent=intent,
                manifest=manifest,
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
