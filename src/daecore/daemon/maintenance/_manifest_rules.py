"""Authorize manifest changes and enforce the existing phase and recovery rules."""
from __future__ import annotations

from dataclasses import replace
from typing import Final

from daecore.digests import is_sha256
from daecore.operations.contract import OperationPolicyBinding, Posture
from daecore.time_utils import format_time, parse_time, utc_now

from ._manifest_errors import MaintenanceManifestConflictError
from ._manifest_validation import identity_from_dict, rehash_manifest
from .decisions import (
    MaintenanceRecoveryAdjudicationError,
    RecoveryDecisionKind,
    _validate_runtime_decision_integrity,
    validate_recovery_decision,
)
from .intent import MaintenanceIntent
from .records import (
    InstallationIdentity,
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
)


def validate_initial_owner(lease, intent, operation_binding, owner) -> None:
    owner_pid, owner_start = owner
    if (
        intent.operation != operation_binding.operation_type
        or lease.operation != operation_binding.operation_type
        or intent.owner_pid != owner_pid
        or intent.owner_start_identity != owner_start
        or intent.correlation_id != lease.correlation_id
    ):
        raise MaintenanceManifestConflictError(
            "maintenance intent is not owned by the live coordinator"
        )


def validate_current_binding(operation_binding: OperationPolicyBinding) -> None:
    if operation_binding.effective_posture is not Posture.OFFLINE:
        raise MaintenanceManifestConflictError("maintenance operation binding is not offline")
    try:
        from daecore.operations.registry import descriptor_for, registry_generation

        descriptor = descriptor_for(operation_binding.operation_type)
        active_generation = registry_generation()
    except Exception as exc:
        raise MaintenanceManifestConflictError(
            "maintenance operation policy cannot be resolved"
        ) from exc
    if (
        descriptor is None
        or descriptor.schema_version != operation_binding.descriptor_schema_version
        or descriptor.descriptor_hash != operation_binding.descriptor_hash
        or active_generation != operation_binding.registry_generation
        or descriptor.minimum_posture is not Posture.OFFLINE
        or descriptor.resource_claim.profile != operation_binding.resource_profile
    ):
        raise MaintenanceManifestConflictError(
            "maintenance operation binding does not match this runtime"
        )


def same_initial_manifest(
    manifest: MaintenanceManifest,
    intent: MaintenanceIntent,
    journal_kind: str,
    journal_id: str,
    daemon_was_running: bool,
    operation_binding: OperationPolicyBinding,
) -> bool:
    return (
        manifest.phase is MaintenancePhase.ENTERING
        and not manifest.recovery_lineage
        and manifest.operation == intent.operation
        and _matches_binding(manifest, operation_binding)
        and manifest.intent_hash == intent.intent_hash
        and manifest.intent_correlation_id == intent.correlation_id
        and manifest.original_owner_pid == intent.owner_pid
        and manifest.original_owner_start_identity == intent.owner_start_identity
        and manifest.operation_journal_kind == journal_kind
        and manifest.operation_journal_id == journal_id
        and manifest.daemon_was_running is daemon_was_running
    )


def _matches_binding(manifest: MaintenanceManifest, binding: OperationPolicyBinding) -> bool:
    return (
        manifest.operation_type == binding.operation_type
        and manifest.descriptor_schema_version == binding.descriptor_schema_version
        and manifest.descriptor_hash == binding.descriptor_hash
        and manifest.registry_generation == binding.registry_generation
        and manifest.posture == binding.effective_posture.value
        and manifest.resource_profile == binding.resource_profile
    )


def validate_adoption(manifest, intent, lease, decision, owner) -> bool:
    """Validate a new adoption, or recognize the exact already-recorded one."""
    try:
        _validate_runtime_decision_integrity(decision)
        if _already_adopted(manifest, intent, lease, decision, owner):
            return True
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc
    _require_adoption_target(manifest, lease, decision)
    return False


def _already_adopted(manifest, intent, lease, decision, owner) -> bool:
    if not manifest.recovery_lineage:
        return False
    latest = manifest.recovery_lineage[-1]
    if latest.correlation_id != lease.correlation_id:
        return False
    if _decision_matches_lineage(decision, intent, manifest) and _adoption_matches(
        latest, lease, owner, decision,
    ):
        return True
    raise MaintenanceManifestConflictError(
        "recovery lease conflicts with its recorded adoption"
    )


def _decision_matches_lineage(decision, intent, manifest) -> bool:
    return (
        decision.kind in {RecoveryDecisionKind.SELECT_IDENTITY, RecoveryDecisionKind.APPLY_OPERATION_JOURNAL}
        and decision.operation_type == intent.operation
        and decision.expected_intent_hash == intent.intent_hash
        and decision.expected_correlation_id == intent.correlation_id
        and decision.operation_journal_kind == manifest.operation_journal_kind
        and decision.operation_journal_id == manifest.operation_journal_id
        and isinstance(decision.disposition, RecoveryDisposition)
        and isinstance(decision.resume_phase, MaintenancePhase)
    )


def _adoption_matches(entry, lease, owner, decision) -> bool:
    owner_pid, owner_start = owner
    return (
        entry.adopter_pid == owner_pid
        and entry.adopter_start_identity == owner_start
        and entry.correlation_id == lease.correlation_id
        and entry.disposition is decision.disposition
        and entry.resume_phase is decision.resume_phase
        and entry.evidence_sha256 == decision.evidence_sha256
    )


def _require_adoption_target(manifest, lease, decision) -> None:
    if decision.kind not in {
        RecoveryDecisionKind.SELECT_IDENTITY,
        RecoveryDecisionKind.APPLY_OPERATION_JOURNAL,
    }:
        raise MaintenanceManifestConflictError(
            "maintenance recovery decision does not authorize adoption"
        )
    disposition = decision.disposition
    resume_phase = decision.resume_phase
    evidence_sha256 = decision.evidence_sha256
    if lease.operation != manifest.operation:
        raise MaintenanceManifestConflictError(
            "recovery lease operation does not match the manifest"
        )
    if not isinstance(disposition, RecoveryDisposition):
        raise MaintenanceManifestConflictError("recovery disposition is invalid")
    allowed_resumes = {
        RecoveryDisposition.ROLL_FORWARD: frozenset(
            {
                MaintenancePhase.CUTOVER,
                MaintenancePhase.VERIFYING,
                MaintenancePhase.REOPENING,
            }
        ),
        RecoveryDisposition.ROLL_BACK: frozenset(
            {
                MaintenancePhase.ROLLBACK,
                MaintenancePhase.VERIFYING,
                MaintenancePhase.REOPENING,
            }
        ),
        RecoveryDisposition.CLEAR_INTENT_ONLY: frozenset(),
    }
    if (
        not isinstance(resume_phase, MaintenancePhase)
        or resume_phase not in allowed_resumes[disposition]
    ):
        raise MaintenanceManifestConflictError(
            "recovery disposition does not authorize the requested resume phase"
        )
    if not is_sha256(evidence_sha256):
        raise MaintenanceManifestConflictError("recovery evidence hash is invalid")
    if disposition is RecoveryDisposition.ROLL_FORWARD and manifest.frozen_identity is None:
        raise MaintenanceManifestConflictError("roll-forward recovery requires a frozen identity")


def require_coordinator(manifest, intent, lease, owner) -> None:
    owner_pid, owner_start = owner
    if (
        manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or lease.operation != manifest.operation
    ):
        raise MaintenanceManifestConflictError("maintenance coordinator authority is inconsistent")
    if manifest.recovery_lineage:
        owner = manifest.recovery_lineage[-1]
        authorized = (
            owner.adopter_pid == owner_pid
            and owner.adopter_start_identity == owner_start
            and owner.correlation_id == lease.correlation_id
        )
    else:
        authorized = (
            manifest.original_owner_pid == owner_pid
            and manifest.original_owner_start_identity == owner_start
            and manifest.intent_correlation_id == lease.correlation_id
        )
    if not authorized:
        raise MaintenanceManifestConflictError(
            "maintenance lease is not the authorized coordinator"
        )


PHASE_TRANSITIONS: Final[dict[MaintenancePhase, frozenset[MaintenancePhase]]] = {
    MaintenancePhase.ENTERING: frozenset(
        {MaintenancePhase.FENCED, MaintenancePhase.RECOVERY_REQUIRED}
    ),
    MaintenancePhase.FENCED: frozenset(
        {
            MaintenancePhase.CUTOVER,
            MaintenancePhase.VERIFYING,
            MaintenancePhase.ROLLBACK,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
    ),
    MaintenancePhase.CUTOVER: frozenset(
        {
            MaintenancePhase.VERIFYING,
            MaintenancePhase.ROLLBACK,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
    ),
    MaintenancePhase.VERIFYING: frozenset(
        {
            MaintenancePhase.REOPENING,
            MaintenancePhase.ROLLBACK,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
    ),
    MaintenancePhase.ROLLBACK: frozenset(
        {MaintenancePhase.VERIFYING, MaintenancePhase.RECOVERY_REQUIRED}
    ),
    MaintenancePhase.REOPENING: frozenset({MaintenancePhase.RECOVERY_REQUIRED}),
    MaintenancePhase.RECOVERY_REQUIRED: frozenset(),
}


def next_change_time(manifest: MaintenanceManifest) -> str:
    """Now, or the time of the last change when the clock has been set back since. A record whose times are out of
    order is refused."""
    return format_time(max(parse_time(manifest.updated_at), utc_now()))


def advance_manifest(
    manifest: MaintenanceManifest,
    *,
    target_phase: MaintenancePhase,
    installation_identity: InstallationIdentity | None,
    verification_sha256: str | None,
) -> MaintenanceManifest:
    frozen_identity, selected_identity = _transition_identities(
        manifest, target_phase, installation_identity,
    )
    reopen_verification = _transition_verification(manifest, target_phase, verification_sha256)
    advanced = replace(
        manifest,
        phase=target_phase,
        frozen_identity=frozen_identity,
        selected_identity=selected_identity,
        reopen_verification_sha256=reopen_verification,
        updated_at=next_change_time(manifest),
        manifest_hash="",
    )
    return rehash_manifest(advanced)


def _transition_identities(
    manifest: MaintenanceManifest,
    target_phase: MaintenancePhase,
    installation_identity: InstallationIdentity | None,
) -> tuple[InstallationIdentity | None, InstallationIdentity | None]:
    if target_phase is MaintenancePhase.FENCED:
        if installation_identity is None:
            raise MaintenanceManifestConflictError(
                "fenced phase requires a complete installation identity"
            )
        return identity_from_dict(installation_identity.as_dict()), manifest.selected_identity
    if target_phase is not MaintenancePhase.VERIFYING:
        if installation_identity is not None:
            raise MaintenanceManifestConflictError(
                "installation identity is not accepted for this phase transition"
            )
        return manifest.frozen_identity, manifest.selected_identity
    if installation_identity is None:
        raise MaintenanceManifestConflictError(
            "verifying phase requires a selected installation identity"
        )
    return manifest.frozen_identity, identity_from_dict(installation_identity.as_dict())


def _transition_verification(
    manifest: MaintenanceManifest,
    target_phase: MaintenancePhase,
    verification_sha256: str | None,
) -> str | None:
    if target_phase is MaintenancePhase.REOPENING:
        if not is_sha256(verification_sha256):
            raise MaintenanceManifestConflictError("reopening requires exact verification evidence")
        return verification_sha256
    if verification_sha256 is not None:
        raise MaintenanceManifestConflictError(
            "verification evidence is not accepted for this phase transition"
        )
    return manifest.reopen_verification_sha256
