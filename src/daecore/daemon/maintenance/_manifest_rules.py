"""Authorize manifest changes and enforce the existing phase and recovery rules."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Final, NamedTuple

from daecore.digests import is_sha256
from daecore.operations.contract import OperationPolicyBinding, Posture
from daecore.time_utils import format_time, parse_time, utc_now

from . import decisions
from ._manifest_errors import MaintenanceManifestConflictError
from ._manifest_validation import identity_from_dict, rehash_manifest
from .decisions import (
    MaintenanceRecoveryAdjudicationError,
    RecoveryDecisionKind,
    _validate_runtime_decision_integrity,
)
from .intent import MaintenanceIntent
from .records import (
    InstallationIdentity,
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryAdoption,
    RecoveryDisposition,
)


class Coordinator(NamedTuple):
    """The process that runs a maintenance operation, and the lease it holds for it."""

    operation: str
    pid: int
    start: str
    correlation_id: str


def require(allowed: bool, refusal: str) -> None:
    if not allowed:
        raise MaintenanceManifestConflictError(refusal)


def present(record: Any, refusal: str) -> Any:
    require(record is not None, refusal)
    return record


def validate_initial_owner(owner: Coordinator, intent: MaintenanceIntent, binding: OperationPolicyBinding) -> None:
    announced = Coordinator(intent.operation, intent.owner_pid, intent.owner_start_identity, intent.correlation_id)
    require(
        announced == owner and owner.operation == binding.operation_type,
        "maintenance intent is not owned by the live coordinator",
    )


def validate_current_binding(binding: OperationPolicyBinding) -> None:
    require(binding.effective_posture is Posture.OFFLINE, "maintenance operation binding is not offline")
    try:
        from daecore.operations.registry import descriptor_for, registry_generation

        descriptor = descriptor_for(binding.operation_type)
        active_generation = registry_generation()
    except Exception as exc:
        raise MaintenanceManifestConflictError(
            "maintenance operation policy cannot be resolved"
        ) from exc
    require(
        descriptor is not None and _describes(descriptor, active_generation, binding),
        "maintenance operation binding does not match this runtime",
    )


def _describes(descriptor: Any, active_generation: str, binding: OperationPolicyBinding) -> bool:
    current = (
        descriptor.schema_version, descriptor.descriptor_hash, active_generation, descriptor.resource_claim.profile,
    )
    bound = (
        binding.descriptor_schema_version, binding.descriptor_hash, binding.registry_generation, binding.resource_profile,
    )
    return descriptor.minimum_posture is Posture.OFFLINE and current == bound


def beginning_of(
    intent: MaintenanceIntent, binding: OperationPolicyBinding, journal: tuple[str, str], daemon_was_running: bool,
) -> dict[str, Any]:
    """What a new manifest says about its operation. Its own id and times come on top."""
    journal_kind, journal_id = journal
    return {
        "operation": intent.operation,
        "operation_type": binding.operation_type,
        "descriptor_schema_version": binding.descriptor_schema_version,
        "descriptor_hash": binding.descriptor_hash,
        "registry_generation": binding.registry_generation,
        "posture": binding.effective_posture.value,
        "resource_profile": binding.resource_profile,
        "daemon_was_running": daemon_was_running,
        "intent_hash": intent.intent_hash,
        "intent_correlation_id": intent.correlation_id,
        "original_owner_pid": intent.owner_pid,
        "original_owner_start_identity": intent.owner_start_identity,
        "operation_journal_kind": journal_kind,
        "operation_journal_id": journal_id,
        "phase": MaintenancePhase.ENTERING.value,
        "recovery_lineage": [],
    }


def began_as(manifest: MaintenanceManifest, beginning: dict[str, Any]) -> bool:
    """Whether a stored manifest is the one that this beginning wrote, so that asking twice changes nothing."""
    stored = manifest.as_dict()
    return all(stored[field] == value for field, value in beginning.items())


def validate_decision(decision: Any, intent: MaintenanceIntent, manifest: MaintenanceManifest | None) -> None:
    """``validate_recovery_decision``, refusing with the same error as every other rule here."""
    try:
        decisions.validate_recovery_decision(decision, intent=intent, manifest=manifest)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc


def validate_adoption(
    manifest: MaintenanceManifest, intent: MaintenanceIntent, owner: Coordinator, decision: Any,
) -> bool:
    """Validate a new adoption, or recognize the exact already-recorded one."""
    try:
        _validate_runtime_decision_integrity(decision)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc
    if _already_adopted(manifest, intent, owner, decision):
        return True
    validate_decision(decision, intent, manifest)
    _require_adoption_target(manifest, owner, decision)
    return False


def _already_adopted(
    manifest: MaintenanceManifest, intent: MaintenanceIntent, owner: Coordinator, decision: Any,
) -> bool:
    if not manifest.recovery_lineage or manifest.recovery_lineage[-1].correlation_id != owner.correlation_id:
        return False
    require(
        _decision_matches_lineage(decision, intent, manifest)
        and _adoption_matches(manifest.recovery_lineage[-1], owner, decision),
        "recovery lease conflicts with its recorded adoption",
    )
    return True


# The decisions that name who goes on with an operation, and from which phase. The others only clear its records.
_ADOPTING: Final = frozenset({RecoveryDecisionKind.SELECT_IDENTITY, RecoveryDecisionKind.APPLY_OPERATION_JOURNAL})


def _decision_matches_lineage(decision: Any, intent: MaintenanceIntent, manifest: MaintenanceManifest) -> bool:
    made_for = (
        decision.operation_type, decision.expected_intent_hash, decision.expected_correlation_id,
        decision.operation_journal_kind, decision.operation_journal_id,
    )
    return (
        decision.kind in _ADOPTING
        and made_for == (
            intent.operation, intent.intent_hash, intent.correlation_id,
            manifest.operation_journal_kind, manifest.operation_journal_id,
        )
        and isinstance(decision.disposition, RecoveryDisposition)
        and isinstance(decision.resume_phase, MaintenancePhase)
    )


def _adoption_matches(entry: RecoveryAdoption, owner: Coordinator, decision: Any) -> bool:
    recorded = (
        entry.adopter_pid, entry.adopter_start_identity, entry.correlation_id,
        entry.disposition, entry.resume_phase, entry.evidence_sha256,
    )
    return recorded == (
        owner.pid, owner.start, owner.correlation_id,
        decision.disposition, decision.resume_phase, decision.evidence_sha256,
    )


# From where an operation may go on, by the way its recovery ends it.
_RESUMES: Final[dict[RecoveryDisposition, frozenset[MaintenancePhase]]] = {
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


def _require_adoption_target(manifest: MaintenanceManifest, owner: Coordinator, decision: Any) -> None:
    disposition, resume_phase = decision.disposition, decision.resume_phase
    require(decision.kind in _ADOPTING, "maintenance recovery decision does not authorize adoption")
    require(owner.operation == manifest.operation, "recovery lease operation does not match the manifest")
    require(isinstance(disposition, RecoveryDisposition), "recovery disposition is invalid")
    require(
        isinstance(resume_phase, MaintenancePhase) and resume_phase in _RESUMES[disposition],
        "recovery disposition does not authorize the requested resume phase",
    )
    require(is_sha256(decision.evidence_sha256), "recovery evidence hash is invalid")
    require(
        disposition is not RecoveryDisposition.ROLL_FORWARD or manifest.frozen_identity is not None,
        "roll-forward recovery requires a frozen identity",
    )


def require_coordinator(manifest: MaintenanceManifest, intent: MaintenanceIntent, owner: Coordinator) -> None:
    recorded = manifest.intent_hash, manifest.intent_correlation_id, manifest.operation
    require(
        recorded == (intent.intent_hash, intent.correlation_id, owner.operation),
        "maintenance coordinator authority is inconsistent",
    )
    require(_coordinator_of(manifest) == owner, "maintenance lease is not the authorized coordinator")


def _coordinator_of(manifest: MaintenanceManifest) -> Coordinator:
    """The last process that took the operation over, or the one that began it."""
    if manifest.recovery_lineage:
        latest = manifest.recovery_lineage[-1]
        return Coordinator(manifest.operation, latest.adopter_pid, latest.adopter_start_identity, latest.correlation_id)
    return Coordinator(
        manifest.operation, manifest.original_owner_pid, manifest.original_owner_start_identity,
        manifest.intent_correlation_id,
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


def require_transition(phase: MaintenancePhase, target_phase: MaintenancePhase) -> None:
    require(isinstance(target_phase, MaintenancePhase), "maintenance target phase is invalid")
    if target_phase in PHASE_TRANSITIONS[phase]:
        return
    require(
        phase is not MaintenancePhase.RECOVERY_REQUIRED,
        "recovery-required maintenance must resume through its adoption",
    )
    raise MaintenanceManifestConflictError(
        f"maintenance phase transition {phase.value} -> {target_phase.value} is not permitted"
    )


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
    advanced = replace(
        manifest,
        phase=target_phase,
        **_identity_change(target_phase, installation_identity),
        **_verification_change(target_phase, verification_sha256),
        updated_at=next_change_time(manifest),
        manifest_hash="",
    )
    return rehash_manifest(advanced)


# The two phases that record what is installed: in which field, and the refusal when it is not given.
_IDENTITY_OF: Final[dict[MaintenancePhase, tuple[str, str]]] = {
    MaintenancePhase.FENCED: ("frozen_identity", "fenced phase requires a complete installation identity"),
    MaintenancePhase.VERIFYING: ("selected_identity", "verifying phase requires a selected installation identity"),
}


def _identity_change(
    target_phase: MaintenancePhase, installation_identity: InstallationIdentity | None,
) -> dict[str, InstallationIdentity]:
    if target_phase not in _IDENTITY_OF:
        require(installation_identity is None, "installation identity is not accepted for this phase transition")
        return {}
    field, missing = _IDENTITY_OF[target_phase]
    return {field: identity_from_dict(present(installation_identity, missing).as_dict())}


def _verification_change(target_phase: MaintenancePhase, verification_sha256: str | None) -> dict[str, str]:
    if target_phase is MaintenancePhase.REOPENING:
        require(is_sha256(verification_sha256), "reopening requires exact verification evidence")
        return {"reopen_verification_sha256": verification_sha256}
    require(verification_sha256 is None, "verification evidence is not accepted for this phase transition")
    return {}
