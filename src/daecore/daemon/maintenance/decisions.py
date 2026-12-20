"""Process-local sealed recovery capabilities and durable-lineage validation."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field, replace
from enum import Enum

from daecore.daemon.maintenance import recovery_evidence
from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.records import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.operations.recovery_contracts import (
    OperationRecoveryPlan,
    OperationRecoveryRequest,
)


class MaintenanceRecoveryAdjudicationError(RuntimeError):
    """Durable evidence does not prove one safe automatic disposition."""


class RecoveryDecisionKind(str, Enum):
    CLEAR_INTENT_ONLY = "clear-intent-only"
    ABORT_PROVISIONAL_ENTRY = "abort-provisional-entry"
    SELECT_IDENTITY = "select-identity"
    APPLY_OPERATION_JOURNAL = "apply-operation-journal"


_DECISION_TOKEN = object()
_DECISION_SECRET = secrets.token_bytes(32)


@dataclass(frozen=True)
class MaintenanceRecoveryDecision:
    """One non-serializable decision minted from current durable evidence."""

    kind: RecoveryDecisionKind
    operation_type: str
    expected_intent_hash: str
    expected_correlation_id: str
    expected_manifest_hash: str | None
    operation_journal_kind: str | None
    operation_journal_id: str | None
    disposition: RecoveryDisposition | None
    resume_phase: MaintenancePhase | None
    evidence_sha256: str
    expected_identity_sha256: str | None
    operation_verification_sha256: str | None
    reason: str
    # Reuse the sealed plan here. Apply and finalize inspect the actual files under exclusive control.
    operation_plan: OperationRecoveryPlan | None = field(
        repr=False, compare=False, default=None,
    )
    _token: object = field(repr=False, compare=False, default=None)
    _seal: str = field(repr=False, compare=False, default="")

    def __post_init__(self) -> None:
        if self._token is not _DECISION_TOKEN:
            raise MaintenanceRecoveryAdjudicationError(
                "maintenance recovery decisions must be minted by adjudication"
            )
        if not hmac.compare_digest(self._seal, _decision_seal(self)):
            raise MaintenanceRecoveryAdjudicationError(
                "maintenance recovery decision integrity is invalid"
            )
        self._validate_plan_binding()

    def _validate_plan_binding(self) -> None:
        if self.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL:
            if (
                self.operation_plan is None
                or self.operation_plan.evidence_sha256 != self.evidence_sha256
            ):
                raise MaintenanceRecoveryAdjudicationError(
                    "operation-journal recovery decision does not carry its "
                    "adjudicated plan"
                )
        elif self.operation_plan is not None:
            raise MaintenanceRecoveryAdjudicationError(
                "maintenance recovery decision carries an unrelated plan"
            )

    def __reduce__(self):
        raise TypeError("maintenance recovery decisions cannot be serialized")

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "operation_type": self.operation_type,
            "correlation_id": self.expected_correlation_id,
            "manifest_hash": self.expected_manifest_hash,
            "journal_kind": self.operation_journal_kind,
            "journal_id": self.operation_journal_id,
            "disposition": (
                None if self.disposition is None else self.disposition.value
            ),
            "resume_phase": (
                None if self.resume_phase is None else self.resume_phase.value
            ),
            "evidence_sha256": self.evidence_sha256,
            "reason": self.reason,
        }


def _decision_payload(
    *,
    kind: RecoveryDecisionKind,
    operation_type: str,
    expected_intent_hash: str,
    expected_correlation_id: str,
    expected_manifest_hash: str | None,
    operation_journal_kind: str | None,
    operation_journal_id: str | None,
    disposition: RecoveryDisposition | None,
    resume_phase: MaintenancePhase | None,
    evidence_sha256: str,
    expected_identity_sha256: str | None,
    operation_verification_sha256: str | None,
    reason: str,
) -> dict[str, object]:
    return {
        "kind": kind.value,
        "operation_type": operation_type,
        "expected_intent_hash": expected_intent_hash,
        "expected_correlation_id": expected_correlation_id,
        "expected_manifest_hash": expected_manifest_hash,
        "operation_journal_kind": operation_journal_kind,
        "operation_journal_id": operation_journal_id,
        "disposition": None if disposition is None else disposition.value,
        "resume_phase": None if resume_phase is None else resume_phase.value,
        "evidence_sha256": evidence_sha256,
        "expected_identity_sha256": expected_identity_sha256,
        "operation_verification_sha256": operation_verification_sha256,
        "reason": reason,
    }


def _seal_payload(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hmac.new(_DECISION_SECRET, encoded, hashlib.sha256).hexdigest()


def _decision_seal(decision: MaintenanceRecoveryDecision) -> str:
    payload = _decision_payload(
        kind=decision.kind,
        operation_type=decision.operation_type,
        expected_intent_hash=decision.expected_intent_hash,
        expected_correlation_id=decision.expected_correlation_id,
        expected_manifest_hash=decision.expected_manifest_hash,
        operation_journal_kind=decision.operation_journal_kind,
        operation_journal_id=decision.operation_journal_id,
        disposition=decision.disposition,
        resume_phase=decision.resume_phase,
        evidence_sha256=decision.evidence_sha256,
        expected_identity_sha256=decision.expected_identity_sha256,
        operation_verification_sha256=(
            decision.operation_verification_sha256
        ),
        reason=decision.reason,
    )
    return _seal_payload(payload)


def _mint_decision(
    *,
    kind: RecoveryDecisionKind,
    operation_type: str,
    expected_intent_hash: str,
    expected_correlation_id: str,
    expected_manifest_hash: str | None,
    operation_journal_kind: str | None,
    operation_journal_id: str | None,
    disposition: RecoveryDisposition | None,
    resume_phase: MaintenancePhase | None,
    evidence_sha256: str,
    expected_identity_sha256: str | None,
    operation_verification_sha256: str | None,
    reason: str,
    operation_plan: OperationRecoveryPlan | None = None,
) -> MaintenanceRecoveryDecision:
    fields = _decision_payload(
        kind=kind,
        operation_type=operation_type,
        expected_intent_hash=expected_intent_hash,
        expected_correlation_id=expected_correlation_id,
        expected_manifest_hash=expected_manifest_hash,
        operation_journal_kind=operation_journal_kind,
        operation_journal_id=operation_journal_id,
        disposition=disposition,
        resume_phase=resume_phase,
        evidence_sha256=evidence_sha256,
        expected_identity_sha256=expected_identity_sha256,
        operation_verification_sha256=operation_verification_sha256,
        reason=reason,
    )
    seal = _seal_payload(fields)
    return MaintenanceRecoveryDecision(
        kind=kind,
        operation_type=operation_type,
        expected_intent_hash=expected_intent_hash,
        expected_correlation_id=expected_correlation_id,
        expected_manifest_hash=expected_manifest_hash,
        operation_journal_kind=operation_journal_kind,
        operation_journal_id=operation_journal_id,
        disposition=disposition,
        resume_phase=resume_phase,
        evidence_sha256=evidence_sha256,
        expected_identity_sha256=expected_identity_sha256,
        operation_verification_sha256=operation_verification_sha256,
        reason=reason,
        operation_plan=operation_plan,
        _token=_DECISION_TOKEN,
        _seal=seal,
    )


def operation_recovery_request(
    manifest: MaintenanceManifest,
) -> OperationRecoveryRequest:
    frozen = manifest.frozen_identity
    if frozen is None:
        raise MaintenanceRecoveryAdjudicationError(
            "operation-journal recovery requires a frozen installation identity"
        )
    return OperationRecoveryRequest(
        operation_type=manifest.operation_type,
        journal_kind=manifest.operation_journal_kind,
        journal_id=manifest.operation_journal_id,
        manifest_hash=manifest.manifest_hash,
        manifest_phase=manifest.phase.value,
        frozen_identity_sha256=installation_identity_sha256(frozen),
    )


def validate_recovery_decision(
    decision: MaintenanceRecoveryDecision,
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest | None,
) -> None:
    """Reject forged, stale, or lineage-mismatched decisions."""
    _validate_runtime_decision_integrity(decision)
    expected = decision.operation_type, decision.expected_intent_hash, decision.expected_correlation_id
    if expected != (intent.operation, intent.intent_hash, intent.correlation_id):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision is stale or belongs to another intent"
        )
    _validate_durable_recovery_decision(
        decision,
        intent=intent,
        manifest=manifest,
    )


def _validate_runtime_decision_integrity(
    decision: MaintenanceRecoveryDecision,
) -> None:
    """Validate the in-process capability before inspecting durable lineage."""
    if not isinstance(decision, MaintenanceRecoveryDecision):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision is not runtime-minted"
        )
    if (
        decision._token is not _DECISION_TOKEN
        or not hmac.compare_digest(decision._seal, _decision_seal(decision))
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision integrity is invalid"
        )


def _has_recovery_target(decision: MaintenanceRecoveryDecision) -> bool:
    return any(value is not None for value in (
        decision.disposition, decision.resume_phase,
        decision.expected_identity_sha256, decision.operation_verification_sha256,
    ))


def _validate_intent_cleanup(
    decision: MaintenanceRecoveryDecision, intent: MaintenanceIntent, manifest: MaintenanceManifest | None,
) -> None:
    lineage = (manifest, decision.expected_manifest_hash, decision.operation_journal_kind, decision.operation_journal_id)
    if any(value is not None for value in lineage) or _has_recovery_target(decision):
        raise MaintenanceRecoveryAdjudicationError(
            "intent-only recovery cannot clear an operation manifest"
        )
    if decision.evidence_sha256 != recovery_evidence.clear_intent(intent):
        raise MaintenanceRecoveryAdjudicationError(
            "intent-only recovery evidence no longer matches"
        )


def _validate_provisional_abort(
    decision: MaintenanceRecoveryDecision, intent: MaintenanceIntent, manifest: MaintenanceManifest,
) -> None:
    if not recovery_evidence.is_provisional(manifest) or _has_recovery_target(decision):
        raise MaintenanceRecoveryAdjudicationError(
            "provisional-entry recovery no longer matches a pre-frozen state"
        )
    if decision.evidence_sha256 != recovery_evidence.abort_provisional(intent, manifest):
        raise MaintenanceRecoveryAdjudicationError(
            "provisional-entry recovery evidence no longer matches"
        )


def _validate_manifest(
    decision: MaintenanceRecoveryDecision, manifest: MaintenanceManifest | None,
) -> MaintenanceManifest:
    if manifest is None:
        raise MaintenanceRecoveryAdjudicationError(
            "identity recovery requires the operation manifest"
        )
    if decision.expected_manifest_hash != manifest.manifest_hash:
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision is stale for the operation manifest"
        )
    if (
        decision.operation_journal_kind != manifest.operation_journal_kind
        or decision.operation_journal_id != manifest.operation_journal_id
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision no longer matches the operation journal"
        )
    return manifest


def _journal_target_matches(decision: MaintenanceRecoveryDecision) -> bool:
    phases = {
        RecoveryDisposition.ROLL_FORWARD: MaintenancePhase.CUTOVER,
        RecoveryDisposition.ROLL_BACK: MaintenancePhase.ROLLBACK,
    }
    if decision.disposition not in phases or decision.resume_phase is not phases[decision.disposition]:
        return False
    plan = decision.operation_plan
    if plan is None:
        return False
    target = decision.expected_identity_sha256, decision.operation_verification_sha256
    if plan.verification_mode == "preselected":
        return None not in target
    return plan.verification_mode == "post_commit_reobservation" and target == (None, None)


def _validate_rollback(decision: MaintenanceRecoveryDecision, manifest: MaintenanceManifest) -> None:
    frozen = manifest.frozen_identity
    if frozen is None:
        return
    plan = decision.operation_plan
    if plan is not None and plan.runtime_copy_fingerprint is not None:
        # Relocation can change the runtime location alone.
        frozen = replace(frozen, runtime_fingerprint=plan.runtime_copy_fingerprint)
    if decision.expected_identity_sha256 != installation_identity_sha256(frozen):
        raise MaintenanceRecoveryAdjudicationError(
            "operation-journal rollback does not select the frozen identity"
        )


def _validate_journal(decision: MaintenanceRecoveryDecision, manifest: MaintenanceManifest) -> None:
    if not _journal_target_matches(decision):
        raise MaintenanceRecoveryAdjudicationError(
            "operation-journal recovery has an invalid disposition or evidence"
        )
    if decision.disposition is RecoveryDisposition.ROLL_BACK:
        _validate_rollback(decision, manifest)
    # Compare the sealed plan with current durable state. Disk checks belong to apply and finalize.
    plan = decision.operation_plan
    if plan is None or plan.request != operation_recovery_request(manifest):
        raise MaintenanceRecoveryAdjudicationError(
            "operation-journal recovery evidence changed after adjudication"
        )
    expected = (
        decision.evidence_sha256, decision.disposition.value, decision.resume_phase.value,
        decision.expected_identity_sha256, decision.operation_verification_sha256,
    )
    actual = (
        plan.evidence_sha256, plan.disposition, plan.resume_phase,
        plan.expected_identity_sha256, recovery_evidence.journal_verification(plan),
    )
    if actual != expected:
        raise MaintenanceRecoveryAdjudicationError(
            "operation-journal recovery evidence changed after adjudication"
        )


def _validate_identity(
    decision: MaintenanceRecoveryDecision, intent: MaintenanceIntent, manifest: MaintenanceManifest,
) -> None:
    if (
        decision.resume_phase is not MaintenancePhase.VERIFYING
        or decision.disposition
        not in {
            RecoveryDisposition.ROLL_FORWARD,
            RecoveryDisposition.ROLL_BACK,
        }
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "identity recovery has an invalid disposition or resume phase"
        )
    selected_label = recovery_evidence.identity_label(decision.disposition)
    selected_identity = (
        manifest.selected_identity
        if selected_label == "selected"
        else manifest.frozen_identity
    )
    if selected_identity is None:
        raise MaintenanceRecoveryAdjudicationError(
            f"identity recovery has no sealed {selected_label} identity"
        )
    selected_sha256 = installation_identity_sha256(selected_identity)
    expected_evidence = recovery_evidence.identity(intent, manifest, selected_label, selected_sha256)
    sealed = decision.expected_identity_sha256, decision.evidence_sha256, decision.operation_verification_sha256
    if sealed != (selected_sha256, expected_evidence, expected_evidence):
        raise MaintenanceRecoveryAdjudicationError(
            "identity recovery evidence no longer matches the sealed state"
        )


def _validate_durable_recovery_decision(
    decision: MaintenanceRecoveryDecision,
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest | None,
) -> None:
    if decision.kind is RecoveryDecisionKind.CLEAR_INTENT_ONLY:
        _validate_intent_cleanup(decision, intent, manifest)
        return
    manifest = _validate_manifest(decision, manifest)
    if decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
        _validate_provisional_abort(decision, intent, manifest)
    elif decision.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL:
        _validate_journal(decision, manifest)
    elif decision.kind is RecoveryDecisionKind.SELECT_IDENTITY:
        _validate_identity(decision, intent, manifest)
    else:
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision kind is invalid"
        )


__all__ = [
    "MaintenanceRecoveryAdjudicationError",
    "MaintenanceRecoveryDecision",
    "RecoveryDecisionKind",
    "operation_recovery_request",
    "validate_recovery_decision",
]
