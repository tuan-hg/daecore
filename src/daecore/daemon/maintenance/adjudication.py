"""Evidence-derived recovery decisions for installation maintenance."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
    read_maintenance_manifest,
)
from daecore.daemon.maintenance.verification import (
    installation_identity_sha256,
    operation_evidence_sha256,
)
from daecore.operations.contract import Posture
from daecore.operations.recovery import inspect_operation_recovery
from daecore.operations.recovery_contracts import (
    OperationRecoveryError,
    OperationRecoveryPlan,
    OperationRecoveryRequest,
)
from daecore.operations.registry import descriptor_for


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
    # The exact plan the sealed evidence hash was computed over. Carrying it
    # lets adoption-time validation avoid re-deriving the plan from disk (a
    # full snapshot digest for rollback-owning adapters); the disk itself is
    # still re-derived at both mutation boundaries by
    # `apply_operation_recovery` and `finalize_operation_recovery`.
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
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hmac.new(_DECISION_SECRET, encoded, hashlib.sha256).hexdigest()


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
    encoded = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    seal = hmac.new(_DECISION_SECRET, encoded, hashlib.sha256).hexdigest()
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
    if manifest.selected_identity is not None:
        selected_sha256 = installation_identity_sha256(manifest.selected_identity)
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
            operation_recovery_request(manifest),
        )
    except OperationRecoveryError as exc:
        if current_sha256 == frozen_sha256:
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


def validate_recovery_decision(
    decision: MaintenanceRecoveryDecision,
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest | None,
) -> None:
    """Reject forged, stale, or lineage-mismatched decisions."""
    _validate_runtime_decision_integrity(decision)
    if (
        decision.operation_type != intent.operation
        or decision.expected_intent_hash != intent.intent_hash
        or decision.expected_correlation_id != intent.correlation_id
    ):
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


def _validate_durable_recovery_decision(
    decision: MaintenanceRecoveryDecision,
    *,
    intent: MaintenanceIntent,
    manifest: MaintenanceManifest | None,
) -> None:
    if decision.kind is RecoveryDecisionKind.CLEAR_INTENT_ONLY:
        if (
            manifest is not None
            or decision.expected_manifest_hash is not None
            or decision.operation_journal_kind is not None
            or decision.operation_journal_id is not None
            or decision.disposition is not None
            or decision.resume_phase is not None
            or decision.expected_identity_sha256 is not None
            or decision.operation_verification_sha256 is not None
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "intent-only recovery cannot clear an operation manifest"
            )
        expected_evidence = operation_evidence_sha256({
            "schema_version": 1,
            "operation_type": intent.operation,
            "intent_correlation_id": intent.correlation_id,
            "intent_hash": intent.intent_hash,
            "disposition": "clear-intent-only",
        })
        if decision.evidence_sha256 != expected_evidence:
            raise MaintenanceRecoveryAdjudicationError(
                "intent-only recovery evidence no longer matches"
            )
        return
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
    if decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
        if (
            manifest.frozen_identity is not None
            or manifest.selected_identity is not None
            or manifest.reopen_verification_sha256 is not None
            or manifest.recovery_lineage
            or manifest.phase
            not in {
                MaintenancePhase.ENTERING,
                MaintenancePhase.RECOVERY_REQUIRED,
            }
            or decision.disposition is not None
            or decision.resume_phase is not None
            or decision.expected_identity_sha256 is not None
            or decision.operation_verification_sha256 is not None
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "provisional-entry recovery no longer matches a pre-frozen state"
            )
        expected_evidence = operation_evidence_sha256({
            "schema_version": 1,
            "operation_type": manifest.operation_type,
            "intent_correlation_id": intent.correlation_id,
            "manifest_hash": manifest.manifest_hash,
            "operation_journal_kind": manifest.operation_journal_kind,
            "operation_journal_id": manifest.operation_journal_id,
            "disposition": "abort-provisional-entry",
        })
        if decision.evidence_sha256 != expected_evidence:
            raise MaintenanceRecoveryAdjudicationError(
                "provisional-entry recovery evidence no longer matches"
            )
        return
    if decision.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL:
        if (
            decision.disposition
            not in {
                RecoveryDisposition.ROLL_FORWARD,
                RecoveryDisposition.ROLL_BACK,
            }
            or decision.resume_phase
            not in {MaintenancePhase.CUTOVER, MaintenancePhase.ROLLBACK}
            or (
                decision.disposition is RecoveryDisposition.ROLL_FORWARD
                and decision.resume_phase is not MaintenancePhase.CUTOVER
            )
            or (
                decision.disposition is RecoveryDisposition.ROLL_BACK
                and decision.resume_phase is not MaintenancePhase.ROLLBACK
            )
            or (
                decision.operation_plan is not None
                and decision.operation_plan.verification_mode == "preselected"
                and (
                    decision.expected_identity_sha256 is None
                    or decision.operation_verification_sha256 is None
                )
            )
            or (
                decision.operation_plan is not None
                and decision.operation_plan.verification_mode
                == "post_commit_reobservation"
                and (
                    decision.expected_identity_sha256 is not None
                    or decision.operation_verification_sha256 is not None
                )
            )
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "operation-journal recovery has an invalid disposition or evidence"
            )
        if (
            decision.disposition is RecoveryDisposition.ROLL_BACK
            and manifest.frozen_identity is not None
            and decision.expected_identity_sha256
            != installation_identity_sha256(manifest.frozen_identity)
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "operation-journal rollback does not select the frozen identity"
            )
        # The carried plan is validated against the sealed decision and the
        # CURRENT durable manifest — no disk re-derivation here. The snapshot
        # itself is re-inspected from disk at both mutation boundaries
        # (`apply_operation_recovery`, `finalize_operation_recovery`) inside
        # the exclusive recovery scope, which is where a changed artifact can
        # actually do harm.
        plan = decision.operation_plan
        if (
            plan is None
            or plan.request != operation_recovery_request(manifest)
            or plan.evidence_sha256 != decision.evidence_sha256
            or plan.disposition != decision.disposition.value
            or plan.resume_phase != decision.resume_phase.value
            or plan.expected_identity_sha256 != decision.expected_identity_sha256
            or (
                plan.verification_mode == "preselected"
                and operation_evidence_sha256(plan.verification_evidence())
                != decision.operation_verification_sha256
            )
        ):
            raise MaintenanceRecoveryAdjudicationError(
                "operation-journal recovery evidence changed after adjudication"
            )
        return
    if decision.kind is not RecoveryDecisionKind.SELECT_IDENTITY:
        raise MaintenanceRecoveryAdjudicationError(
            "maintenance recovery decision kind is invalid"
        )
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
    selected_label = (
        "selected"
        if decision.disposition is RecoveryDisposition.ROLL_FORWARD
        else "frozen"
    )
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
    expected_evidence = operation_evidence_sha256({
        "schema_version": 1,
        "operation_type": manifest.operation_type,
        "intent_correlation_id": intent.correlation_id,
        "manifest_hash": manifest.manifest_hash,
        "operation_journal_kind": manifest.operation_journal_kind,
        "operation_journal_id": manifest.operation_journal_id,
        "selected_identity": selected_label,
        "selected_identity_sha256": selected_sha256,
    })
    if (
        decision.expected_identity_sha256 != selected_sha256
        or decision.evidence_sha256 != expected_evidence
        or decision.operation_verification_sha256 != expected_evidence
    ):
        raise MaintenanceRecoveryAdjudicationError(
            "identity recovery evidence no longer matches the sealed state"
        )


__all__ = [
    "MaintenanceRecoveryAdjudicationError",
    "MaintenanceRecoveryDecision",
    "RecoveryDecisionKind",
    "adjudicate_maintenance_recovery",
    "operation_recovery_request",
    "validate_recovery_decision",
]
