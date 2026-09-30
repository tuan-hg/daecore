"""Typed delegation to operation-owned maintenance recovery adapters."""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from typing import Any, Protocol

from daecore.operations.context import OperationContext


class OperationRecoveryError(RuntimeError):
    """Operation-owned evidence cannot prove or apply one safe disposition."""


@dataclass(frozen=True)
class OperationRecoveryRequest:
    """Content-free maintenance lineage supplied to a domain adapter."""

    operation_type: str
    journal_kind: str
    journal_id: str
    manifest_hash: str
    manifest_phase: str
    frozen_identity_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "operation_type",
            "journal_kind",
            "journal_id",
            "manifest_phase",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise OperationRecoveryError(f"operation recovery {name} is invalid")
        for name in ("manifest_hash", "frozen_identity_sha256"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
            ):
                raise OperationRecoveryError(f"operation recovery {name} is invalid")

    def as_dict(self) -> dict[str, str]:
        return {
            "operation_type": self.operation_type,
            "journal_kind": self.journal_kind,
            "journal_id": self.journal_id,
            "manifest_hash": self.manifest_hash,
            "manifest_phase": self.manifest_phase,
            "frozen_identity_sha256": self.frozen_identity_sha256,
        }


@dataclass(frozen=True)
class OperationRecoveryPlan:
    """One exact journal-proven continuation selected by a domain adapter."""

    request: OperationRecoveryRequest
    disposition: str
    resume_phase: str
    expected_identity_sha256: str | None
    artifact_sha256: str
    reason: str
    verification_mode: str = "preselected"

    def __post_init__(self) -> None:
        if self.disposition not in {"roll_forward", "roll_back"}:
            raise OperationRecoveryError("operation recovery disposition is invalid")
        expected_phase = (
            "cutover" if self.disposition == "roll_forward" else "rollback"
        )
        if self.resume_phase != expected_phase:
            raise OperationRecoveryError(
                "operation recovery resume phase does not match its disposition"
            )
        if self.verification_mode not in {
            "preselected",
            "post_commit_reobservation",
        }:
            raise OperationRecoveryError(
                "operation recovery verification mode is invalid"
            )
        if (
            self.verification_mode == "preselected"
            and self.expected_identity_sha256 is None
        ) or (
            self.verification_mode == "post_commit_reobservation"
            and self.expected_identity_sha256 is not None
        ):
            raise OperationRecoveryError(
                "operation recovery identity does not match its verification mode"
            )
        for name in ("artifact_sha256",):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
            ):
                raise OperationRecoveryError(f"operation recovery {name} is invalid")
        if self.expected_identity_sha256 is not None:
            value = self.expected_identity_sha256
            if len(value) != 64 or any(
                ch not in "0123456789abcdef" for ch in value
            ):
                raise OperationRecoveryError(
                    "operation recovery expected_identity_sha256 is invalid"
                )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise OperationRecoveryError("operation recovery reason is invalid")

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "request": self.request.as_dict(),
            "disposition": self.disposition,
            "resume_phase": self.resume_phase,
            "expected_identity_sha256": self.expected_identity_sha256,
            "artifact_sha256": self.artifact_sha256,
            "reason": self.reason,
            "verification_mode": self.verification_mode,
        }

    @property
    def evidence_sha256(self) -> str:
        encoded = json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        return hashlib.sha256(encoded).hexdigest()

    def verification_evidence(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "operation_type": self.request.operation_type,
            "journal_kind": self.request.journal_kind,
            "journal_id": self.request.journal_id,
            "disposition": self.disposition,
            "artifact_sha256": self.artifact_sha256,
            "plan_sha256": self.evidence_sha256,
            "verification_mode": self.verification_mode,
        }


@dataclass(frozen=True)
class OperationRecoveryVerification:
    """Post-commit re-observation bound to one recovery plan."""

    expected_identity_sha256: str
    operation_verification_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "expected_identity_sha256",
            "operation_verification_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or any(
                ch not in "0123456789abcdef" for ch in value
            ):
                raise OperationRecoveryError(
                    f"operation recovery {name} is invalid"
                )


class OperationRecoveryAdapter(Protocol):
    """Domain-owned inspection, continuation, and cleanup contract."""

    def inspect(
        self,
        config: Any,
        request: OperationRecoveryRequest,
    ) -> OperationRecoveryPlan: ...

    def apply(
        self,
        config: Any,
        plan: OperationRecoveryPlan,
        *,
        operation_context: OperationContext,
        recovery_fence: Any,
    ) -> None: ...

    def finalize(
        self,
        config: Any,
        plan: OperationRecoveryPlan,
        *,
        operation_context: OperationContext,
    ) -> None: ...

    def verify(
        self,
        config: Any,
        plan: OperationRecoveryPlan,
    ) -> OperationRecoveryVerification: ...


# The mapping selects domain-owned adapters without importing their heavy modules
# until an interrupted operation actually needs recovery. Snapshot-owning
# operations bind a bespoke rollback adapter; transactional or idempotent
# operations share the attested-continuation adapter.
# `home-relocation-v1` freezes identity under a synthetic relocation config, so
# Automatic recovery reconstructs that config from the still-unmoved
# DAECORE_HOME before adjudicating; the adapter restores the journal-bound
# pre-move backup (`<home>.backup-<ts>` with its retired marker).
_CONTINUATION_ADAPTER = (
    "daecore.daemon.maintenance.continuation",
    "ATTESTED_CONTINUATION_RECOVERY_ADAPTER",
)
_ADAPTER_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    (
        'daecore.internal.runtime.update',
        'runtime-update-v1',
    ): ('daecore.daemon.update_transaction', 'UPDATE_RECOVERY_ADAPTER'),
    (
        "daecore.cli.store.restore",
        "store-restore-v1",
    ): ("daecore.backup.core", "STORE_RESTORE_RECOVERY_ADAPTER"),
    (
        "daecore.cli.store.relocate.apply",
        "home-relocation-v1",
    ): ("daecore.cli.relocate_commands", "HOME_RELOCATION_RECOVERY_ADAPTER"),
    (
        "daecore.internal.continuity.transfer.publication",
        "continuity-transfer-publication-v1",
    ): ("daecore.transfer.recovery", "TRANSFER_PUBLICATION_RECOVERY_ADAPTER"),
    (
        "daecore.cli.memory.reclassify.apply",
        "classifier-restamp-v1",
    ): _CONTINUATION_ADAPTER,
    # An interrupted resource-escalated refresh attests the current durable
    # index as its one proven continuation (the build kernel retains a
    # resumable candidate and never tears the serving pointer). Refresh writes
    # no generated-memory transaction, so its own thin attest-current adapter
    # owns this kind.
    (
        "daecore.cli.refresh.offline",
        "resource-escalated-refresh-v1",
    ): ("daecore.operations.refresh_recovery", "RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER"),
}


def _adapter_for(request: OperationRecoveryRequest) -> OperationRecoveryAdapter:
    spec = _ADAPTER_SPECS.get((request.operation_type, request.journal_kind))
    if spec is None:
        raise OperationRecoveryError(
            "the installed runtime has no recovery adapter for "
            f"{request.operation_type} ({request.journal_kind})"
        )
    module_name, attribute = spec
    try:
        adapter = getattr(importlib.import_module(module_name), attribute)
    except (AttributeError, ImportError) as exc:
        raise OperationRecoveryError(
            "the operation recovery adapter cannot be loaded"
        ) from exc
    return adapter


def operation_recovery_config(
    *,
    operation_type: str,
    journal_kind: str,
    journal_id: str,
) -> Any | None:
    """Ask the owning recovery adapter for its identity config, when special."""
    spec = _ADAPTER_SPECS.get((operation_type, journal_kind))
    if spec is None:
        return None
    module_name, attribute = spec
    try:
        adapter = getattr(importlib.import_module(module_name), attribute)
    except (AttributeError, ImportError) as exc:
        raise OperationRecoveryError(
            "the operation recovery adapter cannot be loaded"
        ) from exc
    resolver = getattr(adapter, "recovery_config", None)
    if resolver is None:
        return None
    config = resolver(journal_id)
    if config is None:
        raise OperationRecoveryError(
            "the operation recovery adapter returned no identity config"
        )
    return config


def inspect_operation_recovery(
    config: Any,
    request: OperationRecoveryRequest,
) -> OperationRecoveryPlan:
    plan = _adapter_for(request).inspect(config, request)
    if not isinstance(plan, OperationRecoveryPlan) or plan.request != request:
        raise OperationRecoveryError(
            "the operation recovery adapter returned a mismatched plan"
        )
    return plan


def recovery_work_releaser(operation_type: str, journal_kind: str):
    """Resolve a registered owner's cleanup without inventing recovery authority."""
    spec = _ADAPTER_SPECS.get((operation_type, journal_kind))
    if spec is None:
        return None
    adapter = getattr(importlib.import_module(spec[0]), spec[1])
    return getattr(adapter, 'release_verified_work', None)


def _reinspect_exact_plan(
    config: Any,
    plan: OperationRecoveryPlan,
) -> OperationRecoveryAdapter:
    adapter = _adapter_for(plan.request)
    current = adapter.inspect(config, plan.request)
    if (
        not isinstance(current, OperationRecoveryPlan)
        or current.request != plan.request
        or current.evidence_sha256 != plan.evidence_sha256
    ):
        raise OperationRecoveryError(
            "operation recovery evidence changed after adjudication"
        )
    return adapter


def apply_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
    *,
    operation_context: OperationContext,
    recovery_fence: Any,
) -> None:
    adapter = _reinspect_exact_plan(config, plan)
    adapter.apply(
        config,
        plan,
        operation_context=operation_context,
        recovery_fence=recovery_fence,
    )


def finalize_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
    *,
    operation_context: OperationContext,
) -> None:
    adapter = _reinspect_exact_plan(config, plan)
    adapter.finalize(config, plan, operation_context=operation_context)


def verify_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
) -> OperationRecoveryVerification:
    """Re-observe a completed operation or bind its preselected identity."""
    adapter = _adapter_for(plan.request)
    if plan.verification_mode == "preselected":
        if plan.expected_identity_sha256 is None:
            raise OperationRecoveryError(
                "preselected recovery lost its expected identity"
            )
        from daecore.daemon.maintenance.verification import operation_evidence_sha256

        return OperationRecoveryVerification(
            plan.expected_identity_sha256,
            operation_evidence_sha256(plan.verification_evidence()),
        )
    verifier = getattr(adapter, "verify", None)
    if verifier is None:
        raise OperationRecoveryError(
            "post-commit recovery has no domain verifier"
        )
    result = verifier(config, plan)
    if not isinstance(result, OperationRecoveryVerification):
        raise OperationRecoveryError(
            "operation recovery verifier returned an invalid result"
        )
    return result


__all__ = [
    "OperationRecoveryAdapter",
    "OperationRecoveryError",
    "OperationRecoveryPlan",
    "OperationRecoveryRequest",
    "OperationRecoveryVerification",
    "apply_operation_recovery",
    "finalize_operation_recovery",
    "inspect_operation_recovery",
    "operation_recovery_config",
    "recovery_work_releaser",
    "verify_operation_recovery",
]
