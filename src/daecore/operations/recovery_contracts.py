"""Evidence contracts shared by recovery dispatch and operation-owned adapters."""
from __future__ import annotations

import hashlib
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
    # Only home relocation may recover from the byte-identical runtime copy
    # that it made. The adapter proves the copy; maintenance independently
    # requires every other frozen identity field to remain exactly unchanged.
    runtime_copy_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.runtime_copy_fingerprint is not None:
            fingerprint = self.runtime_copy_fingerprint
            if (
                (self.request.operation_type, self.request.journal_kind)
                != ('daecore.cli.store.relocate.apply', 'home-relocation-v2')
                or self.disposition != 'roll_back' or self.verification_mode != 'preselected'
                or not isinstance(fingerprint, str) or len(fingerprint) != 32
                or any(character not in '0123456789abcdef' for character in fingerprint)
            ):
                raise OperationRecoveryError('runtime-copy recovery is invalid or belongs to another operation')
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
            "runtime_copy_fingerprint": self.runtime_copy_fingerprint,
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


__all__ = [
    "OperationRecoveryAdapter",
    "OperationRecoveryError",
    "OperationRecoveryPlan",
    "OperationRecoveryRequest",
    "OperationRecoveryVerification",
]
