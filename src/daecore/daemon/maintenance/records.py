"""Immutable installation-maintenance records and their durable vocabulary."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

# Version 2 added the operation policy binding (operation_type,
# descriptor_schema_version, descriptor_hash, registry_generation,
# resource_profile). There is no cross-version reader: a version-1 artifact
# refuses in manifest._manifest_from_dict with a schema diagnostic that
# routes the operator to the runtime that opened maintenance or to the
# documented manual runbook.
MAINTENANCE_MANIFEST_SCHEMA_VERSION: Final[int] = 2


class MaintenancePhase(str, Enum):
    ENTERING = "entering"
    FENCED = "fenced"
    CUTOVER = "cutover"
    VERIFYING = "verifying"
    ROLLBACK = "rollback"
    REOPENING = "reopening"
    RECOVERY_REQUIRED = "recovery_required"


class RecoveryDisposition(str, Enum):
    ROLL_FORWARD = "roll_forward"
    ROLL_BACK = "roll_back"
    CLEAR_INTENT_ONLY = "clear_intent_only"


@dataclass(frozen=True)
class InstallationIdentity:
    """Path-free identity and recovery watermarks captured at quiescence."""

    runtime_fingerprint: str
    store_semantic_sha256: str
    store_schema_version: str
    store_record_count: int
    projection_outbox_count: int
    projection_outbox_max_seq: int
    index_generation: int
    index_pointer_sha256: str | None
    index_semantic_sha256: str | None
    index_schema_version: str | None
    index_config_hash: str | None
    index_chunk_count: int
    source_indexed_at_micro: str | None
    config_sha256: str | None
    config_index_signature: str | None
    captured_at: str

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class RecoveryAdoption:
    sequence: int
    prior_phase: MaintenancePhase
    adopter_pid: int
    adopter_start_identity: str
    correlation_id: str
    disposition: RecoveryDisposition
    resume_phase: MaintenancePhase
    evidence_sha256: str
    adopted_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "prior_phase": self.prior_phase.value,
            "adopter_pid": self.adopter_pid,
            "adopter_start_identity": self.adopter_start_identity,
            "correlation_id": self.correlation_id,
            "disposition": self.disposition.value,
            "resume_phase": self.resume_phase.value,
            "evidence_sha256": self.evidence_sha256,
            "adopted_at": self.adopted_at,
        }


@dataclass(frozen=True)
class MaintenanceManifest:
    schema_version: int
    operation_id: str
    operation: str
    operation_type: str
    descriptor_schema_version: int
    descriptor_hash: str
    registry_generation: str
    posture: str
    resource_profile: str
    daemon_was_running: bool
    intent_hash: str
    intent_correlation_id: str
    original_owner_pid: int
    original_owner_start_identity: str
    operation_journal_kind: str
    operation_journal_id: str
    phase: MaintenancePhase
    recovery_lineage: tuple[RecoveryAdoption, ...]
    frozen_identity: InstallationIdentity | None
    selected_identity: InstallationIdentity | None
    reopen_verification_sha256: str | None
    created_at: str
    updated_at: str
    manifest_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "operation_id": self.operation_id,
            "operation": self.operation,
            "operation_type": self.operation_type,
            "descriptor_schema_version": self.descriptor_schema_version,
            "descriptor_hash": self.descriptor_hash,
            "registry_generation": self.registry_generation,
            "posture": self.posture,
            "resource_profile": self.resource_profile,
            "daemon_was_running": self.daemon_was_running,
            "intent_hash": self.intent_hash,
            "intent_correlation_id": self.intent_correlation_id,
            "original_owner_pid": self.original_owner_pid,
            "original_owner_start_identity": self.original_owner_start_identity,
            "operation_journal_kind": self.operation_journal_kind,
            "operation_journal_id": self.operation_journal_id,
            "phase": self.phase.value,
            "recovery_lineage": [entry.as_dict() for entry in self.recovery_lineage],
            "frozen_identity": (
                None if self.frozen_identity is None else self.frozen_identity.as_dict()
            ),
            "selected_identity": (
                None if self.selected_identity is None else self.selected_identity.as_dict()
            ),
            "reopen_verification_sha256": self.reopen_verification_sha256,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "manifest_hash": self.manifest_hash,
        }


__all__ = ['MaintenancePhase', 'RecoveryDisposition', 'InstallationIdentity', 'RecoveryAdoption', 'MaintenanceManifest', 'MAINTENANCE_MANIFEST_SCHEMA_VERSION']
