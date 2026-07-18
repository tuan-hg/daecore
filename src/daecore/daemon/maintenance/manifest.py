"""Durable operation and recovery metadata for installation maintenance."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final

from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.lifecycle_gate import LifecycleLease, lifecycle_state_dir
from daecore.daemon.maintenance.intent import (
    MaintenanceIntent,
    _canonical_bytes,
    _fsync_parent,
    _hash_fields,
    _is_lower_hex,
    _is_unicode_scalar_text,
    _read_path,
    _unlink_path,
    maintenance_intent_path,
    read_maintenance_intent,
    validate_maintenance_lease,
)
from daecore.operations.contract import OperationPolicyBinding, Posture
from daecore.time_utils import format_time, parse_time, utc_now

# Version 2 added the operation policy binding (operation_type,
# descriptor_schema_version, descriptor_hash, registry_generation,
# resource_profile). There is no cross-version reader: a version-1 artifact
# refuses with the schema diagnostic below, which routes the operator to
# recover with the runtime that opened maintenance or to the documented
# manual runbook.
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


class MaintenanceManifestError(RuntimeError):
    """Base maintenance-operation manifest failure."""


class MaintenanceManifestIntegrityError(MaintenanceManifestError):
    """Persisted maintenance-operation metadata is unreadable or invalid."""


class MaintenanceManifestConflictError(MaintenanceManifestError):
    """Requested maintenance operation conflicts with durable authority."""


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
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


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
                None
                if self.selected_identity is None
                else self.selected_identity.as_dict()
            ),
            "reopen_verification_sha256": self.reopen_verification_sha256,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "manifest_hash": self.manifest_hash,
        }


_MANIFEST_KEYS = frozenset(MaintenanceManifest.__dataclass_fields__)
_ADOPTION_KEYS = frozenset(RecoveryAdoption.__dataclass_fields__)
_IDENTITY_KEYS = frozenset(InstallationIdentity.__dataclass_fields__)


def maintenance_manifest_path() -> Path:
    """Return the durable external maintenance-operation manifest path."""
    return lifecycle_state_dir() / "maintenance-operation.json"


def _nonblank(value: object) -> bool:
    return (
        _is_unicode_scalar_text(value)
        and bool(value.strip())
        and value == value.strip()
    )


def _parse_enum(enum_type: type[Enum], value: object, label: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise MaintenanceManifestIntegrityError(
            f"maintenance manifest {label} is invalid"
        ) from exc


def _optional_hex(value: object, length: int, label: str) -> str | None:
    if value is None:
        return None
    if not _is_lower_hex(value, length):
        raise MaintenanceManifestIntegrityError(
            f"maintenance manifest {label} is invalid"
        )
    return value


def _identity_from_dict(value: Any) -> InstallationIdentity:
    if not isinstance(value, dict) or set(value) != _IDENTITY_KEYS:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest installation identity is invalid"
        )
    if not _is_lower_hex(value["runtime_fingerprint"], 32):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest runtime fingerprint is invalid"
        )
    if not _is_lower_hex(value["store_semantic_sha256"], 64):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest store identity is invalid"
        )
    if not _nonblank(value["store_schema_version"]):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest store schema version is invalid"
        )
    for key in (
        "store_record_count",
        "projection_outbox_count",
        "projection_outbox_max_seq",
        "index_chunk_count",
    ):
        if type(value[key]) is not int or value[key] < 0:
            raise MaintenanceManifestIntegrityError(
                f"maintenance manifest {key.replace('_', ' ')} is invalid"
            )
    generation = value["index_generation"]
    if type(generation) is not int or generation < -1:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest index generation is invalid"
        )
    pointer_sha = _optional_hex(
        value["index_pointer_sha256"], 64, "index pointer identity"
    )
    index_sha = _optional_hex(
        value["index_semantic_sha256"], 64, "index semantic identity"
    )
    index_schema = value["index_schema_version"]
    if index_schema is not None and not _nonblank(index_schema):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest index schema version is invalid"
        )
    index_config = _optional_hex(
        value["index_config_hash"], 16, "index config identity"
    )
    source_watermark = value["source_indexed_at_micro"]
    if source_watermark is not None:
        if not _nonblank(source_watermark):
            raise MaintenanceManifestIntegrityError(
                "maintenance manifest source watermark is invalid"
            )
        try:
            numeric_watermark = float(source_watermark)
        except (TypeError, ValueError) as exc:
            raise MaintenanceManifestIntegrityError(
                "maintenance manifest source watermark is invalid"
            ) from exc
        if not math.isfinite(numeric_watermark) or numeric_watermark < 0:
            raise MaintenanceManifestIntegrityError(
                "maintenance manifest source watermark is invalid"
            )
    config_sha = _optional_hex(value["config_sha256"], 64, "config identity")
    config_signature = _optional_hex(
        value["config_index_signature"], 16, "config index signature"
    )
    captured_at = value["captured_at"]
    if parse_time(captured_at) is None:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest identity capture time is invalid"
        )
    if generation == -1:
        if any(
            item is not None
            for item in (pointer_sha, index_sha, index_schema, index_config)
        ) or value["index_chunk_count"] != 0:
            raise MaintenanceManifestIntegrityError(
                "maintenance manifest absent-index identity is inconsistent"
            )
    elif generation == 0 and pointer_sha is None:
        if index_sha is None:
            raise MaintenanceManifestIntegrityError(
                "maintenance manifest legacy index identity is incomplete"
            )
    elif pointer_sha is None or index_sha is None:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest present-index identity is incomplete"
        )
    return InstallationIdentity(
        runtime_fingerprint=value["runtime_fingerprint"],
        store_semantic_sha256=value["store_semantic_sha256"],
        store_schema_version=value["store_schema_version"],
        store_record_count=value["store_record_count"],
        projection_outbox_count=value["projection_outbox_count"],
        projection_outbox_max_seq=value["projection_outbox_max_seq"],
        index_generation=generation,
        index_pointer_sha256=pointer_sha,
        index_semantic_sha256=index_sha,
        index_schema_version=index_schema,
        index_config_hash=index_config,
        index_chunk_count=value["index_chunk_count"],
        source_indexed_at_micro=source_watermark,
        config_sha256=config_sha,
        config_index_signature=config_signature,
        captured_at=captured_at,
    )


def _optional_identity(value: Any) -> InstallationIdentity | None:
    if value is None:
        return None
    return _identity_from_dict(value)


def _adoption_from_dict(value: Any, expected_sequence: int) -> RecoveryAdoption:
    if not isinstance(value, dict) or set(value) != _ADOPTION_KEYS:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest recovery lineage is invalid"
        )
    sequence = value["sequence"]
    if type(sequence) is not int or sequence != expected_sequence:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest recovery sequence is invalid"
        )
    adopter_pid = value["adopter_pid"]
    if type(adopter_pid) is not int or adopter_pid <= 0:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest adopter PID is invalid"
        )
    adopter_start = value["adopter_start_identity"]
    if not _nonblank(adopter_start):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest adopter identity is invalid"
        )
    correlation_id = value["correlation_id"]
    if not _is_lower_hex(correlation_id, 32):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest adopter correlation is invalid"
        )
    evidence_sha256 = value["evidence_sha256"]
    if not _is_lower_hex(evidence_sha256, 64):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest recovery evidence is invalid"
        )
    adopted_at = value["adopted_at"]
    if parse_time(adopted_at) is None:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest adoption time is invalid"
        )
    return RecoveryAdoption(
        sequence=sequence,
        prior_phase=_parse_enum(
            MaintenancePhase,
            value["prior_phase"],
            "prior phase",
        ),
        adopter_pid=adopter_pid,
        adopter_start_identity=adopter_start,
        correlation_id=correlation_id,
        disposition=_parse_enum(
            RecoveryDisposition,
            value["disposition"],
            "recovery disposition",
        ),
        resume_phase=_parse_enum(
            MaintenancePhase,
            value["resume_phase"],
            "recovery resume phase",
        ),
        evidence_sha256=evidence_sha256,
        adopted_at=adopted_at,
    )


def _manifest_from_dict(value: Any) -> MaintenanceManifest:
    if not isinstance(value, dict):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest root is not an object"
        )
    # Version first, key set second: an artifact written by a different
    # runtime build must fail with the version diagnostic, not read as
    # field-level corruption.
    schema_version = value.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != MAINTENANCE_MANIFEST_SCHEMA_VERSION
    ):
        raise MaintenanceManifestIntegrityError(
            "unsupported maintenance manifest schema"
        )
    if set(value) != _MANIFEST_KEYS:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest fields do not match the supported schema"
        )
    operation_id = value["operation_id"]
    if not _is_lower_hex(operation_id, 32):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest operation id is invalid"
        )
    for key in (
        "operation",
        "operation_type",
        "resource_profile",
        "operation_journal_kind",
        "operation_journal_id",
        "original_owner_start_identity",
    ):
        if not _nonblank(value[key]):
            raise MaintenanceManifestIntegrityError(
                f"maintenance manifest {key.replace('_', ' ')} is invalid"
            )
    descriptor_schema_version = value["descriptor_schema_version"]
    if type(descriptor_schema_version) is not int or descriptor_schema_version <= 0:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest descriptor schema version is invalid"
        )
    for key in ("descriptor_hash", "registry_generation"):
        if not _is_lower_hex(value[key], 64):
            raise MaintenanceManifestIntegrityError(
                f"maintenance manifest {key.replace('_', ' ')} is invalid"
            )
    if value["posture"] != "offline":
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest posture is unsupported"
        )
    # Reads stay purely structural: no cross-check against the CURRENT
    # runtime's registry. A manifest written by a different build must remain
    # readable by status, spawn refusal, and recovery — otherwise a runtime
    # upgrade that touches the owning operation's descriptor presents an
    # in-flight recovery as artifact corruption and strands the installation.
    # Policy-binding drift is adjudication's call, where the refusal carries
    # recovery guidance.
    if value["operation"] != value["operation_type"]:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest operation identity is inconsistent"
        )
    if type(value["daemon_was_running"]) is not bool:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest daemon service state is invalid"
        )
    if not _is_lower_hex(value["intent_hash"], 64):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest intent hash is invalid"
        )
    if not _is_lower_hex(value["intent_correlation_id"], 32):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest intent correlation is invalid"
        )
    original_pid = value["original_owner_pid"]
    if type(original_pid) is not int or original_pid <= 0:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest original owner PID is invalid"
        )
    lineage_value = value["recovery_lineage"]
    if not isinstance(lineage_value, list):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest recovery lineage is invalid"
        )
    lineage = tuple(
        _adoption_from_dict(item, sequence)
        for sequence, item in enumerate(lineage_value, start=1)
    )
    created_at = value["created_at"]
    updated_at = value["updated_at"]
    created = parse_time(created_at)
    updated = parse_time(updated_at)
    if created is None or updated is None or updated < created:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest timestamps are invalid"
        )
    manifest_hash = value["manifest_hash"]
    if not _is_lower_hex(manifest_hash, 64):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest hash is invalid"
        )
    fields = {key: value[key] for key in _MANIFEST_KEYS if key != "manifest_hash"}
    if manifest_hash != _hash_fields(fields):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest hash mismatch"
        )
    reopen_verification = value["reopen_verification_sha256"]
    if reopen_verification is not None and not _is_lower_hex(
        reopen_verification, 64
    ):
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest reopen verification is invalid"
        )
    return MaintenanceManifest(
        schema_version=schema_version,
        operation_id=operation_id,
        operation=value["operation"],
        operation_type=value["operation_type"],
        descriptor_schema_version=descriptor_schema_version,
        descriptor_hash=value["descriptor_hash"],
        registry_generation=value["registry_generation"],
        posture=value["posture"],
        resource_profile=value["resource_profile"],
        daemon_was_running=value["daemon_was_running"],
        intent_hash=value["intent_hash"],
        intent_correlation_id=value["intent_correlation_id"],
        original_owner_pid=original_pid,
        original_owner_start_identity=value["original_owner_start_identity"],
        operation_journal_kind=value["operation_journal_kind"],
        operation_journal_id=value["operation_journal_id"],
        phase=_parse_enum(MaintenancePhase, value["phase"], "phase"),
        recovery_lineage=lineage,
        frozen_identity=_optional_identity(value["frozen_identity"]),
        selected_identity=_optional_identity(value["selected_identity"]),
        reopen_verification_sha256=reopen_verification,
        created_at=created_at,
        updated_at=updated_at,
        manifest_hash=manifest_hash,
    )


def read_maintenance_manifest() -> MaintenanceManifest | None:
    """Read and strictly validate the durable operation manifest."""
    path = maintenance_manifest_path()
    try:
        raw = _read_path(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MaintenanceManifestIntegrityError(
            f"cannot read maintenance manifest: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest is not valid JSON"
        ) from exc
    try:
        return _manifest_from_dict(value)
    except UnicodeError as exc:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest contains invalid Unicode"
        ) from exc


def _with_hash(fields: dict[str, Any]) -> MaintenanceManifest:
    return _manifest_from_dict(
        {
            **fields,
            "manifest_hash": _hash_fields(fields),
        }
    )


def _publish(record: MaintenanceManifest) -> None:
    path = maintenance_manifest_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot prepare maintenance manifest storage: {type(exc).__name__}: {exc}"
        ) from exc
    if not atomic_write_bytes(path, _canonical_bytes(record.as_dict()) + b"\n"):
        raise MaintenanceManifestError("cannot durably publish maintenance manifest")
    if read_maintenance_manifest() != record:
        raise MaintenanceManifestIntegrityError(
            "published maintenance manifest does not match the requested state"
        )


def _same_initial_manifest(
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
        and manifest.operation_type == operation_binding.operation_type
        and manifest.descriptor_schema_version
        == operation_binding.descriptor_schema_version
        and manifest.descriptor_hash == operation_binding.descriptor_hash
        and manifest.registry_generation == operation_binding.registry_generation
        and manifest.posture == operation_binding.effective_posture.value
        and manifest.resource_profile == operation_binding.resource_profile
        and manifest.intent_hash == intent.intent_hash
        and manifest.intent_correlation_id == intent.correlation_id
        and manifest.original_owner_pid == intent.owner_pid
        and manifest.original_owner_start_identity == intent.owner_start_identity
        and manifest.operation_journal_kind == journal_kind
        and manifest.operation_journal_id == journal_id
        and manifest.daemon_was_running is daemon_was_running
    )


def begin_maintenance_manifest(
    *,
    lease: LifecycleLease,
    intent: MaintenanceIntent,
    operation_journal_kind: str,
    operation_journal_id: str,
    daemon_was_running: bool,
    operation_binding: OperationPolicyBinding,
) -> MaintenanceManifest:
    """Publish the initial operation manifest after durable intent exists."""
    owner_pid, owner_start = validate_maintenance_lease(lease)
    current_intent = read_maintenance_intent()
    if current_intent != intent:
        raise MaintenanceManifestConflictError(
            "maintenance intent does not match the requested manifest"
        )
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
    if operation_binding.effective_posture is not Posture.OFFLINE:
        raise MaintenanceManifestConflictError(
            "maintenance operation binding is not offline"
        )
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
    if not _nonblank(operation_journal_kind) or not _nonblank(operation_journal_id):
        raise MaintenanceManifestConflictError(
            "operation journal identity is invalid"
        )
    if type(daemon_was_running) is not bool:
        raise MaintenanceManifestConflictError(
            "daemon service state is invalid"
        )
    existing = read_maintenance_manifest()
    if existing is not None:
        if _same_initial_manifest(
            existing,
            intent,
            operation_journal_kind,
            operation_journal_id,
            daemon_was_running,
            operation_binding,
        ):
            return existing
        raise MaintenanceManifestConflictError(
            "durable maintenance manifest belongs to another operation"
        )
    now = format_time(utc_now())
    fields: dict[str, Any] = {
        "schema_version": MAINTENANCE_MANIFEST_SCHEMA_VERSION,
        "operation_id": uuid.uuid4().hex,
        "operation": intent.operation,
        "operation_type": operation_binding.operation_type,
        "descriptor_schema_version": operation_binding.descriptor_schema_version,
        "descriptor_hash": operation_binding.descriptor_hash,
        "registry_generation": operation_binding.registry_generation,
        "posture": operation_binding.effective_posture.value,
        "resource_profile": operation_binding.resource_profile,
        "daemon_was_running": daemon_was_running,
        "intent_hash": intent.intent_hash,
        "intent_correlation_id": intent.correlation_id,
        "original_owner_pid": intent.owner_pid,
        "original_owner_start_identity": intent.owner_start_identity,
        "operation_journal_kind": operation_journal_kind,
        "operation_journal_id": operation_journal_id,
        "phase": MaintenancePhase.ENTERING.value,
        "recovery_lineage": [],
        "frozen_identity": None,
        "selected_identity": None,
        "reopen_verification_sha256": None,
        "created_at": now,
        "updated_at": now,
    }
    record = _with_hash(fields)
    _publish(record)
    return record


def _adoption_matches(
    entry: RecoveryAdoption,
    *,
    lease: LifecycleLease,
    owner_pid: int,
    owner_start: str,
    disposition: RecoveryDisposition,
    resume_phase: MaintenancePhase,
    evidence_sha256: str,
) -> bool:
    return (
        entry.adopter_pid == owner_pid
        and entry.adopter_start_identity == owner_start
        and entry.correlation_id == lease.correlation_id
        and entry.disposition is disposition
        and entry.resume_phase is resume_phase
        and entry.evidence_sha256 == evidence_sha256
    )


def adopt_maintenance_manifest(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> MaintenanceManifest:
    """Append a journal-authorized recovery owner without changing intent."""
    owner_pid, owner_start = validate_maintenance_lease(lease)
    intent = read_maintenance_intent()
    if intent is None:
        raise MaintenanceManifestConflictError("maintenance intent is missing")
    manifest = read_maintenance_manifest()
    if manifest is None:
        raise MaintenanceManifestConflictError("maintenance manifest is missing")
    from daecore.daemon.maintenance.adjudication import (
        MaintenanceRecoveryAdjudicationError,
        RecoveryDecisionKind,
        _validate_runtime_decision_integrity,
        validate_recovery_decision,
    )

    try:
        _validate_runtime_decision_integrity(decision)
        if manifest.recovery_lineage:
            latest = manifest.recovery_lineage[-1]
            if latest.correlation_id == lease.correlation_id:
                if (
                    decision.kind
                    in {
                        RecoveryDecisionKind.SELECT_IDENTITY,
                        RecoveryDecisionKind.APPLY_OPERATION_JOURNAL,
                    }
                    and decision.operation_type == intent.operation
                    and decision.expected_intent_hash == intent.intent_hash
                    and decision.expected_correlation_id == intent.correlation_id
                    and decision.operation_journal_kind
                    == manifest.operation_journal_kind
                    and decision.operation_journal_id
                    == manifest.operation_journal_id
                    and isinstance(decision.disposition, RecoveryDisposition)
                    and isinstance(decision.resume_phase, MaintenancePhase)
                    and _adoption_matches(
                        latest,
                        lease=lease,
                        owner_pid=owner_pid,
                        owner_start=owner_start,
                        disposition=decision.disposition,
                        resume_phase=decision.resume_phase,
                        evidence_sha256=decision.evidence_sha256,
                    )
                ):
                    return manifest
                raise MaintenanceManifestConflictError(
                    "recovery lease conflicts with its recorded adoption"
                )
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc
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
        raise MaintenanceManifestConflictError(
            "recovery disposition is invalid"
        )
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
    if not _is_lower_hex(evidence_sha256, 64):
        raise MaintenanceManifestConflictError(
            "recovery evidence hash is invalid"
        )
    if (
        disposition is RecoveryDisposition.ROLL_FORWARD
        and manifest.frozen_identity is None
    ):
        raise MaintenanceManifestConflictError(
            "roll-forward recovery requires a frozen identity"
        )
    now = format_time(utc_now())
    entry = RecoveryAdoption(
        sequence=len(manifest.recovery_lineage) + 1,
        prior_phase=manifest.phase,
        adopter_pid=owner_pid,
        adopter_start_identity=owner_start,
        correlation_id=lease.correlation_id,
        disposition=disposition,
        resume_phase=resume_phase,
        evidence_sha256=evidence_sha256,
        adopted_at=now,
    )
    fields = replace(
        manifest,
        phase=MaintenancePhase.RECOVERY_REQUIRED,
        recovery_lineage=(*manifest.recovery_lineage, entry),
        updated_at=now,
        manifest_hash="",
    ).as_dict()
    fields.pop("manifest_hash")
    adopted = _with_hash(fields)
    _publish(adopted)
    return adopted


def _rehash_manifest(manifest: MaintenanceManifest) -> MaintenanceManifest:
    fields = manifest.as_dict()
    fields.pop("manifest_hash")
    return _with_hash(fields)


def _authorized_manifest(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
) -> tuple[MaintenanceManifest, MaintenanceIntent]:
    owner_pid, owner_start = validate_maintenance_lease(lease)
    manifest = read_maintenance_manifest()
    if manifest is None:
        raise MaintenanceManifestConflictError("maintenance manifest is missing")
    if manifest.manifest_hash != expected_manifest_hash:
        raise MaintenanceManifestConflictError("maintenance manifest hash mismatch")
    intent = read_maintenance_intent()
    if intent is None:
        raise MaintenanceManifestConflictError("maintenance intent is missing")
    if (
        manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or lease.operation != manifest.operation
    ):
        raise MaintenanceManifestConflictError(
            "maintenance coordinator authority is inconsistent"
        )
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
    return manifest, intent


_PHASE_TRANSITIONS: Final[dict[MaintenancePhase, frozenset[MaintenancePhase]]] = {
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


def _advance_manifest(
    manifest: MaintenanceManifest,
    *,
    target_phase: MaintenancePhase,
    installation_identity: InstallationIdentity | None,
    verification_sha256: str | None,
) -> MaintenanceManifest:
    if target_phase is MaintenancePhase.FENCED:
        if installation_identity is None:
            raise MaintenanceManifestConflictError(
                "fenced phase requires a complete installation identity"
            )
        frozen_identity = _identity_from_dict(installation_identity.as_dict())
        selected_identity = manifest.selected_identity
    else:
        if target_phase is not MaintenancePhase.VERIFYING and installation_identity is not None:
            raise MaintenanceManifestConflictError(
                "installation identity is not accepted for this phase transition"
            )
        frozen_identity = manifest.frozen_identity
        selected_identity = manifest.selected_identity
    if target_phase is MaintenancePhase.VERIFYING:
        if installation_identity is None:
            raise MaintenanceManifestConflictError(
                "verifying phase requires a selected installation identity"
            )
        selected_identity = _identity_from_dict(installation_identity.as_dict())
    if target_phase is MaintenancePhase.REOPENING:
        if not _is_lower_hex(verification_sha256, 64):
            raise MaintenanceManifestConflictError(
                "reopening requires exact verification evidence"
            )
        reopen_verification = verification_sha256
    else:
        if verification_sha256 is not None:
            raise MaintenanceManifestConflictError(
                "verification evidence is not accepted for this phase transition"
            )
        reopen_verification = manifest.reopen_verification_sha256
    advanced = replace(
        manifest,
        phase=target_phase,
        frozen_identity=frozen_identity,
        selected_identity=selected_identity,
        reopen_verification_sha256=reopen_verification,
        updated_at=format_time(utc_now()),
        manifest_hash="",
    )
    return _rehash_manifest(advanced)


def transition_maintenance_manifest(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
    target_phase: MaintenancePhase,
    installation_identity: InstallationIdentity | None = None,
    verification_sha256: str | None = None,
) -> MaintenanceManifest:
    """Advance the normal phase machine under exact coordinator authority."""
    manifest, _intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    if not isinstance(target_phase, MaintenancePhase):
        raise MaintenanceManifestConflictError("maintenance target phase is invalid")
    if target_phase not in _PHASE_TRANSITIONS[manifest.phase]:
        if manifest.phase is MaintenancePhase.RECOVERY_REQUIRED:
            raise MaintenanceManifestConflictError(
                "recovery-required maintenance must resume through its adoption"
            )
        raise MaintenanceManifestConflictError(
            f"maintenance phase transition {manifest.phase.value} -> "
            f"{target_phase.value} is not permitted"
        )
    advanced = _advance_manifest(
        manifest,
        target_phase=target_phase,
        installation_identity=installation_identity,
        verification_sha256=verification_sha256,
    )
    _publish(advanced)
    return advanced


def resume_adopted_maintenance(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
    installation_identity: InstallationIdentity | None = None,
    verification_sha256: str | None = None,
) -> MaintenanceManifest:
    """Resume only the exact phase authorized by the latest adoption proof."""
    manifest, _intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    if manifest.phase is not MaintenancePhase.RECOVERY_REQUIRED:
        raise MaintenanceManifestConflictError(
            "maintenance operation is not awaiting recovery"
        )
    if not manifest.recovery_lineage:
        raise MaintenanceManifestConflictError(
            "maintenance recovery has no adopted coordinator"
        )
    target_phase = manifest.recovery_lineage[-1].resume_phase
    resumed = _advance_manifest(
        manifest,
        target_phase=target_phase,
        installation_identity=installation_identity,
        verification_sha256=verification_sha256,
    )
    _publish(resumed)
    return resumed


def complete_maintenance_reopen(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
    expected_intent_hash: str,
) -> bool:
    """Commit reopening by removing the manifest, then the spawn barrier."""
    manifest, intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    if manifest.phase is not MaintenancePhase.REOPENING:
        raise MaintenanceManifestConflictError(
            "maintenance operation has not reached reopening"
        )
    if manifest.reopen_verification_sha256 is None:
        raise MaintenanceManifestConflictError(
            "maintenance reopening has no verification evidence"
        )
    if intent.intent_hash != expected_intent_hash:
        raise MaintenanceManifestConflictError("maintenance intent hash mismatch")
    manifest_path = maintenance_manifest_path()
    intent_path = maintenance_intent_path()
    try:
        _unlink_path(manifest_path)
        _fsync_parent(manifest_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance manifest: {type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_manifest() is not None:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest remained after reopening"
        )
    try:
        _unlink_path(intent_path)
        _fsync_parent(intent_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance intent: {type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError(
            "maintenance intent remained after reopening"
        )
    return True


def abort_maintenance_entry(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
    expected_intent_hash: str,
) -> bool:
    """Remove an exact provisional entry before operation work can begin."""
    manifest, intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    if manifest.phase is not MaintenancePhase.ENTERING:
        raise MaintenanceManifestConflictError(
            "only an entering maintenance operation can abort cleanly"
        )
    if (
        manifest.frozen_identity is not None
        or manifest.selected_identity is not None
        or manifest.recovery_lineage
        or manifest.reopen_verification_sha256 is not None
    ):
        raise MaintenanceManifestConflictError(
            "maintenance entry already contains operation or recovery evidence"
        )
    if intent.intent_hash != expected_intent_hash:
        raise MaintenanceManifestConflictError("maintenance intent hash mismatch")
    manifest_path = maintenance_manifest_path()
    intent_path = maintenance_intent_path()
    try:
        _unlink_path(manifest_path)
        _fsync_parent(manifest_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove provisional maintenance manifest: {type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_manifest() is not None:
        raise MaintenanceManifestIntegrityError(
            "provisional maintenance manifest remained after abort"
        )
    try:
        _unlink_path(intent_path)
        _fsync_parent(intent_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove provisional maintenance intent: {type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError(
            "provisional maintenance intent remained after abort"
        )
    return True


def clear_intent_only_recovery(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> bool:
    """Clear a dead-owner intent only when no operation manifest exists."""
    validate_maintenance_lease(lease)
    intent = read_maintenance_intent()
    if intent is None:
        raise MaintenanceManifestConflictError("maintenance intent is missing")
    manifest = read_maintenance_manifest()
    from daecore.daemon.maintenance.adjudication import (
        MaintenanceRecoveryAdjudicationError,
        RecoveryDecisionKind,
        validate_recovery_decision,
    )

    try:
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc
    if decision.kind is not RecoveryDecisionKind.CLEAR_INTENT_ONLY:
        raise MaintenanceManifestConflictError(
            "maintenance recovery decision does not authorize intent removal"
        )
    if lease.operation != intent.operation:
        raise MaintenanceManifestConflictError(
            "recovery lease operation does not match the maintenance intent"
        )
    path = maintenance_intent_path()
    try:
        _unlink_path(path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance intent: {type(exc).__name__}: {exc}"
        ) from exc
    _fsync_parent(path)
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError(
            "maintenance intent remained after recovery removal"
        )
    return True


def abort_provisional_maintenance_recovery(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> bool:
    """Remove a dead owner's exact pre-frozen manifest and intent."""
    validate_maintenance_lease(lease)
    intent = read_maintenance_intent()
    if intent is None:
        raise MaintenanceManifestConflictError("maintenance intent is missing")
    manifest = read_maintenance_manifest()
    if manifest is None:
        raise MaintenanceManifestConflictError("maintenance manifest is missing")
    from daecore.daemon.maintenance.adjudication import (
        MaintenanceRecoveryAdjudicationError,
        RecoveryDecisionKind,
        validate_recovery_decision,
    )

    try:
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    except MaintenanceRecoveryAdjudicationError as exc:
        raise MaintenanceManifestConflictError(str(exc)) from exc
    if decision.kind is not RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
        raise MaintenanceManifestConflictError(
            "maintenance recovery decision does not authorize entry abort"
        )
    if lease.operation != manifest.operation:
        raise MaintenanceManifestConflictError(
            "recovery lease operation does not match the manifest"
        )
    manifest_path = maintenance_manifest_path()
    intent_path = maintenance_intent_path()
    try:
        _unlink_path(manifest_path)
        _fsync_parent(manifest_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            "cannot remove provisional maintenance manifest: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_manifest() is not None:
        raise MaintenanceManifestIntegrityError(
            "provisional maintenance manifest remained after recovery"
        )
    try:
        _unlink_path(intent_path)
        _fsync_parent(intent_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            "cannot remove provisional maintenance intent: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError(
            "provisional maintenance intent remained after recovery"
        )
    return True


__all__ = [
    "InstallationIdentity",
    "MAINTENANCE_MANIFEST_SCHEMA_VERSION",
    "MaintenanceManifest",
    "MaintenanceManifestConflictError",
    "MaintenanceManifestError",
    "MaintenanceManifestIntegrityError",
    "MaintenancePhase",
    "RecoveryAdoption",
    "RecoveryDisposition",
    "abort_maintenance_entry",
    "abort_provisional_maintenance_recovery",
    "adopt_maintenance_manifest",
    "begin_maintenance_manifest",
    "clear_intent_only_recovery",
    "complete_maintenance_reopen",
    "maintenance_manifest_path",
    "read_maintenance_manifest",
    "resume_adopted_maintenance",
    "transition_maintenance_manifest",
]
