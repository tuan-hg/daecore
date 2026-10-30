"""Decode persisted maintenance records without consulting the runtime registry."""
from __future__ import annotations

import math
from enum import Enum
from typing import Any

from daecore.relay_support.protocol import canonical_sha256, is_lower_hex, is_unicode_scalar_text
from daecore.time_utils import parse_time

from ._manifest_errors import MaintenanceManifestIntegrityError
from .records import (
    MAINTENANCE_MANIFEST_SCHEMA_VERSION,
    InstallationIdentity,
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryAdoption,
    RecoveryDisposition,
)

_MANIFEST_KEYS = frozenset(MaintenanceManifest.__dataclass_fields__)
_ADOPTION_KEYS = frozenset(RecoveryAdoption.__dataclass_fields__)
_IDENTITY_KEYS = frozenset(InstallationIdentity.__dataclass_fields__)


def nonblank(value: object) -> bool:
    return is_unicode_scalar_text(value) and bool(value.strip()) and value == value.strip()


def _invalid(label: str) -> MaintenanceManifestIntegrityError:
    return MaintenanceManifestIntegrityError(f"maintenance manifest {label} is invalid")


def _parse_enum(enum_type: type[Enum], value: object, label: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(label) from exc


def _require_hex(value: object, length: int, label: str) -> Any:
    if not is_lower_hex(value, length):
        raise _invalid(label)
    return value


def _optional_hex(value: object, length: int, label: str) -> Any:
    return None if value is None else _require_hex(value, length, label)


def _require_text(value: object, label: str) -> Any:
    if not nonblank(value):
        raise _invalid(label)
    return value


def _require_integer(value: object, minimum: int, label: str) -> Any:
    if type(value) is not int or value < minimum:
        raise _invalid(label)
    return value


def _require_time(value: object, label: str) -> Any:
    if parse_time(value) is None:
        raise _invalid(label)
    return value


def identity_from_dict(value: Any) -> InstallationIdentity:
    if not isinstance(value, dict) or set(value) != _IDENTITY_KEYS:
        raise _invalid("installation identity")
    _validate_store_identity(value)
    _validate_index_fields(value)
    _validate_source_watermark(value["source_indexed_at_micro"])
    _optional_hex(value["config_sha256"], 64, "config identity")
    _optional_hex(value["config_index_signature"], 16, "config index signature")
    _require_time(value["captured_at"], "identity capture time")
    _validate_index_presence(value)
    return InstallationIdentity(**value)


def _validate_store_identity(value: dict[str, Any]) -> None:
    _require_hex(value["runtime_fingerprint"], 32, "runtime fingerprint")
    _require_hex(value["store_semantic_sha256"], 64, "store identity")
    _require_text(value["store_schema_version"], "store schema version")
    for key in (
        "store_record_count",
        "projection_outbox_count",
        "projection_outbox_max_seq",
        "index_chunk_count",
    ):
        _require_integer(value[key], 0, key.replace('_', ' '))


def _validate_index_fields(value: dict[str, Any]) -> None:
    _require_integer(value["index_generation"], -1, "index generation")
    _optional_hex(value["index_pointer_sha256"], 64, "index pointer identity")
    _optional_hex(value["index_semantic_sha256"], 64, "index semantic identity")
    if value["index_schema_version"] is not None:
        _require_text(value["index_schema_version"], "index schema version")
    _optional_hex(value["index_config_hash"], 16, "index config identity")


def _validate_source_watermark(value: Any) -> None:
    if value is None:
        return
    _require_text(value, "source watermark")
    try:
        numeric_watermark = float(value)
    except (TypeError, ValueError) as exc:
        raise _invalid("source watermark") from exc
    if not math.isfinite(numeric_watermark) or numeric_watermark < 0:
        raise _invalid("source watermark")


def _validate_index_presence(value: dict[str, Any]) -> None:
    generation = value["index_generation"]
    pointer_sha = value["index_pointer_sha256"]
    index_sha = value["index_semantic_sha256"]
    if generation == -1:
        index_fields = (pointer_sha, index_sha, value["index_schema_version"], value["index_config_hash"])
        if any(item is not None for item in index_fields) or value["index_chunk_count"] != 0:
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


def _optional_identity(value: Any) -> InstallationIdentity | None:
    return None if value is None else identity_from_dict(value)


def _adoption_from_dict(value: Any, expected_sequence: int) -> RecoveryAdoption:
    if not isinstance(value, dict) or set(value) != _ADOPTION_KEYS:
        raise _invalid("recovery lineage")
    sequence = value["sequence"]
    if type(sequence) is not int or sequence != expected_sequence:
        raise _invalid("recovery sequence")
    adopter_pid = _require_integer(value["adopter_pid"], 1, "adopter PID")
    adopter_start = _require_text(value["adopter_start_identity"], "adopter identity")
    correlation_id = _require_hex(value["correlation_id"], 32, "adopter correlation")
    evidence_sha256 = _require_hex(value["evidence_sha256"], 64, "recovery evidence")
    adopted_at = _require_time(value["adopted_at"], "adoption time")
    return RecoveryAdoption(
        sequence=sequence,
        prior_phase=_parse_enum(MaintenancePhase, value["prior_phase"], "prior phase"),
        adopter_pid=adopter_pid,
        adopter_start_identity=adopter_start,
        correlation_id=correlation_id,
        disposition=_parse_enum(RecoveryDisposition, value["disposition"], "recovery disposition"),
        resume_phase=_parse_enum(MaintenancePhase, value["resume_phase"], "recovery resume phase"),
        evidence_sha256=evidence_sha256,
        adopted_at=adopted_at,
    )


def manifest_from_dict(value: Any) -> MaintenanceManifest:
    _validate_manifest_envelope(value)
    _validate_manifest_binding(value)
    _validate_manifest_owner(value)
    lineage_value = value["recovery_lineage"]
    if not isinstance(lineage_value, list):
        raise _invalid("recovery lineage")
    lineage = tuple(
        _adoption_from_dict(item, sequence) for sequence, item in enumerate(lineage_value, start=1)
    )
    _validate_manifest_integrity(value)
    return MaintenanceManifest(
        schema_version=value["schema_version"],
        operation_id=value["operation_id"],
        operation=value["operation"],
        operation_type=value["operation_type"],
        descriptor_schema_version=value["descriptor_schema_version"],
        descriptor_hash=value["descriptor_hash"],
        registry_generation=value["registry_generation"],
        posture=value["posture"],
        resource_profile=value["resource_profile"],
        daemon_was_running=value["daemon_was_running"],
        intent_hash=value["intent_hash"],
        intent_correlation_id=value["intent_correlation_id"],
        original_owner_pid=value["original_owner_pid"],
        original_owner_start_identity=value["original_owner_start_identity"],
        operation_journal_kind=value["operation_journal_kind"],
        operation_journal_id=value["operation_journal_id"],
        phase=_parse_enum(MaintenancePhase, value["phase"], "phase"),
        recovery_lineage=lineage,
        frozen_identity=_optional_identity(value["frozen_identity"]),
        selected_identity=_optional_identity(value["selected_identity"]),
        reopen_verification_sha256=value["reopen_verification_sha256"],
        created_at=value["created_at"],
        updated_at=value["updated_at"],
        manifest_hash=value["manifest_hash"],
    )


def _validate_manifest_envelope(value: Any) -> None:
    if not isinstance(value, dict):
        raise MaintenanceManifestIntegrityError("maintenance manifest root is not an object")
    # Version first, key set second: an artifact written by a different
    # runtime build must fail with the version diagnostic, not read as
    # field-level corruption.
    schema_version = value.get("schema_version")
    if type(schema_version) is not int or schema_version != MAINTENANCE_MANIFEST_SCHEMA_VERSION:
        raise MaintenanceManifestIntegrityError("unsupported maintenance manifest schema")
    if set(value) != _MANIFEST_KEYS:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest fields do not match the supported schema"
        )


def _validate_manifest_binding(value: dict[str, Any]) -> None:
    _require_hex(value["operation_id"], 32, "operation id")
    for key in (
        "operation", "operation_type", "resource_profile", "operation_journal_kind",
        "operation_journal_id", "original_owner_start_identity",
    ):
        _require_text(value[key], key.replace('_', ' '))
    _require_integer(value["descriptor_schema_version"], 1, "descriptor schema version")
    for key in ("descriptor_hash", "registry_generation"):
        _require_hex(value[key], 64, key.replace('_', ' '))
    if value["posture"] != "offline":
        raise MaintenanceManifestIntegrityError("maintenance manifest posture is unsupported")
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


def _validate_manifest_owner(value: dict[str, Any]) -> None:
    if type(value["daemon_was_running"]) is not bool:
        raise _invalid("daemon service state")
    _require_hex(value["intent_hash"], 64, "intent hash")
    _require_hex(value["intent_correlation_id"], 32, "intent correlation")
    _require_integer(value["original_owner_pid"], 1, "original owner PID")


def _validate_manifest_integrity(value: dict[str, Any]) -> None:
    created = parse_time(value["created_at"])
    updated = parse_time(value["updated_at"])
    if created is None or updated is None or updated < created:
        raise MaintenanceManifestIntegrityError("maintenance manifest timestamps are invalid")
    manifest_hash = _require_hex(value["manifest_hash"], 64, "hash")
    fields = {key: value[key] for key in _MANIFEST_KEYS if key != "manifest_hash"}
    if manifest_hash != canonical_sha256(fields):
        raise MaintenanceManifestIntegrityError("maintenance manifest hash mismatch")
    _optional_hex(value["reopen_verification_sha256"], 64, "reopen verification")


def manifest_with_hash(fields: dict[str, Any]) -> MaintenanceManifest:
    return manifest_from_dict({**fields, "manifest_hash": canonical_sha256(fields)})


def rehash_manifest(manifest: MaintenanceManifest) -> MaintenanceManifest:
    fields = manifest.as_dict()
    fields.pop("manifest_hash")
    return manifest_with_hash(fields)
