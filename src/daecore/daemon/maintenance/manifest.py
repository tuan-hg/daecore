"""Durable operation and recovery metadata for installation maintenance."""

from __future__ import annotations

import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryAdjudicationError,
    RecoveryDecisionKind,
    validate_recovery_decision,
)
from daecore.daemon.maintenance.intent import (
    MaintenanceIntent,
    _copy_path,
    _json_or_copy,
    _read_path,
    _restore_from_copy,
    _unlink_record,
    _write_record,
    maintenance_intent_path,
    read_maintenance_intent,
    validate_maintenance_lease,
)
from daecore.daemon.maintenance.records import (
    MAINTENANCE_MANIFEST_SCHEMA_VERSION,
    InstallationIdentity,
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryAdoption,
)
from daecore.lifecycle_gate import LifecycleLease, lifecycle_state_dir
from daecore.operation_files import remove_file, replace_file, sync_parent
from daecore.operations.contract import OperationPolicyBinding
from daecore.private_files import control_directory
from daecore.relay_support import protocol
from daecore.relay_support.protocol import canonical_json_bytes as _canonical_bytes
from daecore.time_utils import format_time, utc_now

from ._manifest_errors import (
    MaintenanceManifestConflictError,
    MaintenanceManifestError,
    MaintenanceManifestIntegrityError,
)
from ._manifest_rules import (
    PHASE_TRANSITIONS,
    advance_manifest,
    require_coordinator,
    same_initial_manifest,
    validate_adoption,
    validate_current_binding,
    validate_initial_owner,
)
from ._manifest_validation import manifest_from_dict, manifest_with_hash, nonblank


def maintenance_manifest_path() -> Path:
    """Return the durable external maintenance-operation manifest path."""
    return lifecycle_state_dir() / protocol.MAINTENANCE_MANIFEST_NAME


def read_maintenance_manifest(path: Path | None = None) -> MaintenanceManifest | None:
    """Read and strictly validate the durable operation manifest."""
    path = maintenance_manifest_path() if path is None else Path(path)
    try:
        raw = _read_path(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MaintenanceManifestIntegrityError(
            f"cannot read maintenance manifest: {exception_text.reason(exc)}"
        ) from exc
    return _parse_manifest(path, raw)


def restore_torn_records() -> None:
    """Rewrite a torn intent or manifest from its second copy.

    The recovery holding the maintenance lease calls this first, so the old daemon, older releases
    and every removal see whole records again, not only the readers here that know the copy.
    """
    for path in (maintenance_intent_path(), maintenance_manifest_path()):
        _restore_from_copy(path, atomic_write_bytes)


def _parse_manifest(path: Path, raw: bytes) -> MaintenanceManifest:
    value = _json_or_copy(path, raw, MaintenanceManifestIntegrityError("maintenance manifest is not valid JSON"))
    try:
        return manifest_from_dict(value)
    except UnicodeError as exc:
        raise MaintenanceManifestIntegrityError(
            "maintenance manifest contains invalid Unicode"
        ) from exc


def _publish(record: MaintenanceManifest) -> None:
    path = maintenance_manifest_path()
    try:
        with control_directory(path.parent, create=True, trusted=True):
            if not _write_record(path, _canonical_bytes(record.as_dict()) + b"\n", atomic_write_bytes):
                raise MaintenanceManifestError("cannot durably publish maintenance manifest")
            published = read_maintenance_manifest()
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot prepare maintenance manifest storage: {exception_text.reason(exc)}"
        ) from exc
    if published != record:
        raise MaintenanceManifestIntegrityError(
            "published maintenance manifest does not match the requested state"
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
    validate_initial_owner(lease, intent, operation_binding, (owner_pid, owner_start))
    validate_current_binding(operation_binding)
    if not nonblank(operation_journal_kind) or not nonblank(operation_journal_id):
        raise MaintenanceManifestConflictError("operation journal identity is invalid")
    if type(daemon_was_running) is not bool:
        raise MaintenanceManifestConflictError("daemon service state is invalid")
    existing = read_maintenance_manifest()
    if existing is not None:
        if same_initial_manifest(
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
    record = manifest_with_hash(fields)
    _publish(record)
    return record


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
    if validate_adoption(manifest, intent, lease, decision, (owner_pid, owner_start)):
        return manifest
    disposition = decision.disposition
    resume_phase = decision.resume_phase
    evidence_sha256 = decision.evidence_sha256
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
    adopted = manifest_with_hash(fields)
    _publish(adopted)
    return adopted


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
    require_coordinator(manifest, intent, lease, (owner_pid, owner_start))
    return manifest, intent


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
    if target_phase not in PHASE_TRANSITIONS[manifest.phase]:
        if manifest.phase is MaintenancePhase.RECOVERY_REQUIRED:
            raise MaintenanceManifestConflictError(
                "recovery-required maintenance must resume through its adoption"
            )
        raise MaintenanceManifestConflictError(
            f"maintenance phase transition {manifest.phase.value} -> "
            f"{target_phase.value} is not permitted"
        )
    advanced = advance_manifest(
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
        raise MaintenanceManifestConflictError("maintenance operation is not awaiting recovery")
    if not manifest.recovery_lineage:
        raise MaintenanceManifestConflictError("maintenance recovery has no adopted coordinator")
    target_phase = manifest.recovery_lineage[-1].resume_phase
    resumed = advance_manifest(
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
    completed_path: Path | None = None,
) -> bool:
    """Retire the verified manifest, then remove the spawn barrier.

    An owner with unfinished cleanup retains the exact manifest at its supplied
    same-volume work path. That record remains proof after the barrier is gone.
    """
    manifest, intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    if manifest.phase is not MaintenancePhase.REOPENING:
        raise MaintenanceManifestConflictError("maintenance operation has not reached reopening")
    if manifest.reopen_verification_sha256 is None:
        raise MaintenanceManifestConflictError("maintenance reopening has no verification evidence")
    if intent.intent_hash != expected_intent_hash:
        raise MaintenanceManifestConflictError("maintenance intent hash mismatch")
    return _retire_verified_records(completed_path)


def _retire_verified_records(completed_path: Path | None) -> bool:
    """Retain completion proof when requested, then remove the spawn barrier."""
    manifest_path = maintenance_manifest_path()
    intent_path = maintenance_intent_path()
    try:
        if completed_path is None:
            _unlink_record(manifest_path)
        else:
            if file_probe.path_exists(completed_path, follow_symlinks=False):
                raise MaintenanceManifestConflictError('completed maintenance record already exists')
            try:
                remove_file(_copy_path(manifest_path), timeout=0.5)
            except FileNotFoundError:
                pass
            replace_file(manifest_path, completed_path)
            sync_parent(completed_path)
        sync_parent(manifest_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance manifest: {exception_text.reason(exc)}"
        ) from exc
    if read_maintenance_manifest() is not None:
        raise MaintenanceManifestIntegrityError("maintenance manifest remained after reopening")
    try:
        _unlink_record(intent_path)
        sync_parent(intent_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance intent: {exception_text.reason(exc)}"
        ) from exc
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError("maintenance intent remained after reopening")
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
    return _remove_provisional_records(outcome="abort")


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
        _unlink_record(path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove maintenance intent: {exception_text.reason(exc)}"
        ) from exc
    sync_parent(path)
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
    return _remove_provisional_records(outcome="recovery")


def _remove_provisional_records(*, outcome: str) -> bool:
    """Retire the provisional manifest before lifting its intent barrier."""
    manifest_path = maintenance_manifest_path()
    intent_path = maintenance_intent_path()
    try:
        _unlink_record(manifest_path)
        sync_parent(manifest_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove provisional maintenance manifest: {exception_text.reason(exc)}"
        ) from exc
    if read_maintenance_manifest() is not None:
        raise MaintenanceManifestIntegrityError(
            f"provisional maintenance manifest remained after {outcome}"
        )
    try:
        _unlink_record(intent_path)
        sync_parent(intent_path)
    except OSError as exc:
        raise MaintenanceManifestError(
            f"cannot remove provisional maintenance intent: {exception_text.reason(exc)}"
        ) from exc
    if read_maintenance_intent() is not None:
        raise MaintenanceManifestIntegrityError(
            f"provisional maintenance intent remained after {outcome}"
        )
    return True


__all__ = [
    "MaintenanceManifestConflictError",
    "MaintenanceManifestError",
    "MaintenanceManifestIntegrityError",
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
