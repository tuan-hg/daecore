"""Durable operation and recovery metadata for installation maintenance."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.maintenance import recovery_evidence
from daecore.daemon.maintenance.decisions import RecoveryDecisionKind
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
from daecore.file_replace import remove_file, replace_file, sync_parent
from daecore.lifecycle_gate import LifecycleLease, lifecycle_state_dir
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
    Coordinator,
    advance_manifest,
    began_as,
    beginning_of,
    next_change_time,
    present,
    require,
    require_coordinator,
    require_transition,
    validate_adoption,
    validate_current_binding,
    validate_decision,
    validate_initial_owner,
)
from ._manifest_validation import manifest_from_dict, manifest_with_hash, nonblank, rehash_manifest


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
    """Rewrite a torn intent or manifest from its second copy, before recovery or an older release reads it."""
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


def _coordinator(lease: LifecycleLease) -> Coordinator:
    """The live process that holds this lease."""
    pid, start = validate_maintenance_lease(lease)
    return Coordinator(lease.operation, pid, start, lease.correlation_id)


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
    owner = _coordinator(lease)
    require(read_maintenance_intent() == intent, "maintenance intent does not match the requested manifest")
    validate_initial_owner(owner, intent, operation_binding)
    validate_current_binding(operation_binding)
    require(
        nonblank(operation_journal_kind) and nonblank(operation_journal_id),
        "operation journal identity is invalid",
    )
    require(type(daemon_was_running) is bool, "daemon service state is invalid")
    journal = operation_journal_kind, operation_journal_id
    beginning = beginning_of(intent, operation_binding, journal, daemon_was_running)
    existing = read_maintenance_manifest()
    if existing is not None:
        require(began_as(existing, beginning), "durable maintenance manifest belongs to another operation")
        return existing
    now = format_time(utc_now())
    record = manifest_with_hash({
        **beginning,
        "schema_version": MAINTENANCE_MANIFEST_SCHEMA_VERSION,
        "operation_id": uuid.uuid4().hex,
        "frozen_identity": None,
        "selected_identity": None,
        "reopen_verification_sha256": None,
        "created_at": now,
        "updated_at": now,
    })
    _publish(record)
    return record


def adopt_maintenance_manifest(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> MaintenanceManifest:
    """Append a journal-authorized recovery owner without changing intent."""
    owner = _coordinator(lease)
    intent = present(read_maintenance_intent(), "maintenance intent is missing")
    manifest = present(read_maintenance_manifest(), "maintenance manifest is missing")
    if validate_adoption(manifest, intent, owner, decision):
        return manifest
    now = next_change_time(manifest)
    entry = RecoveryAdoption(
        sequence=len(manifest.recovery_lineage) + 1,
        prior_phase=manifest.phase,
        adopter_pid=owner.pid,
        adopter_start_identity=owner.start,
        correlation_id=owner.correlation_id,
        disposition=decision.disposition,
        resume_phase=decision.resume_phase,
        evidence_sha256=decision.evidence_sha256,
        adopted_at=now,
    )
    adopted = rehash_manifest(replace(
        manifest,
        phase=MaintenancePhase.RECOVERY_REQUIRED,
        recovery_lineage=(*manifest.recovery_lineage, entry),
        updated_at=now,
        manifest_hash="",
    ))
    _publish(adopted)
    return adopted


def _authorized_manifest(
    *,
    lease: LifecycleLease,
    expected_manifest_hash: str,
) -> tuple[MaintenanceManifest, MaintenanceIntent]:
    owner = _coordinator(lease)
    manifest = present(read_maintenance_manifest(), "maintenance manifest is missing")
    require(manifest.manifest_hash == expected_manifest_hash, "maintenance manifest hash mismatch")
    intent = present(read_maintenance_intent(), "maintenance intent is missing")
    require_coordinator(manifest, intent, owner)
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
    require_transition(manifest.phase, target_phase)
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
    require(manifest.phase is MaintenancePhase.RECOVERY_REQUIRED, "maintenance operation is not awaiting recovery")
    require(bool(manifest.recovery_lineage), "maintenance recovery has no adopted coordinator")
    resumed = advance_manifest(
        manifest,
        target_phase=manifest.recovery_lineage[-1].resume_phase,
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

    An owner with unfinished cleanup keeps the manifest as proof at ``completed_path``, on the same volume.
    """
    manifest, intent = _authorized_manifest(
        lease=lease,
        expected_manifest_hash=expected_manifest_hash,
    )
    require(manifest.phase is MaintenancePhase.REOPENING, "maintenance operation has not reached reopening")
    require(manifest.reopen_verification_sha256 is not None, "maintenance reopening has no verification evidence")
    require(intent.intent_hash == expected_intent_hash, "maintenance intent hash mismatch")
    manifest_path, intent_path = maintenance_manifest_path(), maintenance_intent_path()
    with _removal_of("maintenance manifest", manifest_path, read_maintenance_manifest, after="reopening"):
        if completed_path is None:
            _unlink_record(manifest_path)
        else:
            _move_to_proof(manifest_path, completed_path)
    with _removal_of("maintenance intent", intent_path, read_maintenance_intent, after="reopening"):
        _unlink_record(intent_path)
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
    require(
        manifest.phase is MaintenancePhase.ENTERING,
        "only an entering maintenance operation can abort cleanly",
    )
    require(
        recovery_evidence.is_provisional(manifest),
        "maintenance entry already contains operation or recovery evidence",
    )
    require(intent.intent_hash == expected_intent_hash, "maintenance intent hash mismatch")
    return _remove_provisional_records(after="abort")


def clear_intent_only_recovery(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> bool:
    """Clear a dead-owner intent only when no operation manifest exists."""
    validate_maintenance_lease(lease)
    intent = present(read_maintenance_intent(), "maintenance intent is missing")
    validate_decision(decision, intent, read_maintenance_manifest())
    require(
        decision.kind is RecoveryDecisionKind.CLEAR_INTENT_ONLY,
        "maintenance recovery decision does not authorize intent removal",
    )
    require(
        lease.operation == intent.operation,
        "recovery lease operation does not match the maintenance intent",
    )
    path = maintenance_intent_path()
    with _removal_of("maintenance intent", path, read_maintenance_intent, after="recovery removal"):
        _unlink_record(path)
    return True


def abort_provisional_maintenance_recovery(
    *,
    lease: LifecycleLease,
    decision: Any,
) -> bool:
    """Remove a dead owner's exact pre-frozen manifest and intent."""
    validate_maintenance_lease(lease)
    intent = present(read_maintenance_intent(), "maintenance intent is missing")
    manifest = present(read_maintenance_manifest(), "maintenance manifest is missing")
    validate_decision(decision, intent, manifest)
    require(
        decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY,
        "maintenance recovery decision does not authorize entry abort",
    )
    require(lease.operation == manifest.operation, "recovery lease operation does not match the manifest")
    return _remove_provisional_records(after="recovery")


def _remove_provisional_records(*, after: str) -> bool:
    """Retire the provisional manifest before lifting its intent barrier."""
    for label, path, read in (
        ("provisional maintenance manifest", maintenance_manifest_path(), read_maintenance_manifest),
        ("provisional maintenance intent", maintenance_intent_path(), read_maintenance_intent),
    ):
        with _removal_of(label, path, read, after=after):
            _unlink_record(path)
    return True


@contextmanager
def _removal_of(label: str, path: Path, read: Callable[[], object], *, after: str) -> Iterator[None]:
    """Inside, take one record away. Its folder is then flushed, and the record must read as gone."""
    try:
        yield
        sync_parent(path)
    except OSError as exc:
        raise MaintenanceManifestError(f"cannot remove {label}: {exception_text.reason(exc)}") from exc
    if read() is not None:
        raise MaintenanceManifestIntegrityError(f"{label} remained after {after}")


def _move_to_proof(path: Path, completed_path: Path) -> None:
    require(
        not file_probe.path_exists(completed_path, follow_symlinks=False),
        "completed maintenance record already exists",
    )
    with suppress(FileNotFoundError):
        remove_file(_copy_path(path), timeout=0.5)
    replace_file(path, completed_path)
    sync_parent(completed_path)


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
