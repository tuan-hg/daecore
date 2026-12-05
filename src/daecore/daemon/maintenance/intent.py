"""Durable intent metadata for installation-wide maintenance."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.lifecycle_gate import (
    LifecycleLease,
    LifecycleMode,
    lifecycle_lock_path,
    lifecycle_state_dir,
    process_start_identity,
)
from daecore.operation_files import remove_file, sync_parent
from daecore.private_files import control_directory
from daecore.relay_support import protocol
from daecore.relay_support.protocol import (
    MAINTENANCE_INTENT_SCHEMA_VERSION,
    canonical_json_bytes,
    canonical_sha256,
    is_lower_hex,
    is_unicode_scalar_text,
)
from daecore.time_utils import format_time, utc_now


class MaintenanceIntentError(RuntimeError):
    """Base durable maintenance-intent failure."""


class MaintenanceIntentIntegrityError(MaintenanceIntentError):
    """Persisted maintenance intent is unreadable or invalid."""


class MaintenanceIntentConflictError(MaintenanceIntentError):
    """Another maintenance identity owns the durable intent."""


@dataclass(frozen=True)
class MaintenanceIntent:
    schema_version: int
    operation: str
    owner_pid: int
    owner_start_identity: str
    correlation_id: str
    preexisting_user_disabled: bool
    created_at: str
    intent_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "operation": self.operation,
            "owner_pid": self.owner_pid,
            "owner_start_identity": self.owner_start_identity,
            "correlation_id": self.correlation_id,
            "preexisting_user_disabled": self.preexisting_user_disabled,
            "created_at": self.created_at,
            "intent_hash": self.intent_hash,
        }


def maintenance_intent_path() -> Path:
    """Return the durable external maintenance-intent path."""
    return lifecycle_state_dir() / protocol.MAINTENANCE_INTENT_NAME


def _record_from_dict(value: Any) -> MaintenanceIntent:
    """Reject anything the relay's shared validator rejects, then build the record."""
    reason = protocol.validate_maintenance_intent(value)
    if reason is not None:
        raise MaintenanceIntentIntegrityError(reason)
    return MaintenanceIntent(**value)


def _read_path(path: Path) -> bytes:
    from daecore.private_files import read_control_bytes

    return read_control_bytes(path, max_bytes=4 * 1024 * 1024)


def _copy_path(path: Path) -> Path:
    """The second copy kept beside a maintenance record, for when the record itself is damaged."""
    return path.with_name(path.name + ".copy")


def _write_record(path: Path, data: bytes, write: Callable[[Path, bytes], bool]) -> bool:
    """Write the second copy, then the record, so the copy is never older than the record."""
    return write(_copy_path(path), data) and write(path, data)


def _unlink_record(path: Path) -> None:
    """Remove the second copy first, so no copy outlives its record."""
    try:
        remove_file(_copy_path(path), timeout=0.5)
    except FileNotFoundError:
        pass
    _unlink_path(path)


def _restore_from_copy(path: Path, write: Callable[[Path, bytes], bool]) -> None:
    """Put a torn record's second copy back in its place; leave a whole or missing record alone."""
    try:
        raw = _read_path(path)
    except OSError:
        return
    try:
        json.loads(raw.decode("utf-8"))
        return
    except (ValueError, RecursionError):
        pass
    try:
        copy = _read_path(_copy_path(path))
        json.loads(copy.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return
    with control_directory(path.parent, create=False, trusted=True):
        if not write(path, copy):
            raise MaintenanceIntentError(f"cannot restore {path.name} from its copy")


def _json_or_copy(path: Path, raw: bytes, damaged: Exception) -> Any:
    """A record's JSON, or its second copy's when the record's own bytes no longer parse.

    Only torn bytes fall back. A record that parses but fails its checks stays refused, and a
    missing record means no maintenance, whatever copy remains.
    """
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        try:
            return json.loads(_read_path(_copy_path(path)).decode("utf-8"))
        except (OSError, ValueError, RecursionError):
            raise damaged from exc


def _parse_intent(path: Path, raw: bytes) -> MaintenanceIntent:
    value = _json_or_copy(path, raw, MaintenanceIntentIntegrityError("maintenance intent is not valid JSON"))
    try:
        return _record_from_dict(value)
    except UnicodeError as exc:
        raise MaintenanceIntentIntegrityError(
            "maintenance intent contains invalid Unicode"
        ) from exc


def read_maintenance_intent() -> MaintenanceIntent | None:
    """Read and strictly validate the durable maintenance intent."""
    path = maintenance_intent_path()
    try:
        raw = _read_path(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MaintenanceIntentIntegrityError(
            f"cannot read maintenance intent: {exception_text.reason(exc)}"
        ) from exc
    return _parse_intent(path, raw)


def _same_identity(
    record: MaintenanceIntent,
    lease: LifecycleLease,
    owner_pid: int,
    owner_start: str,
) -> bool:
    return (
        record.operation == lease.operation
        and record.owner_pid == owner_pid
        and record.owner_start_identity == owner_start
        and record.correlation_id == lease.correlation_id
    )


def validate_maintenance_lease(lease: LifecycleLease) -> tuple[int, str]:
    """Return the current owner identity for an exact live maintenance lease."""
    if lease.mode is not LifecycleMode.MAINTENANCE:
        raise MaintenanceIntentError("a live maintenance lease is required")
    if lease.path.resolve(strict=False) != lifecycle_lock_path().resolve(strict=False):
        raise MaintenanceIntentError(
            "maintenance lease does not use the installation lifecycle authority"
        )
    if (
        not is_unicode_scalar_text(lease.operation)
        or not lease.operation.strip()
        or lease.operation != lease.operation.strip()
    ):
        raise MaintenanceIntentError("maintenance lease operation is invalid")
    if not is_lower_hex(lease.correlation_id, 32):
        raise MaintenanceIntentError("maintenance lease correlation id is invalid")
    owner_pid = os.getpid()
    owner_start = process_start_identity(owner_pid)
    if not owner_start:
        raise MaintenanceIntentError(
            "current process identity is unavailable for maintenance intent"
        )
    decision = lease.read_decision()
    if not decision.active:
        raise MaintenanceIntentError("maintenance lease is not active")
    if (
        decision.mode is not LifecycleMode.MAINTENANCE
        or decision.operation != lease.operation
        or decision.owner_pid != owner_pid
        or decision.owner_start_identity != owner_start
        or decision.correlation_id != lease.correlation_id
    ):
        raise MaintenanceIntentError("maintenance lease metadata does not match its live owner")
    return owner_pid, owner_start


def _prior_disable_exists() -> bool:
    from daecore.enablement import sentinel_path

    path = sentinel_path("user")
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot verify prior user disable state: {exception_text.reason(exc)}"
        ) from exc
    return True


def begin_maintenance_intent(*, lease: LifecycleLease) -> MaintenanceIntent:
    """Publish intent bound to a live installation maintenance lease."""
    owner_pid, owner_start = validate_maintenance_lease(lease)
    existing = read_maintenance_intent()
    if existing is not None:
        if _same_identity(existing, lease, owner_pid, owner_start):
            return existing
        raise MaintenanceIntentConflictError("durable maintenance intent belongs to another owner")
    fields: dict[str, Any] = {
        "schema_version": MAINTENANCE_INTENT_SCHEMA_VERSION,
        "operation": lease.operation,
        "owner_pid": owner_pid,
        "owner_start_identity": owner_start,
        "correlation_id": lease.correlation_id,
        "preexisting_user_disabled": _prior_disable_exists(),
        "created_at": format_time(utc_now()),
    }
    record = _record_from_dict(
        {
            **fields,
            "intent_hash": canonical_sha256(fields),
        }
    )
    path = maintenance_intent_path()
    try:
        with control_directory(path.parent, create=True, trusted=True):
            if not _write_record(path, canonical_json_bytes(record.as_dict()) + b"\n", atomic_write_bytes):
                raise MaintenanceIntentError("cannot durably publish maintenance intent")
            published = read_maintenance_intent()
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot prepare maintenance intent storage: {exception_text.reason(exc)}"
        ) from exc
    if published != record:
        raise MaintenanceIntentIntegrityError(
            "published maintenance intent does not match the requested identity"
        )
    return record


def _unlink_path(path: Path) -> None:
    remove_file(path, timeout=0.5)


def clear_maintenance_intent(*, lease: LifecycleLease) -> bool:
    """Remove only the intent owned by the supplied live maintenance lease."""
    owner_pid, owner_start = validate_maintenance_lease(lease)
    existing = read_maintenance_intent()
    if existing is None:
        return False
    if not _same_identity(existing, lease, owner_pid, owner_start):
        raise MaintenanceIntentConflictError("durable maintenance intent belongs to another owner")
    path = maintenance_intent_path()
    try:
        _unlink_record(path)
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot remove maintenance intent: {exception_text.reason(exc)}"
        ) from exc
    sync_parent(path)
    if read_maintenance_intent() is not None:
        raise MaintenanceIntentIntegrityError("maintenance intent remained after removal")
    return True


__all__ = [
    "MAINTENANCE_INTENT_SCHEMA_VERSION",
    "MaintenanceIntent",
    "MaintenanceIntentConflictError",
    "MaintenanceIntentError",
    "MaintenanceIntentIntegrityError",
    "begin_maintenance_intent",
    "clear_maintenance_intent",
    "maintenance_intent_path",
    "read_maintenance_intent",
    "validate_maintenance_lease",
]
