"""Durable intent metadata for installation-wide maintenance."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.lifecycle_gate import (
    LifecycleLease,
    LifecycleMode,
    lifecycle_lock_path,
    lifecycle_state_dir,
    process_start_identity,
    read_lifecycle_decision,
)
from daecore.time_utils import format_time, parse_time, utc_now

MAINTENANCE_INTENT_SCHEMA_VERSION: Final[int] = 1
_RECORD_KEYS = frozenset(
    {
        "schema_version",
        "operation",
        "owner_pid",
        "owner_start_identity",
        "correlation_id",
        "preexisting_user_disabled",
        "created_at",
        "intent_hash",
    }
)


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
    return lifecycle_state_dir() / "maintenance-intent.json"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _is_lower_hex(value: object, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and value == value.lower()
        and all(char in "0123456789abcdef" for char in value)
    )


def _is_unicode_scalar_text(value: object) -> bool:
    """Return whether *value* can be represented as canonical UTF-8 JSON."""
    return isinstance(value, str) and all(
        not 0xD800 <= ord(char) <= 0xDFFF
        for char in value
    )


def _hash_fields(fields: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(fields)).hexdigest()


def _record_from_dict(value: Any) -> MaintenanceIntent:
    if not isinstance(value, dict):
        raise MaintenanceIntentIntegrityError("maintenance intent root is not an object")
    if set(value) != _RECORD_KEYS:
        raise MaintenanceIntentIntegrityError(
            "maintenance intent fields do not match the supported schema"
        )
    schema_version = value["schema_version"]
    if type(schema_version) is not int or schema_version != MAINTENANCE_INTENT_SCHEMA_VERSION:
        raise MaintenanceIntentIntegrityError("unsupported maintenance intent schema")
    operation = value["operation"]
    if (
        not _is_unicode_scalar_text(operation)
        or not operation.strip()
        or operation != operation.strip()
    ):
        raise MaintenanceIntentIntegrityError("maintenance intent operation is invalid")
    owner_pid = value["owner_pid"]
    if type(owner_pid) is not int or owner_pid <= 0:
        raise MaintenanceIntentIntegrityError("maintenance intent owner PID is invalid")
    owner_start = value["owner_start_identity"]
    if (
        not _is_unicode_scalar_text(owner_start)
        or not owner_start.strip()
        or owner_start != owner_start.strip()
    ):
        raise MaintenanceIntentIntegrityError("maintenance intent owner identity is invalid")
    correlation_id = value["correlation_id"]
    if not _is_lower_hex(correlation_id, 32):
        raise MaintenanceIntentIntegrityError("maintenance intent correlation id is invalid")
    prior_disabled = value["preexisting_user_disabled"]
    if type(prior_disabled) is not bool:
        raise MaintenanceIntentIntegrityError("maintenance intent prior disable state is invalid")
    created_at = value["created_at"]
    if parse_time(created_at) is None:
        raise MaintenanceIntentIntegrityError("maintenance intent creation time is invalid")
    intent_hash = value["intent_hash"]
    if not _is_lower_hex(intent_hash, 64):
        raise MaintenanceIntentIntegrityError("maintenance intent hash is invalid")
    fields = {key: value[key] for key in _RECORD_KEYS if key != "intent_hash"}
    if intent_hash != _hash_fields(fields):
        raise MaintenanceIntentIntegrityError("maintenance intent hash mismatch")
    return MaintenanceIntent(
        schema_version=schema_version,
        operation=operation,
        owner_pid=owner_pid,
        owner_start_identity=owner_start,
        correlation_id=correlation_id,
        preexisting_user_disabled=prior_disabled,
        created_at=created_at,
        intent_hash=intent_hash,
    )


def _read_path(path: Path) -> bytes:
    return path.read_bytes()


def read_maintenance_intent() -> MaintenanceIntent | None:
    """Read and strictly validate the durable maintenance intent."""
    path = maintenance_intent_path()
    try:
        raw = _read_path(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MaintenanceIntentIntegrityError(
            f"cannot read maintenance intent: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise MaintenanceIntentIntegrityError("maintenance intent is not valid JSON") from exc
    try:
        return _record_from_dict(value)
    except UnicodeError as exc:
        raise MaintenanceIntentIntegrityError(
            "maintenance intent contains invalid Unicode"
        ) from exc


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
        not _is_unicode_scalar_text(lease.operation)
        or not lease.operation.strip()
        or lease.operation != lease.operation.strip()
    ):
        raise MaintenanceIntentError("maintenance lease operation is invalid")
    if not _is_lower_hex(lease.correlation_id, 32):
        raise MaintenanceIntentError("maintenance lease correlation id is invalid")
    owner_pid = os.getpid()
    owner_start = process_start_identity(owner_pid)
    if not owner_start:
        raise MaintenanceIntentError(
            "current process identity is unavailable for maintenance intent"
        )
    decision = read_lifecycle_decision()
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
    from daecore.sentinel.lifecycle import sentinel_path

    path = sentinel_path("user")
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot verify prior user disable state: {type(exc).__name__}: {exc}"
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
            "intent_hash": _hash_fields(fields),
        }
    )
    path = maintenance_intent_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot prepare maintenance intent storage: {type(exc).__name__}: {exc}"
        ) from exc
    if not atomic_write_bytes(path, _canonical_bytes(record.as_dict()) + b"\n"):
        raise MaintenanceIntentError("cannot durably publish maintenance intent")
    published = read_maintenance_intent()
    if published != record:
        raise MaintenanceIntentIntegrityError(
            "published maintenance intent does not match the requested identity"
        )
    return record


def _unlink_path(path: Path) -> None:
    path.unlink()


def _fsync_parent(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path.parent, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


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
        _unlink_path(path)
    except OSError as exc:
        raise MaintenanceIntentError(
            f"cannot remove maintenance intent: {type(exc).__name__}: {exc}"
        ) from exc
    _fsync_parent(path)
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
