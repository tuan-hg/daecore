"""Versioned install-level capability intent with cross-process CAS writes."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from daecore.assurance.contracts import ApplicabilityPolicy, CapabilityContract

INTENT_SCHEMA_VERSION = 1
MAX_INTENT_REGISTRY_BYTES = 1_048_576


class ActivationIntent(str, Enum):
    ENABLED = "enabled"
    DISABLED = "disabled"


class IntentRegistryStatus(str, Enum):
    VALID = "valid"
    ABSENT = "absent"
    INVALID = "invalid"


class StaleIntentRevisionError(RuntimeError):
    pass


class IntentRegistryBusyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class IntentResolution:
    feature_id: str
    valid: bool
    applicable: bool
    reason_code: str


@dataclass(frozen=True, slots=True)
class CapabilityIntentRecord:
    feature_id: str
    intent: ActivationIntent
    reason_code: str
    source: str
    source_version: str
    updated_at: str
    registry_revision: int

    def as_dict(self) -> dict[str, object]:
        return {
            "feature_id": self.feature_id,
            "intent": self.intent.value,
            "reason_code": self.reason_code,
            "source": self.source,
            "source_version": self.source_version,
            "updated_at": self.updated_at,
            "registry_revision": self.registry_revision,
        }


@dataclass(frozen=True, slots=True)
class IntentRegistry:
    revision: int
    records: dict[str, CapabilityIntentRecord]
    history: tuple[CapabilityIntentRecord, ...]


@dataclass(frozen=True, slots=True)
class IntentRegistryLoad:
    registry: IntentRegistry
    status: IntentRegistryStatus


def _record_from_dict(raw: dict) -> CapabilityIntentRecord:
    return CapabilityIntentRecord(
        feature_id=str(raw["feature_id"]),
        intent=ActivationIntent(str(raw["intent"])),
        reason_code=str(raw["reason_code"]),
        source=str(raw["source"]),
        source_version=str(raw["source_version"]),
        updated_at=str(raw["updated_at"]),
        registry_revision=int(raw["registry_revision"]),
    )


def read_intent_registry(path: Path | str) -> IntentRegistry:
    target = Path(path)
    if not target.exists():
        return IntentRegistry(revision=0, records={}, history=())
    raw = json.loads(target.read_text(encoding="utf-8"))
    if int(raw.get("schema_version", 0)) != INTENT_SCHEMA_VERSION:
        raise ValueError("unsupported assurance intent registry schema")
    revision = int(raw.get("registry_revision", -1))
    history = tuple(_record_from_dict(item) for item in raw.get("history", ()))
    if revision < 0 or [item.registry_revision for item in history] != list(range(1, revision + 1)):
        raise ValueError("assurance intent registry revision history is malformed")
    records = {
        str(feature_id): _record_from_dict(item)
        for feature_id, item in dict(raw.get("records", {})).items()
    }
    if any(record.feature_id != feature_id for feature_id, record in records.items()):
        raise ValueError("assurance intent registry feature keys do not match records")
    latest: dict[str, CapabilityIntentRecord] = {}
    for record in history:
        latest[record.feature_id] = record
    if records != latest:
        raise ValueError("assurance intent registry records do not match accepted history")
    return IntentRegistry(revision=revision, records=records, history=history)


def load_validated_intent_registry(
    home_dir: Path | str,
    capabilities: Iterable[CapabilityContract],
) -> IntentRegistry:
    """Read bounded install intent without rewriting malformed authority.

    Required capabilities remain required when the optional-intent authority
    is absent or unreadable. Optional capabilities then resolve as unproven,
    which is the fail-closed behavior shared by Doctor, Deep, and monitoring.
    """
    return inspect_validated_intent_registry(home_dir, capabilities).registry


def inspect_validated_intent_registry(
    home_dir: Path | str,
    capabilities: Iterable[CapabilityContract],
) -> IntentRegistryLoad:
    """Read bounded intent and preserve absent versus invalid provenance."""
    path = intent_registry_path(home_dir)
    declared = tuple(capabilities)
    try:
        if path.stat().st_size > MAX_INTENT_REGISTRY_BYTES:
            raise ValueError("assurance intent registry exceeds its read limit")
        registry = read_intent_registry(path)
        validate_intent_registry(registry, declared)
        return IntentRegistryLoad(registry, IntentRegistryStatus.VALID)
    except FileNotFoundError:
        return IntentRegistryLoad(
            IntentRegistry(0, {}, ()),
            IntentRegistryStatus.ABSENT,
        )
    except (OSError, TypeError, ValueError):
        return IntentRegistryLoad(
            IntentRegistry(0, {}, ()),
            IntentRegistryStatus.INVALID,
        )


def resolve_capability_intent(
    capability: CapabilityContract,
    registry: IntentRegistry,
) -> IntentResolution:
    """Resolve install applicability without treating missing intent as disabled."""
    record = registry.records.get(capability.capability_id)
    if capability.applicability is ApplicabilityPolicy.REQUIRED:
        if record is not None and record.intent is ActivationIntent.DISABLED:
            return IntentResolution(
                capability.capability_id,
                valid=False,
                applicable=True,
                reason_code="required_capability_disabled",
            )
        return IntentResolution(
            capability.capability_id,
            valid=True,
            applicable=True,
            reason_code="required",
        )
    if record is None:
        return IntentResolution(
            capability.capability_id,
            valid=False,
            applicable=True,
            reason_code="missing_intent",
        )
    try:
        _validate_intent(capability, record.intent, record.reason_code)
    except ValueError:
        return IntentResolution(
            capability.capability_id,
            valid=False,
            applicable=True,
            reason_code="invalid_intent",
        )
    return IntentResolution(
        capability.capability_id,
        valid=True,
        applicable=record.intent is ActivationIntent.ENABLED,
        reason_code=record.reason_code,
    )


def validate_intent_registry(
    registry: IntentRegistry,
    capabilities: Iterable[CapabilityContract],
) -> tuple[IntentResolution, ...]:
    capability_map = {item.capability_id: item for item in capabilities}
    unknown = sorted(set(registry.records) - set(capability_map))
    if unknown:
        raise ValueError("intent registry contains unknown capabilities: " + ", ".join(unknown))
    return tuple(
        resolve_capability_intent(capability, registry)
        for capability in sorted(capability_map.values(), key=lambda item: item.capability_id)
    )


def _validate_intent(
    capability: CapabilityContract,
    intent: ActivationIntent,
    reason_code: str,
) -> None:
    if intent is ActivationIntent.DISABLED:
        if capability.applicability is ApplicabilityPolicy.REQUIRED:
            raise ValueError("required capability cannot be disabled")
        if reason_code not in capability.allowed_disabled_reasons:
            raise ValueError("disabled intent uses an unknown reason code")
    elif reason_code != "operator_enabled":
        raise ValueError("enabled intent requires reason_code='operator_enabled'")


def _atomic_write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    except OSError:
        pass
    finally:
        os.close(directory_fd)


def write_capability_intent(
    path: Path | str,
    *,
    capability: CapabilityContract,
    intent: ActivationIntent,
    reason_code: str,
    source: str,
    source_version: str,
    expected_revision: int,
    now: datetime | None = None,
) -> IntentRegistry:
    _validate_intent(capability, intent, reason_code)
    if not source.strip() or not source_version.strip():
        raise ValueError("intent source and source_version must be non-empty")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    from daecore.daemon.filelock import acquire_held_lock

    lock = acquire_held_lock(target.with_suffix(target.suffix + ".lock"))
    if lock is None:
        raise IntentRegistryBusyError("assurance intent registry writer is busy")
    with lock:
        current = read_intent_registry(target)
        if current.revision != expected_revision:
            raise StaleIntentRevisionError(
                f"intent revision changed: expected {expected_revision}, found {current.revision}"
            )
        revision = current.revision + 1
        timestamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")
        record = CapabilityIntentRecord(
            feature_id=capability.capability_id,
            intent=intent,
            reason_code=reason_code,
            source=source,
            source_version=source_version,
            updated_at=timestamp,
            registry_revision=revision,
        )
        records = dict(current.records)
        records[record.feature_id] = record
        history = (*current.history, record)
        _atomic_write(target, {
            "schema_version": INTENT_SCHEMA_VERSION,
            "registry_revision": revision,
            "records": {key: value.as_dict() for key, value in sorted(records.items())},
            "history": [value.as_dict() for value in history],
        })
        return IntentRegistry(revision=revision, records=records, history=history)


def reconcile_lifecycle_intents(
    path: Path | str,
    *,
    capabilities: Iterable[CapabilityContract],
    source: str,
    source_version: str,
    managed_capability_ids: frozenset[str],
    disabled_reason: str = "operator_disabled",
    enabled_capability_ids: frozenset[str] = frozenset(),
) -> IntentRegistry:
    """Reconcile lifecycle-owned defaults without rewriting operator choices."""
    capability_map = {
        capability.capability_id: capability
        for capability in capabilities
    }
    unknown = managed_capability_ids - capability_map.keys()
    if unknown:
        raise ValueError(
            "managed intent scope contains unknown capabilities: "
            + ", ".join(sorted(unknown))
        )
    unmanaged_enabled = enabled_capability_ids - managed_capability_ids
    if unmanaged_enabled:
        raise ValueError(
            "enabled intent lies outside the managed lifecycle scope: "
            + ", ".join(sorted(unmanaged_enabled))
        )

    current = read_intent_registry(path)
    for capability_id in sorted(managed_capability_ids):
        capability = capability_map[capability_id]
        if capability.applicability is not ApplicabilityPolicy.OPTIONAL_EXPLICIT:
            raise ValueError(
                f"lifecycle intent can manage only optional capabilities: {capability_id}"
            )
        existing = current.records.get(capability_id)
        if existing is not None and existing.source == "operator":
            continue
        enabled = capability_id in enabled_capability_ids
        reason = "operator_enabled" if enabled else disabled_reason
        if not enabled and reason not in capability.allowed_disabled_reasons:
            reason = sorted(capability.allowed_disabled_reasons)[0]
        desired_intent = (
            ActivationIntent.ENABLED if enabled else ActivationIntent.DISABLED
        )
        if (
            existing is not None
            and existing.intent is desired_intent
            and existing.reason_code == reason
        ):
            continue
        current = write_capability_intent(
            path,
            capability=capability,
            intent=desired_intent,
            reason_code=reason,
            source=source,
            source_version=source_version,
            expected_revision=current.revision,
        )
    return current


def intent_registry_path(home_dir: Path | str | None = None) -> Path:
    if home_dir is None:
        from daecore.paths import home

        home_dir = home()
    return Path(home_dir) / "assurance-intent.json"


def reconcile_builtin_intents(
    *,
    source: str,
    source_version: str,
    managed_capability_ids: frozenset[str],
    enabled_capability_ids: frozenset[str] = frozenset(),
    home_dir: Path | str | None = None,
) -> IntentRegistry:
    """Reconcile built-in intent owned by an explicit lifecycle action."""
    from daecore.assurance.builtin import build_builtin_catalog

    catalog = build_builtin_catalog()
    return reconcile_lifecycle_intents(
        intent_registry_path(home_dir),
        capabilities=catalog.capabilities.values(),
        source=source,
        source_version=source_version,
        managed_capability_ids=managed_capability_ids,
        enabled_capability_ids=enabled_capability_ids,
    )


__all__ = [
    "ActivationIntent",
    "CapabilityIntentRecord",
    "INTENT_SCHEMA_VERSION",
    "MAX_INTENT_REGISTRY_BYTES",
    "IntentRegistry",
    "IntentRegistryLoad",
    "IntentRegistryStatus",
    "IntentRegistryBusyError",
    "IntentResolution",
    "StaleIntentRevisionError",
    "reconcile_lifecycle_intents",
    "reconcile_builtin_intents",
    "intent_registry_path",
    "inspect_validated_intent_registry",
    "load_validated_intent_registry",
    "read_intent_registry",
    "resolve_capability_intent",
    "validate_intent_registry",
    "write_capability_intent",
]
