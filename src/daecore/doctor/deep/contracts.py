"""Content-free contracts for one complete Deep Doctor campaign."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

from daecore.assurance.contracts import AssuranceArea
from daecore.assurance.deep import DeepWorkPlan
from daecore.assurance.providers import ObservationVerdict, normalize_counts
from daecore.doctor.standard.contracts import (
    DOCTOR_JSON_SCHEMA_VERSION,
    AreaResult,
    DoctorVerdict,
    RepairResult,
)

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")


def _require_digest(value: str | None, field: str, *, optional: bool = False) -> None:
    if value is None and optional:
        return
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _require_id(value: str, field: str) -> None:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be an opaque normalized identifier")


def _aware(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


class ScanCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    INVALIDATED = "invalidated"
    INTERRUPTED = "interrupted"


class ScanTerminal(str, Enum):
    OBSERVED = "observed"
    NOT_APPLICABLE = "not_applicable"
    MISSING = "missing"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    INVALIDATED = "invalidated"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class PendingDeepProof:
    """A required release-stage proof not yet present in the live catalog.

    Pending proofs block only Deep. Keeping them outside feature declarations
    avoids making ordinary Doctor and monitoring permanently fail before the
    owning feature contracts exist.
    """

    health_id: str
    provider_id: str
    public_name: str
    area: AssuranceArea
    reason_code: str

    def __post_init__(self) -> None:
        _require_id(self.health_id, "health_id")
        _require_id(self.provider_id, "provider_id")
        _require_id(self.reason_code, "reason_code")
        if not isinstance(self.public_name, str) or not self.public_name.strip():
            raise ValueError("pending Deep proof requires a public name")
        if self.public_name != self.public_name.strip() or "\n" in self.public_name:
            raise ValueError("pending Deep proof name must be one normalized line")
        object.__setattr__(self, "area", AssuranceArea(self.area))


@dataclass(frozen=True, slots=True)
class DeepProviderRecord:
    health_id: str
    provider_id: str
    provider_version: str | None
    terminal: ScanTerminal
    verdict: ObservationVerdict | None
    work_units: int
    completed_units: int
    work_unit: str
    identity_digest: str | None
    evidence_digest: str | None
    reason_code: str | None = None
    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict is not None:
            object.__setattr__(self, "verdict", ObservationVerdict(self.verdict))
        _require_id(self.health_id, "health_id")
        _require_id(self.provider_id, "provider_id")
        if self.provider_version is not None:
            _require_id(self.provider_version, "provider_version")
        _require_id(self.work_unit, "work_unit")
        _require_digest(self.identity_digest, "identity_digest", optional=True)
        _require_digest(self.evidence_digest, "evidence_digest", optional=True)
        if self.reason_code is not None:
            _require_id(self.reason_code, "reason_code")
        object.__setattr__(self, "counts", normalize_counts(self.counts))
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (self.work_units, self.completed_units)
        ):
            raise ValueError("Deep work counters must be non-negative integers")
        if self.completed_units > self.work_units:
            raise ValueError("Deep completed work cannot exceed planned work")
        if self.terminal in {ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE}:
            if self.evidence_digest is None or self.identity_digest is None:
                raise ValueError("observed Deep proof requires identity and evidence digests")
            if self.verdict is None:
                raise ValueError("observed Deep proof requires an evidence verdict")
        elif self.verdict is not None:
            raise ValueError("unobserved Deep proof cannot carry an evidence verdict")
        elif self.counts:
            raise ValueError("unobserved Deep proof cannot carry evidence counters")

    def as_dict(self) -> dict[str, object]:
        return {
            "health_id": self.health_id,
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "terminal": self.terminal.value,
            "verdict": None if self.verdict is None else self.verdict.value,
            "reason_code": self.reason_code,
            "identity_digest": self.identity_digest,
            "evidence_digest": self.evidence_digest,
            "counts": dict(self.counts),
            "work": {
                "completed": self.completed_units,
                "total": self.work_units,
                "unit": self.work_unit,
            },
        }


@dataclass(frozen=True, slots=True)
class DeepScanResult:
    scan_id: str
    completeness: ScanCompleteness
    baseline_digest: str
    seal_digest: str | None
    providers: tuple[DeepProviderRecord, ...]
    started_at: datetime
    ended_at: datetime
    repair_admission_enabled: bool

    def __post_init__(self) -> None:
        _require_id(self.scan_id, "scan_id")
        _require_digest(self.baseline_digest, "baseline_digest")
        _require_digest(self.seal_digest, "seal_digest", optional=True)
        started = _aware(self.started_at, "scan started_at")
        ended = _aware(self.ended_at, "scan ended_at")
        if ended < started:
            raise ValueError("Deep scan cannot end before it starts")
        health_ids = tuple(record.health_id for record in self.providers)
        if len(health_ids) != len(set(health_ids)):
            raise ValueError("Deep scan contains duplicate health proofs")

    def as_dict(self) -> dict[str, object]:
        return {
            "scan_id": self.scan_id,
            "completeness": self.completeness.value,
            "baseline_digest": self.baseline_digest,
            "seal_digest": self.seal_digest,
            "providers": [provider.as_dict() for provider in self.providers],
            "started_at": self.started_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "ended_at": self.ended_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "repair_admission_enabled": self.repair_admission_enabled,
        }


@dataclass(frozen=True, slots=True)
class DeepDoctorResult:
    completed: bool
    verdict: DoctorVerdict
    evidence_persisted: bool
    areas: tuple[AreaResult, ...]
    repairs: tuple[RepairResult, ...]
    duration_ms: int
    scan: DeepScanResult
    tier: str = "deep"

    schema_version = DOCTOR_JSON_SCHEMA_VERSION
    command = "doctor"

    def __post_init__(self) -> None:
        from daecore.assurance.contracts import AssuranceArea

        if self.duration_ms < 0:
            raise ValueError("Doctor duration cannot be negative")
        if tuple(area.name for area in self.areas) != tuple(
            area.value for area in AssuranceArea
        ):
            raise ValueError("Deep result must contain the fixed nine areas in order")
        valid_terminal = self.scan.completeness in {
            ScanCompleteness.COMPLETE,
            ScanCompleteness.PARTIAL,
        }
        if self.completed != valid_terminal:
            raise ValueError("Deep completion must agree with scan completeness")
        if self.evidence_persisted and not valid_terminal:
            raise ValueError("invalidated or interrupted Deep evidence cannot be sealed")

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "command": self.command,
            "tier": self.tier,
            "completed": self.completed,
            "verdict": self.verdict.value,
            "evidence_persisted": self.evidence_persisted,
            "areas": [area.as_dict() for area in self.areas],
            "repairs": [repair.as_dict() for repair in self.repairs],
            "scan": self.scan.as_dict(),
            "duration_ms": self.duration_ms,
        }


__all__ = [
    "DeepDoctorResult",
    "DeepProviderRecord",
    "DeepScanResult",
    "DeepWorkPlan",
    "PendingDeepProof",
    "ScanCompleteness",
    "ScanTerminal",
]
