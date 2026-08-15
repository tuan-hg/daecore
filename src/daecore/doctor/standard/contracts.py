"""Stable result types shared by standard and Deep Doctor presentation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from daecore.assurance.contracts import AssuranceArea
from daecore.assurance.providers import ObservationVerdict, normalize_counts

DOCTOR_JSON_SCHEMA_VERSION = 3


class DoctorVerdict(str, Enum):
    PASS = "pass"
    ATTENTION = "attention"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


_OBSERVATION_VERDICTS = {
    ObservationVerdict.PASS: DoctorVerdict.PASS,
    ObservationVerdict.WARN: DoctorVerdict.ATTENTION,
    ObservationVerdict.FAIL: DoctorVerdict.FAILED,
    ObservationVerdict.NOT_APPLICABLE: DoctorVerdict.NOT_APPLICABLE,
}


def doctor_verdict(verdict: ObservationVerdict | str) -> DoctorVerdict:
    """Map one provider verdict into the stable public Doctor vocabulary."""
    return _OBSERVATION_VERDICTS[ObservationVerdict(verdict)]


@dataclass(frozen=True, slots=True)
class FindingResult:
    state: str
    reason_code: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True, slots=True)
class RepairResult:
    recipe: str
    state: str

    def as_dict(self) -> dict[str, str]:
        return {"recipe": self.recipe, "state": self.state}


@dataclass(frozen=True, slots=True)
class CheckResult:
    check_id: str
    name: str
    area: AssuranceArea
    verdict: DoctorVerdict
    reason_code: str | None = None
    message: str | None = None
    evidence_digest: str | None = None
    observed_at: str | None = None
    counts: Mapping[str, int] = field(default_factory=dict)
    findings: tuple[FindingResult, ...] = ()
    repairs: tuple[RepairResult, ...] = ()

    def __post_init__(self) -> None:
        if not self.check_id.strip() or not self.name.strip():
            raise ValueError("Doctor checks require stable ids and public names")
        object.__setattr__(self, "counts", normalize_counts(self.counts))

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.check_id,
            "name": self.name,
            "verdict": self.verdict.value,
            "reason_code": self.reason_code,
            "evidence_digest": self.evidence_digest,
            "observed_at": self.observed_at,
            "counts": dict(self.counts),
            "findings": [finding.as_dict() for finding in self.findings],
            "repairs": [repair.as_dict() for repair in self.repairs],
        }


@dataclass(frozen=True, slots=True)
class AreaResult:
    name: str
    verdict: DoctorVerdict
    checks: tuple[CheckResult, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "checks": [check.as_dict() for check in self.checks],
        }


@dataclass(frozen=True, slots=True)
class DoctorResult:
    completed: bool
    verdict: DoctorVerdict
    evidence_persisted: bool
    areas: tuple[AreaResult, ...]
    repairs: tuple[RepairResult, ...]
    duration_ms: int
    tier: str = "standard"

    schema_version = DOCTOR_JSON_SCHEMA_VERSION
    command = "doctor"

    def __post_init__(self) -> None:
        if self.duration_ms < 0:
            raise ValueError("Doctor duration cannot be negative")
        if tuple(area.name for area in self.areas) != tuple(
            area.value for area in AssuranceArea
        ):
            raise ValueError("Doctor result must contain the fixed nine areas in order")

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
            "duration_ms": self.duration_ms,
        }


__all__ = [
    "AreaResult",
    "CheckResult",
    "DOCTOR_JSON_SCHEMA_VERSION",
    "DoctorResult",
    "DoctorVerdict",
    "FindingResult",
    "RepairResult",
    "doctor_verdict",
]
