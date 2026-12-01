"""Typed health checks and the fixed Doctor checklist."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

from daecore.assurance.contracts import AssuranceArea
from daecore.assurance.providers import ObservationVerdict, normalize_counts, normalize_details
from daecore.digests import is_sha256

DOCTOR_JSON_SCHEMA_VERSION = 11
# The name an invalidated scan gives the assurance record when it moved during the scan.
ASSURANCE_RECORD_CHANGED = 'assurance_record'
# The instants ``doctor --json`` shows in local time; observation records and scan digests keep UTC.
DOCTOR_TIMES = (
    ('areas', '[]', 'checks', '[]', 'observed_at'), ('scan', 'started_at'), ('scan', 'ended_at'),
    ('diagnostics', 'findings', '[]', 'updated_at'), ('diagnostics', 'repairs', '[]', 'updated_at'),
    ('diagnostics', 'breaches', '[]', 'opened_at'), ('diagnostics', 'breaches', '[]', 'updated_at'),
)

class DoctorVerdict(str, Enum):
    PASS = "pass"
    ATTENTION = "attention"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class AreaPresentation(str, Enum):
    """Human labels only; evidence gaps still fail the machine health contract."""

    PASS = "pass"
    ATTENTION = "attention"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"
    UNVERIFIED = "unverified"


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
class CheckResult:
    check_id: str
    name: str
    area: AssuranceArea
    verdict: DoctorVerdict
    reason_code: str | None = None
    message: str | None = None
    action: str | None = None
    evidence_digest: str | None = None
    observed_at: str | None = None
    counts: Mapping[str, int] = field(default_factory=dict)
    available: bool = True
    details: tuple[str, ...] = ()
    measures: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.check_id.strip() or not self.name.strip():
            raise ValueError("Doctor checks require stable ids and public names")
        if type(self.available) is not bool or not self.available and self.verdict is not DoctorVerdict.FAILED:
            raise ValueError('unavailable checks cannot claim observed health')
        object.__setattr__(self, "counts", normalize_counts(self.counts))
        object.__setattr__(self, "measures", normalize_counts(self.measures))
        object.__setattr__(self, "details", normalize_details(self.details))

    @property
    def evidence_gap(self) -> bool:
        return not self.available

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.check_id,
            "name": self.name,
            "verdict": self.verdict.value,
            "reason_code": self.reason_code,
            "action": self.action,
            "evidence_digest": self.evidence_digest,
            "observed_at": self.observed_at,
            "counts": dict(self.counts),
            "measures": dict(self.measures),
            "available": self.available,
            "details": list(self.details),
        }


@dataclass(frozen=True, slots=True)
class AreaResult:
    name: str
    verdict: DoctorVerdict
    checks: tuple[CheckResult, ...]
    presentation: AreaPresentation = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        presentation = AreaPresentation(self.verdict.value)
        if self.verdict is DoctorVerdict.FAILED:
            failures = tuple(check for check in self.checks if check.verdict is DoctorVerdict.FAILED)
            if failures and all(check.evidence_gap for check in failures):
                presentation = AreaPresentation.UNVERIFIED
        object.__setattr__(self, "presentation", presentation)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "checks": [check.as_dict() for check in self.checks],
        }


@dataclass(frozen=True, slots=True)
class CheckSummary:
    verdict: DoctorVerdict
    areas: tuple[AreaResult, ...]


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")


def _require_digest(value: str | None, field: str, *, optional: bool = False) -> None:
    if value is None and optional:
        return
    if not is_sha256(value):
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
class ProviderRecord:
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
    details: tuple[str, ...] = ()
    measures: Mapping[str, int] = field(default_factory=dict)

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
        object.__setattr__(self, "measures", normalize_counts(self.measures))
        object.__setattr__(self, "details", normalize_details(self.details))
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (self.work_units, self.completed_units)
        ):
            raise ValueError("Doctor work counters must be non-negative integers")
        if self.completed_units > self.work_units:
            raise ValueError("Doctor completed work cannot exceed planned work")
        if self.terminal in {ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE}:
            if self.evidence_digest is None or self.identity_digest is None:
                raise ValueError("observed Doctor proof requires identity and evidence digests")
            if self.verdict is None:
                raise ValueError("observed Doctor proof requires an evidence verdict")
        elif self.verdict is not None:
            raise ValueError("unobserved Doctor proof cannot carry an evidence verdict")
        elif self.counts or self.measures:
            raise ValueError("unobserved Doctor proof cannot carry evidence counters")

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
            "measures": dict(self.measures),
            "details": list(self.details),
            "work": {
                "completed": self.completed_units,
                "total": self.work_units,
                "unit": self.work_unit,
            },
        }


@dataclass(frozen=True, slots=True)
class ScanResult:
    scan_id: str
    completeness: ScanCompleteness
    baseline_digest: str
    seal_digest: str | None
    providers: tuple[ProviderRecord, ...]
    started_at: datetime
    ended_at: datetime
    # What moved before the scan could be rechecked, by name: a part of the shared subject,
    # a check's id, or the assurance record. Empty unless the scan was invalidated.
    changed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.scan_id, "scan_id")
        _require_digest(self.baseline_digest, "baseline_digest")
        _require_digest(self.seal_digest, "seal_digest", optional=True)
        if not isinstance(self.changed, tuple) or not all(isinstance(name, str) and name for name in self.changed):
            raise ValueError("Doctor scan changes must be a tuple of names")
        started = _aware(self.started_at, "scan started_at")
        ended = _aware(self.ended_at, "scan ended_at")
        if ended < started:
            raise ValueError("Doctor scan cannot end before it starts")
        health_ids = tuple(record.health_id for record in self.providers)
        if len(health_ids) != len(set(health_ids)):
            raise ValueError("Doctor scan contains duplicate health proofs")

    def as_dict(self) -> dict[str, object]:
        return {
            "scan_id": self.scan_id,
            "completeness": self.completeness.value,
            "baseline_digest": self.baseline_digest,
            "seal_digest": self.seal_digest,
            "providers": [provider.as_dict() for provider in self.providers],
            "started_at": self.started_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "ended_at": self.ended_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "changed": list(self.changed),
        }

    @staticmethod
    def unstarted_dict() -> dict[str, object]:
        """The scan of a run that stopped before Doctor had a scan identity, in the same shape."""
        return {
            "scan_id": None,
            "completeness": ScanCompleteness.INTERRUPTED.value,
            "baseline_digest": None,
            "seal_digest": None,
            "providers": [],
            "started_at": None,
            "ended_at": None,
            "changed": [],
        }


@dataclass(frozen=True, slots=True)
class DoctorResult:
    completed: bool
    verdict: DoctorVerdict
    evidence_persisted: bool
    areas: tuple[AreaResult, ...]
    duration_ms: int
    scan: ScanResult
    blocker: Mapping[str, str | None] | None = None
    diagnostics: Mapping[str, object] | None = None

    schema_version = DOCTOR_JSON_SCHEMA_VERSION
    command = "doctor"

    def __post_init__(self) -> None:
        if self.duration_ms < 0:
            raise ValueError("Doctor duration cannot be negative")
        if tuple(area.name for area in self.areas) != tuple(
            area.value for area in AssuranceArea
        ):
            raise ValueError("Doctor result must contain the fixed nine areas in order")
        valid_terminal = self.scan.completeness in {
            ScanCompleteness.COMPLETE,
            ScanCompleteness.PARTIAL,
        }
        if self.completed != valid_terminal:
            raise ValueError("Doctor completion must agree with scan completeness")
        if self.evidence_persisted and not valid_terminal:
            raise ValueError("invalidated or interrupted Doctor evidence cannot be sealed")
        if self.blocker is not None:
            expected = {"reason_code", "owner", "action"}
            if set(self.blocker) != expected:
                raise ValueError("Doctor blocker must use the closed blocker shape")
            if not str(self.blocker["reason_code"] or "").strip():
                raise ValueError("Doctor blocker requires a reason code")
            if not str(self.blocker["owner"] or "").strip():
                raise ValueError("Doctor blocker requires an owner")

    def as_dict(self) -> dict[str, object]:
        payload = {
            "schema_version": self.schema_version,
            "command": self.command,
            "completed": self.completed,
            "verdict": self.verdict.value,
            "evidence_persisted": self.evidence_persisted,
            "areas": [area.as_dict() for area in self.areas],
            "scan": self.scan.as_dict(),
            "duration_ms": self.duration_ms,
        }
        if self.blocker is not None:
            payload["blocker"] = dict(self.blocker)
        if self.diagnostics is not None:
            payload['diagnostics'] = dict(self.diagnostics)
        return payload


__all__ = [
    'ASSURANCE_RECORD_CHANGED', 'AreaPresentation', 'AreaResult', 'CheckResult', 'CheckSummary',
    'DOCTOR_JSON_SCHEMA_VERSION', 'DOCTOR_TIMES', 'DoctorVerdict', 'doctor_verdict',
    'DoctorResult', 'ProviderRecord', 'ScanResult',
    'ScanCompleteness', 'ScanTerminal',
]
