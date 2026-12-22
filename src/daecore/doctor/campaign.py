"""What one Doctor run has planned, observed and proved so far."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from daecore.assurance.providers import ProviderResult
from daecore.doctor.checks import Outcome, PlannedCheck
from daecore.doctor.contracts import (
    CheckResult,
    ProviderRecord,
    ScanCompleteness,
    ScanResult,
    ScanTerminal,
)
from daecore.doctor.records import reported_check, unobserved_record, voided_record

_UNANSWERED = frozenset({ScanTerminal.MISSING, ScanTerminal.FAILED, ScanTerminal.TIMED_OUT})


def _records_digest(records: tuple[ProviderRecord, ...]) -> str:
    encoded = json.dumps(
        [record.as_dict() for record in records],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(slots=True)
class Campaign:
    """One run's state, updated in place so an interrupt keeps what already finished."""

    scan_id: str
    started_at: datetime
    started_monotonic: float
    # The assurance ledger's position when the run began; ``None`` means nothing can be stored.
    watermark: Any
    blocker: dict[str, str | None] | None
    baseline: str
    ordered: tuple[Any, ...]
    planned: dict[str, PlannedCheck] = field(default_factory=dict)
    records: dict[str, ProviderRecord] = field(default_factory=dict)
    results: dict[str, ProviderResult] = field(default_factory=dict)
    ended_at: datetime | None = None
    # Whether the subject was unchanged after the last check.
    validated: bool = False
    # Whether the run's final state was stored, after which a failure is raised, not reported.
    sealed: bool = False

    def finish(self, check: PlannedCheck, outcome: Outcome) -> None:
        health_id = check.health.health_id
        self.records[health_id], result = outcome
        if result is not None:
            self.results[health_id] = result

    def unrecorded(self) -> list[PlannedCheck]:
        return [check for health_id, check in self.planned.items() if health_id not in self.records]

    def first_moved(self) -> tuple[str, ...]:
        """The first check whose own subject changed since it was planned, by name."""
        for health_id, check in self.planned.items():
            if check.moved():
                return (health_id,)
        return ()

    def void(self, terminal: ScanTerminal, reason_code: str) -> None:
        """Drop every observation, keeping only that each check was part of the run."""
        for health_id, record in self.records.items():
            self.records[health_id] = voided_record(record, terminal, reason_code)
        self.results.clear()

    def interrupt(self, reason_code: str) -> None:
        """Record every check that never got an outcome as interrupted."""
        for health in self.ordered:
            if health.health_id in self.records:
                continue
            check = self.planned.get(health.health_id)
            self.records[health.health_id] = (
                unobserved_record(health, ScanTerminal.INTERRUPTED, reason_code)
                if check is None
                else check.unobserved(ScanTerminal.INTERRUPTED, reason_code)
            )

    def ordered_records(self) -> tuple[ProviderRecord, ...]:
        return tuple(self.records[health.health_id] for health in self.ordered)

    def completeness(self) -> ScanCompleteness:
        if any(record.terminal in _UNANSWERED for record in self.records.values()):
            return ScanCompleteness.PARTIAL
        return ScanCompleteness.COMPLETE

    def scan(
        self, completeness: ScanCompleteness, *, seal: bool = False, changed: tuple[str, ...] = (),
    ) -> ScanResult:
        records = self.ordered_records()
        return ScanResult(
            scan_id=self.scan_id,
            completeness=completeness,
            baseline_digest=self.baseline,
            seal_digest=_records_digest(records) if seal else None,
            providers=records,
            started_at=self.started_at,
            ended_at=self.ended_at,
            changed=changed,
        )

    def checks(self) -> tuple[CheckResult, ...]:
        return tuple(
            reported_check(
                health, self.records[health.health_id], self.results.get(health.health_id), self.ended_at,
            )
            for health in self.ordered
        )


__all__ = ["Campaign"]
