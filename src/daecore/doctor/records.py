"""How one check's outcome becomes a scan record and a reported check."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.doctor.contracts import (
    CheckResult,
    DoctorVerdict,
    ProviderRecord,
    ScanTerminal,
    doctor_verdict,
)
from daecore.doctor.findings import action_for_reason
from daecore.time_utils import format_time

_ANSWERED = frozenset({ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE})


def unobserved_record(health, terminal: ScanTerminal, reason_code: str) -> ProviderRecord:
    """The record of a check that returned no evidence."""
    return ProviderRecord(
        health_id=health.health_id,
        provider_id=health.provider_id,
        provider_version=None,
        terminal=terminal,
        verdict=None,
        work_units=0,
        completed_units=0,
        work_unit="units",
        identity_digest=None,
        evidence_digest=None,
        reason_code=reason_code,
    )


def with_plan(record: ProviderRecord, plan) -> ProviderRecord:
    """The same record, naming the work the check had planned."""
    return replace(
        record,
        provider_version=plan.provider_version,
        work_units=plan.work_units,
        work_unit=plan.work_unit,
        identity_digest=plan.identity_digest,
    )


def observed_record(health, plan, result: ProviderResult) -> ProviderRecord:
    """The record of a check that finished its planned work."""
    not_applicable = result.verdict is ObservationVerdict.NOT_APPLICABLE
    return ProviderRecord(
        health_id=health.health_id,
        provider_id=health.provider_id,
        provider_version=plan.provider_version,
        terminal=ScanTerminal.NOT_APPLICABLE if not_applicable else ScanTerminal.OBSERVED,
        verdict=result.verdict,
        work_units=plan.work_units,
        completed_units=plan.work_units,
        work_unit=plan.work_unit,
        identity_digest=plan.identity_digest,
        evidence_digest=result.evidence_digest,
        reason_code=result.reason_code,
        counts=result.counts,
        details=result.details,
        measures=result.measures,
    )


def voided_record(record: ProviderRecord, terminal: ScanTerminal, reason_code: str) -> ProviderRecord:
    """The same record without the evidence that no longer counts."""
    return replace(
        record,
        terminal=terminal,
        verdict=None,
        evidence_digest=None,
        reason_code=reason_code,
        counts={},
        measures={},
        details=(),
    )


def reported_check(
    health, record: ProviderRecord, result: ProviderResult | None, ended_at: datetime,
) -> CheckResult:
    """What Doctor shows for one record; evidence without its own time takes ``ended_at``."""
    answered = record.terminal in _ANSWERED
    if answered:
        assert result is not None
    return CheckResult(
        check_id=health.health_id,
        name=health.public_name,
        area=health.area,
        verdict=doctor_verdict(result.verdict) if answered else DoctorVerdict.FAILED,
        reason_code=record.reason_code,
        action=action_for_reason(record.reason_code),
        evidence_digest=result.evidence_digest if answered else None,
        observed_at=format_time(result.observed_at or ended_at) if answered else None,
        counts={} if result is None else result.counts,
        available=answered,
        details=record.details,
        measures={} if result is None else result.measures,
    )


__all__ = ["observed_record", "reported_check", "unobserved_record", "voided_record", "with_plan"]
