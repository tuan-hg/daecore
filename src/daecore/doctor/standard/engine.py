"""Pure nine-area assembly for the fast Doctor result."""
from __future__ import annotations

from collections.abc import Iterable

from daecore.assurance.contracts import AssuranceArea
from daecore.doctor.standard.contracts import (
    INSTALLATION_DISABLED,
    AreaResult,
    CheckResult,
    DoctorResult,
    DoctorVerdict,
)


def _paused(checks: Iterable[CheckResult]) -> bool:
    return any(check.reason_code == INSTALLATION_DISABLED for check in checks)


def roll_up_area(checks: Iterable[CheckResult]) -> DoctorVerdict:
    members = tuple(checks)
    if not members:
        raise ValueError("every Doctor area requires at least one health contract")
    verdicts = {member.verdict for member in members}
    if DoctorVerdict.FAILED in verdicts:
        return DoctorVerdict.FAILED
    if DoctorVerdict.ATTENTION in verdicts:
        return DoctorVerdict.ATTENTION
    # A paused proof outranks a pass: the component is not proven while the
    # disabled installation records nothing for it, and a passing verdict
    # would drop the paused check from the report.
    if _paused(members):
        return DoctorVerdict.NOT_APPLICABLE
    if DoctorVerdict.PASS in verdicts:
        return DoctorVerdict.PASS
    return DoctorVerdict.NOT_APPLICABLE


def _roll_up_result(areas: tuple[AreaResult, ...], *, completed: bool) -> DoctorVerdict:
    if not completed:
        return DoctorVerdict.FAILED
    verdicts = {area.verdict for area in areas}
    if DoctorVerdict.FAILED in verdicts:
        return DoctorVerdict.FAILED
    if DoctorVerdict.ATTENTION in verdicts:
        return DoctorVerdict.ATTENTION
    if _paused(check for area in areas for check in area.checks):
        return DoctorVerdict.NOT_APPLICABLE
    if DoctorVerdict.PASS in verdicts:
        return DoctorVerdict.PASS
    return DoctorVerdict.NOT_APPLICABLE


def assemble_standard_result(
    checks: Iterable[CheckResult],
    *,
    completed: bool,
    evidence_persisted: bool,
    duration_ms: int,
) -> DoctorResult:
    members = tuple(checks)
    areas: list[AreaResult] = []
    for area in AssuranceArea:
        area_checks = tuple(member for member in members if member.area is area)
        areas.append(AreaResult(area.value, roll_up_area(area_checks), area_checks))
    area_results = tuple(areas)
    return DoctorResult(
        completed=completed,
        verdict=_roll_up_result(area_results, completed=completed),
        evidence_persisted=evidence_persisted,
        areas=area_results,
        duration_ms=duration_ms,
    )


__all__ = ["assemble_standard_result", "roll_up_area"]
