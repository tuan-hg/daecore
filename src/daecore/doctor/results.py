"""Pure nine-area assembly for a completed set of observations."""
from __future__ import annotations

from collections.abc import Iterable

from daecore.assurance.contracts import AssuranceArea
from daecore.doctor.contracts import (
    AreaResult,
    CheckResult,
    CheckSummary,
    DoctorVerdict,
)


def roll_up_area(checks: Iterable[CheckResult]) -> DoctorVerdict:
    members = tuple(checks)
    if not members:
        raise ValueError("every Doctor area requires at least one health contract")
    verdicts = {member.verdict for member in members}
    if DoctorVerdict.FAILED in verdicts:
        return DoctorVerdict.FAILED
    if DoctorVerdict.ATTENTION in verdicts:
        return DoctorVerdict.ATTENTION
    if DoctorVerdict.PASS in verdicts:
        return DoctorVerdict.PASS
    return DoctorVerdict.NOT_APPLICABLE


def summarize_checks(checks: Iterable[CheckResult]) -> CheckSummary:
    members = tuple(checks)
    areas: list[AreaResult] = []
    for area in AssuranceArea:
        # Listed by name, so a reader finds a check where its name puts it.
        area_checks = tuple(sorted((member for member in members if member.area is area),
                                   key=lambda check: check.name.casefold()))
        areas.append(AreaResult(area.value, roll_up_area(area_checks), area_checks))
    area_results = tuple(areas)
    return CheckSummary(roll_up_area(members), area_results)



__all__ = ["summarize_checks", "roll_up_area"]
