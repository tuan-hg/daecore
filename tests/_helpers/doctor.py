"""Complete typed Doctor results for interface and rendering tests."""
from datetime import UTC, datetime

from daecore.assurance.providers import ObservationVerdict
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.doctor.contracts import (
    CheckResult,
    DoctorResult,
    DoctorVerdict,
    ProviderRecord,
    ScanCompleteness,
    ScanResult,
    ScanTerminal,
)
from daecore.doctor.results import summarize_checks


def doctor_result(verdict=DoctorVerdict.PASS, *, checks=None,
                  completeness=ScanCompleteness.COMPLETE, evidence_persisted=True, blocker=None):
    catalog = build_builtin_catalog()
    if checks is None:
        checks = tuple(CheckResult(health.health_id, health.public_name, health.area, verdict,
                                   evidence_digest='a' * 64, observed_at='2026-10-11T00:00:00Z')
                       for health in catalog.ordered_health_contracts)
    summary = summarize_checks(checks)
    observed = {DoctorVerdict.PASS: ObservationVerdict.PASS, DoctorVerdict.ATTENTION: ObservationVerdict.WARN,
                DoctorVerdict.FAILED: ObservationVerdict.FAIL, DoctorVerdict.NOT_APPLICABLE: ObservationVerdict.NOT_APPLICABLE}
    records = tuple(ProviderRecord(
        check.check_id, f'{check.check_id}.provider', '1',
        ScanTerminal.MISSING if not check.available else (
            ScanTerminal.NOT_APPLICABLE if check.verdict is DoctorVerdict.NOT_APPLICABLE else ScanTerminal.OBSERVED),
        observed[check.verdict] if check.available else None,
        1, int(check.available), 'checks', 'a' * 64, 'b' * 64 if check.available else None,
        reason_code=check.reason_code, details=check.details,
    ) for check in checks)
    at = datetime(2026, 10, 11, tzinfo=UTC)
    return DoctorResult(
        completed=completeness in {ScanCompleteness.COMPLETE, ScanCompleteness.PARTIAL},
        verdict=summary.verdict if completeness is ScanCompleteness.COMPLETE and blocker is None else DoctorVerdict.FAILED,
        evidence_persisted=evidence_persisted, areas=summary.areas, duration_ms=17,
        scan=ScanResult('DS-test', completeness, 'c' * 64, 'd' * 64 if evidence_persisted else None,
                            records, at, at), blocker=blocker,
    )
