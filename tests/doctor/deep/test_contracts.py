from __future__ import annotations

from datetime import UTC, datetime

import pytest


def test_work_plan_requires_measured_work_and_safe_action_copy() -> None:
    from daecore.doctor.deep.contracts import DeepWorkPlan

    plan = DeepWorkPlan(
        provider_id="runtime.configuration.provider",
        provider_version="1",
        work_units=42,
        work_unit="bytes",
        scratch_bytes=0,
        identity_digest="a" * 64,
        action="Checking runtime configuration . . .",
    )

    assert plan.work_units == 42
    with pytest.raises(ValueError, match="positive"):
        DeepWorkPlan(
            provider_id=plan.provider_id,
            provider_version=plan.provider_version,
            work_units=0,
            work_unit=plan.work_unit,
            scratch_bytes=0,
            identity_digest=plan.identity_digest,
            action=plan.action,
        )
    with pytest.raises(ValueError, match="spaced dots"):
        DeepWorkPlan(
            provider_id=plan.provider_id,
            provider_version=plan.provider_version,
            work_units=1,
            work_unit=plan.work_unit,
            scratch_bytes=0,
            identity_digest=plan.identity_digest,
            action="Checking runtime configuration…",
        )
    with pytest.raises(ValueError, match="spaced dots"):
        DeepWorkPlan(
            provider_id=plan.provider_id,
            provider_version=plan.provider_version,
            work_units=1,
            work_unit=plan.work_unit,
            scratch_bytes=0,
            identity_digest=plan.identity_digest,
            action="Checking runtime configuration...",
        )


def test_deep_machine_contract_is_content_free_and_keeps_scan_truth_separate() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.deep.contracts import (
        DeepDoctorResult,
        DeepProviderRecord,
        DeepScanResult,
        ScanCompleteness,
        ScanTerminal,
    )
    from daecore.doctor.standard.contracts import (
        AreaResult,
        CheckResult,
        DoctorVerdict,
    )

    checks = tuple(
        CheckResult(
            check_id=f"test.{index}.health",
            name=f"Proof {index}",
            area=area,
            verdict=DoctorVerdict.PASS,
        )
        for index, area in enumerate(AssuranceArea)
    )
    areas = tuple(
        AreaResult(area.value, DoctorVerdict.PASS, (checks[index],))
        for index, area in enumerate(AssuranceArea)
    )
    record = DeepProviderRecord(
        health_id=checks[0].check_id,
        provider_id="test.provider",
        provider_version="1",
        terminal=ScanTerminal.OBSERVED,
        verdict=DoctorVerdict.PASS.value,
        work_units=7,
        completed_units=7,
        work_unit="records",
        identity_digest="a" * 64,
        evidence_digest="b" * 64,
        counts={"faults": 1, "records": 7},
    )
    scan = DeepScanResult(
        scan_id="DS-test",
        completeness=ScanCompleteness.COMPLETE,
        baseline_digest="c" * 64,
        seal_digest="d" * 64,
        providers=(record,),
        started_at=datetime(2026, 8, 14, tzinfo=UTC),
        ended_at=datetime(2026, 8, 14, 0, 0, 1, tzinfo=UTC),
        repair_admission_enabled=True,
    )
    result = DeepDoctorResult(
        completed=True,
        verdict=DoctorVerdict.PASS,
        evidence_persisted=True,
        areas=areas,
        repairs=(),
        duration_ms=1000,
        scan=scan,
    )

    payload = result.as_dict()
    assert payload["schema_version"] == 3
    assert payload["tier"] == "deep"
    assert payload["scan"]["completeness"] == "complete"
    assert payload["scan"]["providers"][0]["work"] == {
        "completed": 7,
        "total": 7,
        "unit": "records",
    }
    assert payload["scan"]["providers"][0]["counts"] == {
        "faults": 1,
        "records": 7,
    }
    assert "C:\\" not in str(payload)
    assert "content" not in payload["scan"]["providers"][0]
