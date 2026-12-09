from __future__ import annotations


def _check(
    area,
    *,
    verdict="pass",
    check_id="test.health",
    name="Test proof",
    reason_code=None,
    message=None,
    counts=None,
    observed_at=None,
    evidence_digest=None,
    action=None,
    available=True,
):
    from daecore.doctor.contracts import CheckResult, DoctorVerdict

    return CheckResult(
        check_id=check_id,
        name=name,
        area=area,
        verdict=DoctorVerdict(verdict),
        reason_code=reason_code,
        message=message,
        counts=counts or {},
        observed_at=observed_at,
        evidence_digest=evidence_digest,
        action=action,
        available=available,
    )


def test_result_always_projects_the_catalogs_nine_areas_in_order() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.results import summarize_checks

    checks = tuple(
        _check(area, check_id=f"test.health.{index}") for index, area in enumerate(AssuranceArea)
    )

    result = summarize_checks(checks)

    assert tuple(area.name for area in result.areas) == tuple(area.value for area in AssuranceArea)
    assert len(result.areas) == 9
    assert result.verdict.value == "pass"


def test_an_areas_checks_are_listed_by_name_not_by_id() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.results import summarize_checks

    area = AssuranceArea.BACKGROUND_SERVICES
    others = tuple(_check(other, check_id=f"test.{index}.health")
                   for index, other in enumerate(AssuranceArea) if other is not area)
    checks = (_check(area, check_id="background.labeling.health", name="Labeling"),
              _check(area, check_id="background.services.health", name="background service"),
              _check(area, check_id="background.mcp-continuity.health", name="Agent connections"), *others)

    listed = next(result for result in summarize_checks(checks).areas if result.name == area.value)

    assert [check.name for check in listed.checks] == ["Agent connections", "background service", "Labeling"]


def test_changing_checks_recomputes_presentation_without_changing_machine_shape():
    from dataclasses import replace

    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import AreaPresentation, AreaResult, DoctorVerdict

    area = AssuranceArea.RUNTIME_CONFIGURATION
    gap = _check(area, verdict="failed", reason_code="provider_missing", available=False)
    original = AreaResult(area.value, DoctorVerdict.FAILED, (gap,))
    changed = replace(original, checks=(replace(gap, reason_code="runtime_pointer_broken", available=True),))
    assert original.presentation is AreaPresentation.UNVERIFIED
    assert changed.presentation is AreaPresentation.FAILED
    assert tuple(changed.as_dict()) == ("name", "verdict", "checks")


def test_area_rollup_is_fail_then_attention_then_pass_then_not_applicable() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import DoctorVerdict
    from daecore.doctor.results import roll_up_area

    area = AssuranceArea.RUNTIME_CONFIGURATION
    assert roll_up_area((_check(area, verdict="failed"), _check(area))) is DoctorVerdict.FAILED
    assert (
        roll_up_area((_check(area, verdict="attention"), _check(area))) is DoctorVerdict.ATTENTION
    )
    assert (
        roll_up_area((_check(area), _check(area, verdict="not_applicable"))) is DoctorVerdict.PASS
    )
    assert (
        roll_up_area(
            (_check(area, verdict="not_applicable"), _check(area, verdict="not_applicable"))
        )
        is DoctorVerdict.NOT_APPLICABLE
    )


def test_real_health_reasons_render_as_plain_operator_guidance() -> None:
    from daecore.doctor.render import message_for_reason

    assert message_for_reason("memory_consistency_failed") == (
        "Stored memory links reference data that no longer exists."
    )
    assert message_for_reason("host_integration_drift") == (
        "Daecore's files in your agent apps differ from this version's."
    )
    assert message_for_reason("service_unresponsive") == (
        "Daecore is running but did not answer its health check."
    )
    assert message_for_reason("runtime_artifacts_stale") == (
        "The relay script agent apps start, or the daecore command, does not match the installed program."
    )


def test_a_busy_service_is_not_sent_to_restart() -> None:
    from daecore.doctor.guidance import action_for_reason

    assert "restart" not in action_for_reason("service_busy")
    assert action_for_reason("service_unresponsive") == "Run `daecore restart`."


def test_a_check_that_met_a_failed_lock_names_the_lock_and_the_operators_repair() -> None:
    from daecore._exclusive_lock import (
        ExecutionQueueLockError,
        LifecycleLockError,
        OperationAdmissionLockError,
    )
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    for fault in (OperationAdmissionLockError, LifecycleLockError, ExecutionQueueLockError):
        assert message_for_reason(fault.code) == f"Daecore could not acquire its {fault.noun} lock."
        assert action_for_reason(fault.code) == (
            "Repair access to Daecore's coordination files, then run `daecore doctor` again.")


def test_host_drift_counts_stay_compact_enough_for_one_detail_row() -> None:
    from daecore.doctor.render import detail_for_counts

    detail = detail_for_counts(
        "host_integration_drift",
        {
            "drifted_targets": 9,
            "customized_targets": 2,
            "targets": 30,
            "managed_hosts": 6,
        },
    )

    assert detail == ("9 outdated files · 2 customized files · 30 managed files · 6 agent apps")
    assert len(detail) <= 76


def test_retrieval_failure_detail_names_the_broken_invariant() -> None:
    from daecore.doctor.render import detail_for_counts

    detail = detail_for_counts(
        "retrieval_generation_inconsistent",
        {
            "config_hash_faults": 1,
            "fts_faults": 0,
            "authority_hash_faults": 0,
            "workspace_ledger_faults": 0,
            "source_coverage_faults": 0,
            "functional_probe_faults": 0,
            "publication_faults": 0,
            "chunks": 17_435,
            "sources": 303,
        },
    )

    assert detail == (
        "1 configuration mismatch · 17,435 indexed passages · 303 sources"
    )
