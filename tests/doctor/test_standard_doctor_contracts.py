from __future__ import annotations

import io

import pytest


class _Utf8Stream(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return False


class _Utf8Tty(_Utf8Stream):
    def isatty(self) -> bool:
        return True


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
):
    from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict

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
    )


def test_standard_result_always_projects_the_catalogs_nine_areas_in_order() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result

    checks = tuple(
        _check(area, check_id=f"test.health.{index}") for index, area in enumerate(AssuranceArea)
    )

    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=True,
        duration_ms=17,
    )

    assert tuple(area.name for area in result.areas) == tuple(area.value for area in AssuranceArea)
    assert len(result.areas) == 9
    assert result.verdict.value == "pass"


def test_stale_checks_are_unverified_with_one_refresh_hint():
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = tuple(
        _check(area, check_id=f'test.{index}', verdict='failed', reason_code='evidence_stale')
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks, completed=True, evidence_persisted=True, duration_ms=1,
    )
    output = _Utf8Stream()
    render_human(result, stream=output)
    text = output.getvalue()
    assert text.count('UNVERIFIED') == 9
    assert 'FAILED' not in text and '✗' not in text
    assert text.count('daecore doctor --deep') == 1
    assert result.verdict.value == 'failed', 'presentation must not grant a healthy verdict'
    assert all(check['verdict'] == 'failed' for area in result.as_dict()['areas'] for check in area['checks'])


def test_real_fault_stays_failed_beside_stale_evidence():
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = tuple(
        _check(area, check_id=f'test.{index}', verdict='failed', reason_code=(
            'storage_integrity_failed' if index == 2 else 'evidence_stale'
        )) for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(checks, completed=True, evidence_persisted=True, duration_ms=1)
    output = _Utf8Stream()
    render_human(result, stream=output)
    text = output.getvalue()
    assert text.count('FAILED') == 1
    assert 'Encrypted storage failed its structural integrity check.' in text
    assert '1 component failed' in text


def test_missing_model_proof_with_an_inapplicable_accelerator_stays_unverified():
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_connected, render_human

    checks = [_check(area, check_id=f'test.{index}') for index, area in enumerate(AssuranceArea)]
    area = AssuranceArea.MODELS_ACCELERATION
    checks = [check for check in checks if check.area is not area]
    checks.extend((
        _check(area, check_id='model-proof', name='Model proof', verdict='failed', reason_code='evidence_missing'),
        _check(area, check_id='accelerator', name='Accelerator', verdict='not_applicable', reason_code='acceleration_declined'),
    ))
    result = assemble_standard_result(checks, completed=True, evidence_persisted=True, duration_ms=1)
    output = _Utf8Stream()
    render_human(result, stream=output)
    assert 'UNVERIFIED' in output.getvalue()
    assert 'FAILED' not in output.getvalue()
    assert '1 component could not be proven current' in output.getvalue()
    connected = _Utf8Stream()
    render_connected(result, stream=connected)
    assert '✗' not in connected.getvalue()
    assert result.verdict.value == 'failed'
    assert result.as_dict()['schema_version'] == 4


@pytest.mark.parametrize(
    ("companion_verdict", "reason", "label", "mark"),
    [
        ("pass", None, "UNVERIFIED", "▲"),
        ("attention", "acceleration_not_active", "UNVERIFIED", "▲"),
        ("not_applicable", "installation_disabled", "UNVERIFIED", "▲"),
        ("failed", "model_functional_probe_failed", "FAILED", "✗"),
    ],
)
def test_mixed_evidence_preserves_findings_in_every_human_report(
    companion_verdict, reason, label, mark,
):
    from datetime import UTC, datetime

    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.deep.contracts import DeepDoctorResult, DeepScanResult, ScanCompleteness
    from daecore.doctor.deep.render import render_human as render_deep
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_connected, render_human

    area = AssuranceArea.MODELS_ACCELERATION
    checks = tuple(
        _check(member, check_id=f"test.{index}")
        for index, member in enumerate(AssuranceArea) if member is not area
    ) + (
        _check(area, check_id="missing", verdict="failed", reason_code="evidence_missing",
               action="Refresh model evidence."),
        _check(area, check_id="stale", verdict="failed", reason_code="evidence_stale",
               action="Refresh stored evidence."),
        _check(area, check_id="companion", name="Companion check", verdict=companion_verdict,
               reason_code=reason, action="Resolve the companion finding."),
    )
    result = assemble_standard_result(checks, completed=True, evidence_persisted=True, duration_ms=1)
    now = datetime(2026, 9, 13, tzinfo=UTC)
    deep = DeepDoctorResult(
        completed=True, verdict=result.verdict, evidence_persisted=True,
        areas=result.areas, duration_ms=1,
        scan=DeepScanResult("DS-mixed", ScanCompleteness.PARTIAL, "a" * 64,
                            "b" * 64, (), now, now),
    )
    for render, report, verbose in ((render_human, result, False), (render_human, result, True),
                                     (render_deep, deep, False)):
        output = _Utf8Stream()
        render(report, stream=output, verbose=verbose)
        text = output.getvalue()
        assert f"{mark} {label}" in text
        assert text.count("Refresh model evidence.") == 1
        assert text.count("Refresh stored evidence.") == 1
        if companion_verdict != "pass":
            assert "Companion check" in text
            assert "Resolve the companion finding." in text
        assert text.splitlines()[-1].startswith(mark)
    connected = _Utf8Stream()
    render_connected(result, stream=connected)
    assert connected.getvalue().strip().startswith(mark)
    for report in (result, deep):
        payload = report.as_dict()
        assert payload["schema_version"] == 4
        assert payload["verdict"] == "failed"
        assert "presentation" not in payload["areas"][1]
        assert payload["areas"][1]["verdict"] == "failed"


def test_changing_checks_recomputes_presentation_without_changing_machine_shape():
    from dataclasses import replace

    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.contracts import AreaPresentation, AreaResult, DoctorVerdict

    area = AssuranceArea.RUNTIME_CONFIGURATION
    gap = _check(area, verdict="failed", reason_code="evidence_stale")
    original = AreaResult(area.value, DoctorVerdict.FAILED, (gap,))
    changed = replace(original, checks=(replace(gap, reason_code="runtime_pointer_broken"),))
    assert original.presentation is AreaPresentation.UNVERIFIED
    assert changed.presentation is AreaPresentation.FAILED
    assert tuple(changed.as_dict()) == ("name", "verdict", "checks")


def test_area_rollup_is_fail_then_attention_then_pass_then_not_applicable() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.contracts import DoctorVerdict
    from daecore.doctor.standard.engine import roll_up_area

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


def test_human_renderer_aligns_explicit_verdicts_and_marks_non_green_checks(
    monkeypatch,
) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = []
    for index, area in enumerate(AssuranceArea):
        if area is AssuranceArea.MODELS_ACCELERATION:
            checks.append(
                _check(
                    area,
                    verdict="attention",
                    check_id="models.inference.health",
                    name="Model inference",
                    reason_code="model_evidence_aging",
                    message="Model evidence is approaching its freshness limit.",
                )
            )
        else:
            checks.append(_check(area, check_id=f"test.health.{index}"))
    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=True,
        duration_ms=21,
    )
    stream = _Utf8Stream()
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 72)

    render_human(result, stream=stream)

    lines = stream.getvalue().splitlines()
    area_lines = [
        line
        for line in lines
        if line.rstrip().endswith(("✓ PASS", "▲ ATTENTION", "✗ FAILED", "– N/A"))
    ]
    assert len(area_lines) == 9
    assert len({len(line) for line in area_lines}) == 1
    assert area_lines[0] == ("Runtime & configuration " + "." * 41 + " ✓ PASS")
    assert "Daecore Doctor" not in stream.getvalue()
    assert "  ▲ Model inference" in stream.getvalue()
    assert "Model evidence is approaching its freshness limit." in stream.getvalue()
    assert "Test proof" not in stream.getvalue()
    assert "healthy" not in stream.getvalue().lower()
    assert "▲ 1 component needs attention" in stream.getvalue()
    assert "✗ 1 component needs attention" not in stream.getvalue()


def test_human_renderer_keeps_area_labels_bold_and_child_labels_subdued(
    monkeypatch,
) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = tuple(
        _check(
            area,
            verdict=("failed" if area is AssuranceArea.MODELS_ACCELERATION else "pass"),
            check_id=f"test.health.{index}",
            name=("Model inference" if area is AssuranceArea.MODELS_ACCELERATION else "Test proof"),
            reason_code=("provider_invalid" if area is AssuranceArea.MODELS_ACCELERATION else None),
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=True,
        duration_ms=21,
    )
    stream = _Utf8Tty()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 72)

    render_human(result, stream=stream)

    rendered = stream.getvalue()
    assert "\x1b[1mModels & acceleration\x1b[0m" in rendered
    assert "\x1b[1mRuntime & configuration\x1b[0m" in rendered
    assert "\x1b[2m..." in rendered
    assert "\x1b[31;1m✗ FAILED\x1b[0m" in rendered
    assert "\x1b[2mModel inference\x1b[0m" in rendered
    assert "The health proof returned invalid evidence." in rendered


def test_verbose_is_the_only_human_surface_that_shows_bounded_evidence(
    monkeypatch,
) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = tuple(
        _check(
            area,
            verdict=("attention" if index == 0 else "pass"),
            check_id=f"test.health.{index}",
            name=("Runtime proof" if index == 0 else "Test proof"),
            observed_at="2026-08-15T12:34:56+00:00",
            evidence_digest="a" * 64,
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=True,
        duration_ms=21,
    )
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)

    ordinary = _Utf8Stream()
    render_human(result, stream=ordinary)
    assert "observed 2026-08-15" not in ordinary.getvalue()
    assert "evidence aaaaaaaaaaaa" not in ordinary.getvalue()

    verbose = _Utf8Stream()
    render_human(result, verbose=True, stream=verbose)
    assert "observed 2026-08-15T12:34:56+00:00" in verbose.getvalue()
    assert "evidence aaaaaaaaaaaa" in verbose.getvalue()
    assert "a" * 13 not in verbose.getvalue()


def test_real_health_reasons_render_as_plain_operator_guidance() -> None:
    from daecore.doctor.rendering import message_for_reason

    assert message_for_reason("memory_consistency_failed") == (
        "Stored memory links reference data that no longer exists."
    )
    assert message_for_reason("host_integration_drift") == (
        "Managed host files differ from the current Daecore templates."
    )
    assert message_for_reason("service_unresponsive") == (
        "The background service is running but did not answer its health probe."
    )
    assert message_for_reason("runtime_artifacts_stale") == (
        "The stable MCP relay copy or the Daecore command launcher does not match "
        "the active runtime."
    )


def test_a_busy_service_is_not_sent_to_restart() -> None:
    from daecore.doctor.guidance import action_for_reason

    assert "restart" not in action_for_reason("service_busy")
    assert action_for_reason("service_unresponsive") == "Run `daecore restart`."


def test_non_green_checks_show_only_reason_relevant_diagnostic_counts(
    monkeypatch,
) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result
    from daecore.doctor.standard.render import render_human

    checks = tuple(
        _check(
            area,
            verdict=("failed" if area is AssuranceArea.MEMORY_LIFECYCLE else "pass"),
            check_id=f"test.health.{index}",
            name=("Memory lifecycle" if area is AssuranceArea.MEMORY_LIFECYCLE else "Test proof"),
            reason_code=(
                "memory_consistency_failed" if area is AssuranceArea.MEMORY_LIFECYCLE else None
            ),
            counts=(
                {
                    "consistency_faults": 1,
                    "records": 1_953,
                    "events": 67_328,
                }
                if area is AssuranceArea.MEMORY_LIFECYCLE
                else None
            ),
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=True,
        duration_ms=21,
    )
    stream = _Utf8Stream()
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)

    render_human(result, stream=stream)

    rendered = stream.getvalue()
    assert "1 consistency fault · 1,953 records" in rendered
    assert "67,328" not in rendered
    memory_check = next(
        check
        for area in result.as_dict()["areas"]
        for check in area["checks"]
        if check["id"] == "test.health.3"
    )
    assert memory_check["counts"]["consistency_faults"] == 1


def test_host_drift_counts_stay_compact_enough_for_one_detail_row() -> None:
    from daecore.doctor.rendering import detail_for_counts

    detail = detail_for_counts(
        "host_integration_drift",
        {
            "drifted_targets": 9,
            "customized_targets": 2,
            "targets": 30,
            "managed_hosts": 6,
        },
    )

    assert detail == ("9 outdated files · 2 customized files · 30 managed files · 6 hosts")
    assert len(detail) <= 76


def test_retrieval_failure_detail_names_the_broken_invariant() -> None:
    from daecore.doctor.rendering import detail_for_counts

    detail = detail_for_counts(
        "retrieval_generation_inconsistent",
        {
            "config_hash_faults": 1,
            "fts_faults": 0,
            "authority_hash_faults": 0,
            "report_faults": 0,
            "source_coverage_faults": 0,
            "functional_probe_faults": 0,
            "publication_faults": 0,
            "chunks": 17_435,
            "sources": 303,
        },
    )

    assert detail == (
        "1 configuration mismatch · 17,435 indexed chunks · 303 sources"
    )


def test_narrow_area_truncation_uses_spaced_dots(monkeypatch) -> None:
    from daecore.doctor.rendering import area_line
    from daecore.doctor.standard.contracts import AreaResult, DoctorVerdict

    stream = _Utf8Tty()
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 24)

    rendered = area_line(
        AreaResult("An intentionally long diagnostic area name", DoctorVerdict.FAILED, ()),
        stream=stream,
    )

    assert " . . ." in rendered
    assert "..." in rendered
    assert "…" not in rendered


def test_schema_four_separates_completion_verdict_and_persistence() -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.engine import assemble_standard_result

    checks = tuple(
        _check(
            area,
            verdict="failed" if area is AssuranceArea.RECOVERY else "pass",
            check_id=f"test.health.{index}",
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=False,
        duration_ms=814,
    )

    payload = result.as_dict()
    assert tuple(payload) == (
        "schema_version",
        "command",
        "tier",
        "completed",
        "verdict",
        "evidence_persisted",
        "areas",
        "duration_ms",
    )
    assert payload["schema_version"] == 4
    assert payload["command"] == "doctor"
    assert payload["tier"] == "standard"
    assert payload["completed"] is True
    assert payload["verdict"] == "failed"
    assert payload["evidence_persisted"] is False
    assert len(payload["areas"]) == 9
    assert "ok" not in payload


@pytest.mark.parametrize("retired_option", ["--all", "--three-state"])
def test_parser_rejects_retired_modes_and_suppresses_unrelated_housekeeping(
    retired_option,
) -> None:
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    args = parser.parse_args(["doctor"])

    assert args._skip_autonomous_housekeeping is True
    assert not hasattr(args, "all")
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["doctor", retired_option])
    assert raised.value.code == 2


def test_parser_exposes_only_one_deep_mode() -> None:
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    args = parser.parse_args(["doctor", "--deep"])

    assert args.deep is True
    for retired in ("--fix", "--no-repair", "--yes", "--dry-run"):
        with pytest.raises(SystemExit) as raised:
            parser.parse_args(["doctor", retired])
        assert raised.value.code == 2
