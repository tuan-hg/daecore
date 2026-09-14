from __future__ import annotations

import io
from datetime import UTC, datetime

import pytest


class _Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_activity_label_keeps_spaced_dots_at_every_width(monkeypatch) -> None:
    from daecore.doctor.deep.render import activity_label

    stream = _Tty()
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)
    assert activity_label(stream) == "Diagnosing . . ."

    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 44)
    assert activity_label(stream) == "Diagnosing . . ."
    assert "…" not in activity_label(stream)


def test_deep_progress_scopes_the_exact_blue_to_cyan_gradient(monkeypatch) -> None:
    from daecore.doctor.deep.render import deep_progress_factory

    stream = _Tty()
    captured = {}

    class Progress:
        def __init__(self, label, total, **kwargs):
            captured.update(label=label, total=total, **kwargs)

    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)
    monkeypatch.setattr("daecore.term.Progress", Progress)

    deep_progress_factory(stream)(17)

    assert captured["label"] == "Diagnosing . . ."
    assert captured["total"] == 17
    assert captured["gradient"] == ("#3B82F6", "#22D3EE")
    assert captured["stream"] is stream


def test_deep_renderer_reuses_semantic_area_and_child_hierarchy(monkeypatch) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.deep.contracts import (
        DeepDoctorResult,
        DeepScanResult,
        ScanCompleteness,
    )
    from daecore.doctor.deep.render import render_human
    from daecore.doctor.standard.contracts import (
        AreaResult,
        CheckResult,
        DoctorVerdict,
    )

    checks = tuple(
        CheckResult(
            check_id=f"test.{index}.health",
            name=("Runtime configuration" if index == 0 else f"Proof {index}"),
            area=area,
            verdict=(DoctorVerdict.FAILED if index == 0 else DoctorVerdict.PASS),
            reason_code=("provider_invalid" if index == 0 else None),
            counts=({"faults": 1} if index == 0 else {}),
        )
        for index, area in enumerate(AssuranceArea)
    )
    areas = tuple(
        AreaResult(area.value, checks[index].verdict, (checks[index],))
        for index, area in enumerate(AssuranceArea)
    )
    now = datetime(2026, 8, 14, tzinfo=UTC)
    result = DeepDoctorResult(
        completed=True,
        verdict=DoctorVerdict.FAILED,
        evidence_persisted=True,
        areas=areas,
        duration_ms=1000,
        scan=DeepScanResult(
            scan_id="DS-test",
            completeness=ScanCompleteness.PARTIAL,
            baseline_digest="a" * 64,
            seal_digest="b" * 64,
            providers=(),
            started_at=now,
            ended_at=now,
        ),
    )
    stream = _Tty()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)

    render_human(result, stream=stream)

    rendered = stream.getvalue()
    assert rendered.startswith(
        "\n\x1b[1mDeep diagnosis\x1b[0m\n\n\x1b[1mRuntime & configuration\x1b[0m"
    )
    assert "Daecore Doctor" not in rendered
    assert "\x1b[2m..." in rendered
    assert "\x1b[2mRuntime configuration\x1b[0m" in rendered
    assert "\x1b[32m✓\x1b[0m" in rendered
    assert "The health proof returned invalid evidence." in rendered
    assert "✗ FAILED" in rendered


@pytest.mark.parametrize("blocked", [False, True])
def test_missing_evidence_does_not_hide_an_incomplete_scan_or_blocker(blocked):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.deep.contracts import DeepDoctorResult, DeepScanResult, ScanCompleteness
    from daecore.doctor.deep.render import render_human
    from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.standard.engine import assemble_standard_result

    checks = tuple(
        CheckResult(f"proof.{index}", "Proof", area, DoctorVerdict.FAILED,
                    reason_code="evidence_missing")
        for index, area in enumerate(AssuranceArea)
    )
    standard = assemble_standard_result(checks, completed=True, evidence_persisted=False, duration_ms=1)
    now = datetime(2026, 9, 13, tzinfo=UTC)
    result = DeepDoctorResult(
        completed=blocked, verdict=standard.verdict, evidence_persisted=False,
        areas=standard.areas, duration_ms=1,
        scan=DeepScanResult("DS-stopped", ScanCompleteness.PARTIAL if blocked else ScanCompleteness.INTERRUPTED,
                            "a" * 64, None, (), now, now),
        blocker={"reason_code": "proof_persistence_failed", "owner": "storage", "action": "Restore access."}
        if blocked else None,
    )
    output = _Tty()
    render_human(result, stream=output)
    assert "UNVERIFIED" in output.getvalue()
    assert "✗" in output.getvalue().splitlines()[-1]
    if blocked:
        assert "Restore access." in output.getvalue()
