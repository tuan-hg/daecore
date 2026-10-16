from __future__ import annotations

import io
from datetime import UTC, datetime

import pytest


class _Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_progress_scopes_the_exact_blue_to_cyan_gradient(monkeypatch) -> None:
    from daecore.doctor.render import progress_factory

    stream = _Tty()
    captured = {}

    class Progress:
        def __init__(self, label, total, **kwargs):
            captured.update(label=label, total=total, **kwargs)

    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 80)
    monkeypatch.setattr("daecore.term.Progress", Progress)

    progress_factory(stream)(17)

    assert captured["label"] == "Diagnosing . . ."
    assert captured["total"] == 17
    assert captured["gradient"] == ("#3B82F6", "#22D3EE")
    assert captured["stream"] is stream


def test_renderer_reuses_semantic_area_and_child_hierarchy(monkeypatch) -> None:
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import (
        AreaResult,
        CheckResult,
        DoctorResult,
        DoctorVerdict,
        ScanCompleteness,
        ScanResult,
    )
    from daecore.doctor.render import render_human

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
    result = DoctorResult(
        completed=True,
        verdict=DoctorVerdict.FAILED,
        evidence_persisted=True,
        areas=areas,
        duration_ms=1000,
        scan=ScanResult(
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
    assert rendered.startswith("\n\x1b[1mDaecore Doctor\x1b[0m\n")
    assert 'Runtime & configuration' in rendered and 'Runtime configuration:' in rendered
    assert r'\x1b[' not in rendered, 'Doctor must preserve its own styling'
    assert '....' not in rendered and 'FAILED' not in rendered
    assert 'Proof 1' not in rendered  # passing checks expand only in verbose
    assert "\x1b[32m✓\x1b[0m" in rendered
    assert "The health proof returned invalid evidence." in rendered
    assert '1 failed' in rendered


@pytest.mark.parametrize("blocked", [False, True])
def test_missing_evidence_does_not_hide_an_incomplete_scan_or_blocker(blocked):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import (
        CheckResult,
        DoctorResult,
        DoctorVerdict,
        ScanCompleteness,
        ScanResult,
    )
    from daecore.doctor.render import render_human
    from daecore.doctor.results import summarize_checks

    checks = tuple(
        CheckResult(f"proof.{index}", "Proof", area, DoctorVerdict.FAILED,
                    reason_code="provider_missing", available=False)
        for index, area in enumerate(AssuranceArea)
    )
    summary = summarize_checks(checks)
    now = datetime(2026, 9, 13, tzinfo=UTC)
    result = DoctorResult(
        completed=blocked, verdict=summary.verdict, evidence_persisted=False,
        areas=summary.areas, duration_ms=1,
        scan=ScanResult("DS-stopped", ScanCompleteness.PARTIAL if blocked else ScanCompleteness.INTERRUPTED,
                            "a" * 64, None, (), now, now),
        blocker={"reason_code": "proof_persistence_failed", "owner": "storage", "action": "Restore access."}
        if blocked else None,
    )
    output = _Tty()
    render_human(result, stream=output)
    assert "unavailable" in output.getvalue()
    assert "✗" in output.getvalue().splitlines()[-1]
    if blocked:
        assert "Restore access." in output.getvalue()


def test_doctor_check_data_is_escaped_before_styling(monkeypatch):
    import re

    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.render import check_lines

    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('FORCE_COLOR', '1')
    payload = 'detail\x1b[2J\u202e hidden'
    check = CheckResult('test', payload, next(iter(AssuranceArea)), DoctorVerdict.FAILED,
                        message=payload, action=payload, observed_at=payload,
                        evidence_digest=payload, details=('detail\u202e hidden',))
    rendered = '\n'.join(check_lines(check, width=100, verbose=True, stream=_Tty()))
    assert '\x1b[' in rendered
    plain = re.sub(r'\x1b\[[0-9;]*m', '', rendered)
    assert '\x1b' not in plain and '\u202e' not in plain
    assert r'\x1b[2J' in plain


@pytest.mark.parametrize(('action', 'expected'), [
    ('Run `daecore update`.', '      fix: daecore update'),
    ('Retry `daecore doctor` after the active scan finishes.',
     '      fix: Retry `daecore doctor` after the active scan finishes.'),
])
def test_a_problem_ends_with_the_fix_line_under_its_text(action, expected):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.render import check_lines

    check = CheckResult('test', 'Model inference', next(iter(AssuranceArea)), DoctorVerdict.FAILED,
                        message='A required model is missing or incomplete.', action=action)
    lines = check_lines(check, width=100, verbose=False, stream=io.StringIO())
    assert lines[0].startswith('    ') and lines[-1] == expected


def test_a_problem_detail_shows_how_much_the_check_scanned():
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.render import check_lines

    check = CheckResult('observability.event-schema.health', 'Event records', next(iter(AssuranceArea)),
                        DoctorVerdict.ATTENTION, reason_code='event_schema_drift',
                        counts={'issues': 2}, measures={'records_checked': 1234})
    lines = check_lines(check, width=100, verbose=False, stream=io.StringIO())
    assert '      2 schema issues · 1,234 events checked' in lines
    assert check.as_dict()['measures'] == {'records_checked': 1234}
