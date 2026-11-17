from __future__ import annotations

import io
import re
from datetime import UTC, datetime

import pytest


class _Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_doctor_reports_its_checks_and_nothing_about_memory_content_or_files():
    from daecore import term
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    result = doctor_result()
    stream = io.StringIO()
    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream, verbose=True)
    text = stream.getvalue()
    # Citations belong to memory health and retained files to status.
    assert 'itation' not in text and 'Retained' not in text
    # Verbose says when each check ran; JSON keeps its evidence digest.
    assert 'checked ' in text and 'evidence' not in text
    assert {'citations', 'resources'}.isdisjoint(result.as_dict())


def test_analyzing_fills_one_bar_with_an_equal_share_for_each_check() -> None:
    from types import SimpleNamespace

    from daecore import term
    from daecore.doctor.render import ANALYZING, CheckProgress

    seen = []
    progress = CheckProgress(io.StringIO())
    stores = SimpleNamespace(health_id="storage.encryption.health")
    hosts = SimpleNamespace(health_id="host.integrations.health")
    with term.observe_progress(lambda label, done, total, note: seen.append((label, done, total, note))):
        progress.phase(ANALYZING)
        with progress(2) as live:
            live.begin(stores, SimpleNamespace(action="Checking encrypted stores . . .", work_unit="bytes",
                                               work_units=3 << 29))
            live.set_note("Checking encrypted stores . . .")
            live.update(1 << 29)
            live.begin(hosts, SimpleNamespace(action="Checking host integrations . . .", work_unit="targets",
                                              work_units=3))
            live.update(3)
        # Sealing runs inside the runner after its last check; the command then clears the loader.
        live.update(3 << 29)
        progress.phase(None)

    assert seen == [
        (ANALYZING, None, None, ""),
        # The bar replaces the loader at once.
        (ANALYZING, 0, 200, ""),
        # A third of the first check's bytes fill a third of its half; no check is named.
        (ANALYZING, 33, 200, ""),
        (ANALYZING, 100, 200, ""),
        (ANALYZING, 200, 200, ""),
        # The last check's end confirms the full bar before the results are saved.
        (ANALYZING, 200, 200, ""),
        ("Saving the results", None, None, ""),
    ]
    # Each check's time runs until the next one starts.
    assert set(progress.seconds) == {"storage.encryption.health", "host.integrations.health"}


def test_renderer_reuses_semantic_area_and_child_hierarchy(monkeypatch) -> None:
    from daecore import term
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import (
        AreaResult,
        CheckResult,
        DoctorResult,
        DoctorVerdict,
        ScanCompleteness,
        ScanResult,
    )
    from daecore.doctor.render import TITLE, render_human

    checks = tuple(
        CheckResult(
            check_id=f"test.{index}.health",
            name=("Installation and settings" if index == 0 else f"Proof {index}"),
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

    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream, seconds={"test.0.health": 2.0})

    rendered = stream.getvalue()
    plain = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in rendered.splitlines()]
    assert plain[0] == "Checking Daecore"
    assert r'\x1b[' not in rendered, 'Doctor must preserve its own styling'
    assert '....' not in rendered and 'FAILED' not in rendered
    assert "    ✓ Proof 1" in plain  # every applicable check shows its row
    # The area's row carries its time; its problem sits indented beneath it.
    area = next(index for index, line in enumerate(plain) if 'Installation & settings' in line)
    assert plain[area] == "  ✗ Installation & settings · 2.0s — failed"
    assert plain[area + 1].startswith("    ✗ Installation and settings: The health proof returned invalid evidence.")
    assert plain[-1].startswith("✗ 8 passed · 1 failed · diagnosis partial")


def _views(monkeypatch, **options):
    """One finished campaign rendered with ``options``: a passing, a not-applicable and a problem check."""
    from daecore import term
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import (
        AreaResult,
        CheckResult,
        DoctorResult,
        DoctorVerdict,
        ScanCompleteness,
        ScanResult,
    )
    from daecore.doctor.render import TITLE, render_human

    models = AssuranceArea.MODELS_ACCELERATION
    rows = (
        CheckResult("test.models.health", "Running models", models, DoctorVerdict.ATTENTION,
                    reason_code="service_models_not_serving", action="Wait, then rerun `daecore doctor`.",
                    details=("reranker degraded (gpu_provider_failed)",)),
        CheckResult("test.hardware.health", "Hardware setup", models, DoctorVerdict.PASS),
        CheckResult("test.tests.health", "Model test run", models, DoctorVerdict.NOT_APPLICABLE,
                    reason_code="memory_not_initialized"),
    )
    areas = tuple(
        AreaResult(area.value, DoctorVerdict.ATTENTION, rows) if area is models
        else AreaResult(area.value, DoctorVerdict.PASS,
                        (CheckResult(f"test.{index}.health", f"Proof {index}", area, DoctorVerdict.PASS),))
        for index, area in enumerate(AssuranceArea)
    )
    now = datetime(2026, 8, 14, tzinfo=UTC)
    result = DoctorResult(
        completed=True, verdict=DoctorVerdict.ATTENTION, evidence_persisted=True, areas=areas, duration_ms=1000,
        scan=ScanResult(scan_id="DS-test", completeness=ScanCompleteness.COMPLETE, baseline_digest="a" * 64,
                        seal_digest="b" * 64, providers=(), started_at=now, ended_at=now),
    )
    stream = _Tty()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 100)
    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream, **options)
    return [line.rstrip() for line in stream.getvalue().splitlines()]


def test_the_compact_view_lists_applicable_checks_and_verbose_adds_the_rest(monkeypatch) -> None:
    compact = _views(monkeypatch)
    assert "    ✓ Hardware setup" in compact and "    ✓ Proof 0" in compact
    assert not any("Model test run" in line for line in compact)
    # The problem's evidence sits under it, above its fix.
    problem = next(index for index, line in enumerate(compact) if "Running models:" in line)
    detail = compact.index("      reranker degraded (gpu_provider_failed)")
    fix = next(index for index, line in enumerate(compact) if line.lstrip().startswith("fix:"))
    assert problem < detail < fix
    assert any("Model test run" in line for line in _views(monkeypatch, verbose=True))


def test_setups_final_check_shows_only_problems(monkeypatch) -> None:
    rows = _views(monkeypatch, passing=False)
    assert any("Running models:" in line for line in rows)
    assert not any("Hardware setup" in line or "Proof 0" in line for line in rows)


@pytest.mark.parametrize("blocked", [False, True])
def test_missing_evidence_does_not_hide_an_incomplete_scan_or_blocker(blocked):
    from daecore import term
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import (
        CheckResult,
        DoctorResult,
        DoctorVerdict,
        ScanCompleteness,
        ScanResult,
    )
    from daecore.doctor.render import TITLE, render_human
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
    with term.lifecycle(TITLE, stream=output) as flow:
        render_human(result, flow=flow, stream=output)
    assert "could not run" in output.getvalue()
    assert "✗" in output.getvalue().splitlines()[-1]
    if blocked:
        assert "Restore access." in output.getvalue()


def test_doctor_check_data_is_escaped_before_styling(monkeypatch):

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


def test_a_verbose_check_says_when_it_ran_in_local_time(monkeypatch):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.render import check_lines
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    check = CheckResult('test', 'Test check', next(iter(AssuranceArea)), DoctorVerdict.FAILED,
                        message='failed', action='retry', observed_at='2026-10-22T02:52:00Z')
    rendered = '\n'.join(check_lines(check, width=100, verbose=True, stream=io.StringIO()))
    assert 'checked 21 Oct 21:52' in rendered


@pytest.mark.parametrize(('action', 'expected'), [
    ('Run `daecore update`.', '      fix: daecore update'),
    ('Retry `daecore doctor` after the active scan finishes.',
     '      fix: Retry `daecore doctor` after the active scan finishes.'),
])
def test_a_problem_ends_with_the_fix_line_under_its_text(action, expected):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import CheckResult, DoctorVerdict
    from daecore.doctor.render import check_lines

    check = CheckResult('test', 'Model test run', next(iter(AssuranceArea)), DoctorVerdict.FAILED,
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
