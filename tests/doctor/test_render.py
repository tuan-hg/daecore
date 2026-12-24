from __future__ import annotations

import io
import re
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.assurance.contracts import AssuranceArea
from daecore.doctor.closing import closing_words
from daecore.doctor.contracts import CheckResult, DoctorVerdict, ScanCompleteness
from daecore.doctor.progress import CheckProgress


class _Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_doctor_reports_its_checks_and_nothing_about_memory_content_or_files():
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    result = doctor_result()
    stream = io.StringIO()
    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream, verbose=True)
    text = stream.getvalue()
    # Citations belong to memory health and retained files to status.
    assert 'itation' not in text and 'Retained' not in text
    # JSON keeps when each check ran and its evidence digest.
    assert 'checked ' not in text and 'evidence' not in text
    assert {'citations', 'resources'}.isdisjoint(result.as_dict())


def _check(name: str, area: AssuranceArea = AssuranceArea.INDEX_RETRIEVAL) -> SimpleNamespace:
    return SimpleNamespace(health_id=name, area=area)


def _work(units: int) -> SimpleNamespace:
    return SimpleNamespace(work_units=units)


def test_each_part_of_a_run_has_its_own_name_and_the_checks_are_counted_as_they_end() -> None:
    seen = []
    progress = CheckProgress(io.StringIO())
    with term.observe_progress(seen.append):
        progress.reading()
        with progress.checks(2) as live:
            timer = live.begin(_check("stores"), _work(3 << 29))
            timer.update(1 << 29)
            timer.end()
            timer = live.begin(_check("hosts"), _work(3))
            timer.update(3)
            timer.end()
        progress.saving()
        progress.stop()

    def changed(values):
        return [value for index, value in enumerate(values) if index == 0 or value != values[index - 1]]

    assert changed([event.label for event in seen]) == [
        "Reading the installation", "Running the checks", "Making sure nothing changed", "Saving the results"]
    counted = [event for event in seen if event.label == "Running the checks"]
    assert {(event.total, event.tally) for event in counted} == {(2, "checks")}
    # A third of the first check's bytes move the bar, and only its end counts.
    assert changed([(event.done, round(event.reach, 2)) for event in counted]) == [
        (0, 0), (0, 0.33), (1, 1), (1, 2), (2, 2)]
    times = progress.times()
    assert set(times.spans) == {"stores", "hosts"} and list(times.phases) == ["reading", "comparing", "saving"]


def test_a_run_that_stops_during_its_checks_compares_nothing() -> None:
    progress = CheckProgress(io.StringIO())
    progress.reading()
    with pytest.raises(KeyboardInterrupt), progress.checks(2) as live:
        timer = live.begin(_check("stores"), _work(3))
        raise KeyboardInterrupt
    timer.update(1)
    timer.end()  # A check on another thread ends after the bar has gone.
    progress.stop()
    assert list(progress.times().phases) == ["reading"]


def test_the_row_is_never_empty_between_two_parts_of_a_run(monkeypatch) -> None:
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setenv("FORCE_COLOR", "1")
    stream = _Tty()
    progress = CheckProgress(stream)
    hidden, shown = "\x1b[?25l", "\x1b[?25h"  # The cursor is hidden for as long as a live row stands.
    with term.lifecycle("Checking Daecore", stream=stream, started=time.monotonic() - 60) as flow:
        progress.reading()
        with progress.checks(1) as live:
            live.begin(_check("stores"), _work(1)).end()
        progress.saving()
        assert (stream.getvalue().count(hidden), stream.getvalue().count(shown)) == (1, 0)
        progress.stop()
        assert stream.getvalue().count(shown) == 1
        flow.finish("complete")


def test_checks_running_at_once_fill_the_bar_together_and_name_their_areas() -> None:
    seen = []
    progress = CheckProgress(io.StringIO())
    with term.observe_progress(seen.append):
        with progress.checks(3) as live:
            first = live.begin(_check("a.health"), _work(4))
            second = live.begin(_check("b.health", AssuranceArea.MEMORY_LIFECYCLE), _work(2))
            third = live.begin(_check("c.health"), _work(1))
            first.update(2)
            second.update(1)
            # Half of two running checks is one check's share of the bar, and none has ended.
            assert (seen[-1].done, seen[-1].reach) == (0, 1.0)
            # An area with two running checks stands there once.
            assert seen[-1].place == f"{AssuranceArea.INDEX_RETRIEVAL.value} · {AssuranceArea.MEMORY_LIFECYCLE.value}"
            third.end()
            second.end()
            assert seen[-1].place == AssuranceArea.INDEX_RETRIEVAL.value
            first.end()
        progress.stop()

    spans = progress.times().spans
    # The second check ran entirely within the first.
    assert spans["a.health"][0] <= spans["b.health"][0] and spans["b.health"][1] <= spans["a.health"][1]


def test_renderer_reuses_semantic_area_and_child_hierarchy(monkeypatch) -> None:
    from daecore.doctor.contracts import (
        AreaResult,
        DoctorResult,
        ScanResult,
    )
    from daecore.doctor.progress import DoctorTimes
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
        render_human(result, flow=flow, stream=stream, times=DoctorTimes({"test.0.health": (10.0, 12.0)}))

    rendered = stream.getvalue()
    plain = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in rendered.splitlines()]
    assert plain[0] == "Checking Daecore"
    assert r'\x1b[' not in rendered, 'Doctor must preserve its own styling'
    assert '....' not in rendered and 'FAILED' not in rendered
    # A passing area is one row; its passing checks are listed only with --verbose.
    assert "    Models & hardware" in plain and not any("Proof 1" in line for line in plain)
    # The area's row carries its time; its problem sits indented beneath it.
    area = next(index for index, line in enumerate(plain) if 'Installation & settings' in line)
    assert plain[area] == "  ✗ Installation & settings · 2.0s — failed"
    assert plain[area + 1].startswith("      ✗ Installation and settings — The check returned results")
    assert plain[-1].startswith("✗ 1 check failed · 8 passed · not complete ·")


@pytest.mark.parametrize("ends, completeness, saved, words", [
    ("", ScanCompleteness.COMPLETE, True, ("All 27 checks passed", "")),
    ("n", ScanCompleteness.COMPLETE, True, ("All 26 checks passed", "1 not applicable")),
    ("fa", ScanCompleteness.COMPLETE, True, ("1 check failed", "25 passed · 1 needs attention")),
    ("aa", ScanCompleteness.COMPLETE, True, ("2 checks need attention", "25 passed")),
    ("uaa", ScanCompleteness.PARTIAL, True,
     ("1 check could not run", "24 passed · 2 need attention · not complete")),
    ("ff", ScanCompleteness.COMPLETE, False, ("2 checks failed", "25 passed · results not saved")),
    # The run is not finished, so passing checks alone never read as a success.
    ("", ScanCompleteness.INTERRUPTED, False, ("Stopped early", "27 passed · results not saved")),
    ("", ScanCompleteness.COMPLETE, False, ("Results not saved", "27 passed")),
])
def test_the_closing_words_start_with_what_decided_the_result(ends, completeness, saved, words) -> None:
    from dataclasses import replace

    from tests._helpers.doctor import doctor_result

    changes = {"f": {"verdict": DoctorVerdict.FAILED, "reason_code": "provider_missing"},
               "u": {"verdict": DoctorVerdict.FAILED, "reason_code": "provider_missing", "available": False},
               "a": {"verdict": DoctorVerdict.ATTENTION, "reason_code": "service_models_not_serving"},
               "n": {"verdict": DoctorVerdict.NOT_APPLICABLE, "reason_code": "memory_not_initialized"}}
    checks = [check for area in doctor_result().areas for check in area.checks]
    for index, end in enumerate(ends):
        checks[index] = replace(checks[index], **changes[end])
    result = doctor_result(checks=tuple(checks), completeness=completeness, evidence_persisted=saved)
    assert closing_words(result) == words


def _views(monkeypatch, **options):
    """One finished campaign rendered with ``options``: a passing, a not-applicable and a problem check."""
    from daecore.doctor.contracts import (
        AreaResult,
        DoctorResult,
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


def test_each_area_is_one_row_with_only_its_problems_beneath_and_verbose_lists_every_check(monkeypatch) -> None:
    """Doctor shows each area as one row and only the checks with a problem beneath it, written as every screen
    writes a problem row; `--verbose` lists every check, passing and not applicable."""
    compact = _views(monkeypatch)
    assert not any(name in line for line in compact for name in ("Hardware setup", "Proof 0", "Model test run"))
    assert sum(line[4:5] not in {"", " "} for line in compact if line.startswith("  ")) == 9
    # The problem's evidence sits under it, above its fix.
    problem = next(index for index, line in enumerate(compact)
                   if line.startswith("      ▲ Running models — One or more models"))
    detail = compact.index("        reranker degraded (gpu_provider_failed)")
    fix = next(index for index, line in enumerate(compact) if line.lstrip().startswith("fix:"))
    assert problem < detail < fix
    verbose = _views(monkeypatch, verbose=True)
    assert "      ✓ Hardware setup" in verbose and "      ✓ Proof 0" in verbose
    assert any("Model test run" in line for line in verbose)


def test_a_check_inside_another_command_shows_only_the_areas_with_something_beneath(monkeypatch) -> None:
    """Setup's final check leaves out an area that passed with nothing beneath it, because setup's verdict says
    the checks passed. An area with a problem, and a passing area whose check carries a note, still show."""
    from dataclasses import replace

    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    checks = [check for area in doctor_result().areas for check in area.checks]
    failing = checks[0]
    noted = next(check for check in checks if check.area is not failing.area)
    changed = {failing.check_id: replace(failing, verdict=DoctorVerdict.FAILED, reason_code="provider_missing"),
               noted.check_id: replace(noted, reason_code="workspace_folders_unlisted",
                                       counts={"unlisted_folders": 1})}
    result = doctor_result(checks=tuple(changed.get(check.check_id, check) for check in checks))
    names = {area.name: area for area in result.areas}
    stream = _Tty()
    monkeypatch.setenv("NO_COLOR", "1")
    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream, only_problems=True)
    lines = stream.getvalue().splitlines()
    shown = [name for line in lines if line.startswith("  ") and line[4:5] not in {"", " "}
             for name in names if line.lstrip("✗▲ ").split(" — ")[0].split(" · ")[0] == name]
    assert shown == [area.name for area in result.areas if any(check.check_id in changed for check in area.checks)]
    assert len(shown) == 2
    assert any("1 folder Daecore cannot list" in line for line in lines)


@pytest.mark.parametrize("blocked", [False, True])
def test_missing_evidence_does_not_hide_an_incomplete_scan_or_blocker(monkeypatch, blocked):
    from daecore.doctor.contracts import (
        DoctorResult,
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
    monkeypatch.setenv("NO_COLOR", "1")
    with term.lifecycle(TITLE, stream=output) as flow:
        render_human(result, flow=flow, stream=output)
    assert "could not run" in output.getvalue()
    assert "✗" in output.getvalue().splitlines()[-1]
    if blocked:
        # What stopped Doctor is one problem row with its reason and fix, not a panel of internal fields.
        shown = output.getvalue()
        assert "✗ Doctor could not save this run's results." in shown
        assert "fix: Restore access." in shown and "storage" not in shown


@pytest.mark.parametrize("reason,changed,cause", [
    ("subject_identity_changed", ("configuration",),
     "Daecore's settings file (daecore.toml) changed while Doctor was reading it."),
    ("subject_identity_changed", ("host.integrations.health",),
     "What the Agent app setup check reads changed while Doctor was reading it."),
    ("subject_identity_changed", ("configuration", "assurance_record"),
     "Daecore's settings file (daecore.toml) and Daecore's health records changed while Doctor was reading them."),
    ("subject_identity_changed", (), "Something Doctor was reading changed while it ran."),
    ("subject_identity_unverified", (), "Doctor could not recheck what it had read"),
])
def test_an_unfinished_run_explains_itself_once(monkeypatch, reason, changed, cause) -> None:
    """Every check shares one cause, so it is said once, with what moved and what to do next."""
    from dataclasses import replace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.contracts import CheckResult, DoctorVerdict, ScanCompleteness
    from daecore.doctor.findings import action_for_reason
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    checks = tuple(CheckResult(health.health_id, health.public_name, health.area, DoctorVerdict.FAILED,
                               reason_code=reason, action=action_for_reason(reason), available=False)
                   for health in build_builtin_catalog().ordered_health_contracts)
    result = doctor_result(checks=checks, completeness=ScanCompleteness.INVALIDATED, evidence_persisted=False)
    result = replace(result, scan=replace(result.scan, changed=changed))
    stream = _Tty()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("daecore.term.term_width", lambda _stream=None: 100)
    with term.lifecycle(TITLE, stream=stream) as flow:
        render_human(result, flow=flow, stream=stream)

    lines = [line.rstrip() for line in stream.getvalue().splitlines() if line.strip()]
    text = " ".join(" ".join(lines).split())
    assert 0 <= text.find("Doctor could not finish") < text.find(cause)
    assert "Nothing was found wrong." in text
    assert f"fix: {action_for_reason(reason)}" in text and "daecore doctor" in action_for_reason(reason)
    # No check or area repeats the cause, and none shows the time of work that was thrown away.
    assert not any(check.name in text for check in checks if check.name not in cause)
    assert "could not run" not in text and "seal" not in text and "invalidated" not in text
    assert lines[-1].startswith("✗ Not finished · no results kept")


def test_doctor_check_data_is_escaped_before_styling(monkeypatch):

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


@pytest.mark.parametrize(('verbose', 'row'), [
    (True, '      x Test check - 2.5s -- it failed'), (False, '      x Test check -- it failed')])
def test_a_check_shows_how_long_it_took_only_on_a_full_page(verbose, row):
    from daecore.doctor.render import check_lines

    check = CheckResult('test', 'Test check', next(iter(AssuranceArea)), DoctorVerdict.FAILED,
                        message='it failed', action='retry', observed_at='2026-10-22T02:52:00Z')
    lines = check_lines(check, width=100, verbose=verbose, stream=io.StringIO(), seconds=2.5)
    assert lines == [row, '        fix: retry']


@pytest.mark.parametrize(('action', 'expected'), [
    ('Run `daecore update`.', '        fix: daecore update'),
    ('Retry `daecore doctor` after the active scan finishes.',
     '        fix: Retry `daecore doctor` after the active scan finishes.'),
])
def test_a_problem_ends_with_the_fix_line_under_its_text(action, expected):
    from daecore.doctor.render import check_lines

    check = CheckResult('test', 'Model test run', next(iter(AssuranceArea)), DoctorVerdict.FAILED,
                        message='A required model is missing or incomplete.', action=action)
    lines = check_lines(check, width=100, verbose=False, stream=io.StringIO())
    assert lines[0].startswith('      ') and lines[-1] == expected


@pytest.mark.parametrize('reason', [
    'background_state_invalid', 'background_state_unavailable', 'configuration_authority_oversized',
    'decoder_level_below', 'decoder_level_unverified',
    'event_schema_probe_crashed', 'host_integration_not_installed', 'host_model_evidence_unavailable',
    'invalid_intent', 'live_updates_state_invalid',
    'model_policy_invalid', 'required_capability_disabled', 'storage_authority_invalid',
    'storage_authority_unreadable', 'storage_external_block', 'storage_probe_crashed', 'storage_probe_degraded',
])
def test_every_problem_doctor_reports_names_what_to_do(reason):
    """The fix line is also the action agents read, so a problem never leaves them without one."""
    from daecore.doctor.findings import action_for_reason

    assert '`daecore ' in action_for_reason(reason)


@pytest.mark.parametrize('reason', [
    'acceleration_declined', 'acceleration_hardware_unavailable', 'continuity_shadow_pending',
    'decoder_level_unmanaged', 'host_model_evidence_unused', 'memory_not_initialized',
    'operator_disabled', 'operator_interrupted', 'recovery_not_yet_applicable', 'storage_not_initialized',
])
def test_a_choice_or_a_normal_state_names_no_fix(reason):
    """These report a choice, a state before setup or a developer install, which no command changes."""
    from daecore.doctor.findings import action_for_reason, message_for_reason

    assert action_for_reason(reason) is None
    assert message_for_reason(reason) != reason.replace('_', ' ').capitalize() + '.'


def test_a_passing_search_check_names_the_keyword_test_it_could_not_run():
    from daecore.doctor.render import check_lines

    check = CheckResult('search', 'Search index', next(iter(AssuranceArea)), DoctorVerdict.PASS,
                        reason_code='retrieval_generation_verified', counts={'keyword_probe_skipped': 1})
    assert 'keyword test skipped' in '\n'.join(check_lines(check, width=100, verbose=False, stream=io.StringIO()))


def test_a_problem_detail_shows_how_much_the_check_scanned():
    from daecore.doctor.render import check_lines

    check = CheckResult('observability.event-schema.health', 'Event records', next(iter(AssuranceArea)),
                        DoctorVerdict.ATTENTION, reason_code='event_schema_drift',
                        counts={'issues': 2}, measures={'records_checked': 1234})
    lines = check_lines(check, width=100, verbose=False, stream=io.StringIO())
    assert '        2 format problems · 1,234 events checked' in lines
    assert check.as_dict()['measures'] == {'records_checked': 1234}
