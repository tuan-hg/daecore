"""The public Doctor result, health exits and compact checklist."""
from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace

import pytest

from daecore import time_utils
from daecore.cli.commands.doctor import cmd_doctor
from daecore.doctor.contracts import DOCTOR_TIMES, DoctorVerdict, ScanCompleteness
from tests._helpers.doctor import doctor_result


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    """These results come from a set-up installation; zero-state has its own test."""
    monkeypatch.setattr('daecore.status.snapshot.setup_absent', lambda: False)


@pytest.mark.parametrize('verdict,code', [(DoctorVerdict.PASS, 0), (DoctorVerdict.ATTENTION, 0),
                                        (DoctorVerdict.FAILED, 1), (DoctorVerdict.NOT_APPLICABLE, 0)])
def test_full_result_keeps_health_separate_from_completion(monkeypatch, capsys, verdict, code):
    result = doctor_result(verdict)
    calls = []
    monkeypatch.setattr('daecore.doctor.session.run_doctor',
                        lambda **kw: calls.append(kw) or result)
    assert cmd_doctor(Namespace(json=True)) == code
    payload = json.loads(capsys.readouterr().out)
    # The result as the run returned it, its times shown in the machine's calendar.
    assert payload == time_utils.shown_times(result.as_dict(), DOCTOR_TIMES, time_utils.calendar())
    assert payload['schema_version'] == 11
    assert 'tier' not in payload
    assert payload['completed'] and payload['evidence_persisted']
    assert len(payload['areas']) == 9
    assert len(payload['scan']['providers']) == 27
    assert calls == [{'config_override': None, 'progress_factory': None}]


def test_the_json_result_shows_its_times_in_local_time(monkeypatch, capsys):
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    at = '2026-10-22T02:52:00Z'
    result = replace(doctor_result(DoctorVerdict.PASS), diagnostics={
        'findings': [{'updated_at': at}], 'repairs': [{'updated_at': at}],
        'breaches': [{'opened_at': at, 'updated_at': at}]})
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **kw: result)
    cmd_doctor(Namespace(json=True))
    payload = json.loads(capsys.readouterr().out)
    assert result.as_dict()['scan']['started_at'] == '2026-10-11T00:00:00Z'
    assert {payload['scan']['started_at'], payload['scan']['ended_at'],
            payload['areas'][0]['checks'][0]['observed_at']} == {'2026-10-10T19:00:00-05:00'}
    diagnostics = payload['diagnostics']
    assert {diagnostics['findings'][0]['updated_at'], diagnostics['repairs'][0]['updated_at'],
            *diagnostics['breaches'][0].values()} == {'2026-10-21T21:52:00-05:00'}


@pytest.mark.parametrize('completeness,reason,code', [
    (ScanCompleteness.PARTIAL, 'store_locked', 1),
    (ScanCompleteness.INTERRUPTED, 'operator_interrupted', 130),
    (ScanCompleteness.INTERRUPTED, 'proof_persistence_failed', 1),
])
def test_unsealed_result_never_exits_success(monkeypatch, capsys, completeness, reason, code):
    result = doctor_result(completeness=completeness, evidence_persisted=False,
                           blocker={'reason_code': reason, 'owner': 'storage', 'action': None})
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **kw: result)
    assert cmd_doctor(Namespace(json=True)) == code
    payload = json.loads(capsys.readouterr().out)
    assert payload['evidence_persisted'] is False
    assert payload['scan']['seal_digest'] is None
    assert payload['blocker']['reason_code'] == reason


def test_compact_checklist_and_verbose_use_the_same_complete_result(monkeypatch, capsys):
    result = doctor_result()
    checks = tuple(check for area in result.areas for check in area.checks)
    checks = (replace(checks[0], verdict=DoctorVerdict.FAILED, available=False,
                       reason_code='provider_timed_out'), *checks[1:])
    result = doctor_result(checks=checks, completeness=ScanCompleteness.PARTIAL)
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **kw: result)
    assert cmd_doctor(Namespace(json=False, verbose=False)) == 1
    compact = capsys.readouterr().out
    assert 'Checking Daecore' in compact
    assert 'could not run' in compact
    assert '▲ 1 check could not run · 26 passed · not complete' in compact
    assert 'check failed' not in compact and 'PASS' not in compact and '....' not in compact
    assert 'checked ' not in compact
    assert '0.0s' in compact
    assert cmd_doctor(Namespace(json=False, verbose=True)) == 1
    verbose = capsys.readouterr().out
    # Verbose says when each check ran; the evidence digest stays in JSON.
    assert 'checked ' in verbose and 'evidence ' not in verbose
    for check in checks:
        assert check.name in verbose
