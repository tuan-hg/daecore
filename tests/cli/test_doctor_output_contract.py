"""The public Doctor result, health exits and compact checklist."""
from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace

import pytest

from daecore.cli.commands.doctor import cmd_doctor
from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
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
    assert payload == result.as_dict()
    assert payload['schema_version'] == 6
    assert 'tier' not in payload
    assert payload['completed'] and payload['evidence_persisted']
    assert len(payload['areas']) == 9
    assert len(payload['scan']['providers']) == 13
    assert calls == [{'config_override': None, 'progress_factory': None}]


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
    assert '12 passed' in compact and '1 could not run' in compact
    assert '1 failed' not in compact and 'PASS' not in compact and '....' not in compact
    assert 'observed 2026' not in compact
    assert '0.0s' in compact
    assert cmd_doctor(Namespace(json=False, verbose=True)) == 1
    verbose = capsys.readouterr().out
    assert 'observed 2026-10-11' in verbose
    for check in checks:
        assert check.name in verbose
