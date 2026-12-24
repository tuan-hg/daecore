"""Setup's final check waits while its model test is only refused for now, as the model step does."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.assurance.providers import ObservationUnavailable
from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
from daecore.operations.runtime import yield_operation_admission
from daecore.setup.bootstrap import doctor
from tests._helpers.doctor import doctor_result
from tests.doctor.test_campaign import _runner
from tests.setup.test_install_doctor import switched as switched

_MISSING = dict(verdict=DoctorVerdict.FAILED, available=False, evidence_digest=None, observed_at=None)
_ENDS = {
    'refused': _MISSING | dict(reason_code='model_probe_unavailable'),
    'crashed': _MISSING | dict(reason_code='provider_crashed'),
    'broken': dict(verdict=DoctorVerdict.FAILED, reason_code='model_functional_probe_failed'),
    'degraded': dict(verdict=DoctorVerdict.ATTENTION, reason_code='service_models_not_serving'),
}


def _scan(**ends):
    """Doctor's result with these checks ended as named, and every other check passed."""
    ids = {'model_test': 'models.inference.health', 'hardware': 'models.acceleration.health',
           'running_models': 'background.models.health', 'storage': 'storage.integrity-signals.health'}
    changed = {ids[name]: _ENDS[end] for name, end in ends.items()}
    healthy = [check for area in doctor_result().areas for check in area.checks]
    assert changed.keys() <= {check.check_id for check in healthy}
    checks = tuple(replace(check, **changed.get(check.check_id, {})) for check in healthy)
    complete = all(check.available for check in checks)
    return doctor_result(checks=checks, completeness=ScanCompleteness.COMPLETE if complete else ScanCompleteness.PARTIAL)


# A PC short of memory: the running service was refused too, which alone only asks for attention.
SHORT, HEALTHY = _scan(model_test='refused', running_models='degraded'), _scan()


@pytest.fixture
def setup(switched, monkeypatch):
    """A setup whose full checks end as prepared in ``scans``; ``waits`` counts its waits for the model test."""
    config, _target = switched
    state = SimpleNamespace(config=config, scans=[], waits=0)

    def wait(_config):
        state.waits += 1

    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime',
                        lambda _: SimpleNamespace(require_target=lambda: None))
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **_: state.scans.pop(0))
    monkeypatch.setattr('daecore.assurance_runtime.model_wait.wait_until_models_run', wait)
    return state


@pytest.mark.parametrize('scans, status, waits', [
    pytest.param([SHORT, HEALTHY], 'ok', 1, id='memory-came-back'),
    pytest.param([SHORT, SHORT], 'failed', 1, id='memory-stayed-short'),
    pytest.param([_scan(model_test='refused', hardware='refused'), HEALTHY], 'ok', 1, id='the-hardware-check-was-refused-too'),
    pytest.param([SHORT, _scan(model_test='broken')], 'failed', 1, id='then-a-model-failed'),
    pytest.param([_scan(model_test='broken')], 'failed', 0, id='a-broken-model-is-told-at-once'),
    pytest.param([_scan(model_test='refused', storage='crashed')], 'failed', 0, id='another-check-could-not-run'),
    pytest.param([replace(SHORT, evidence_persisted=False)], 'failed', 0, id='a-check-that-does-not-count'),
])
def test_setup_checks_once_more_when_only_a_model_test_was_refused_for_now(setup, scans, status, waits):
    setup.scans = list(scans)

    assert doctor.verify(setup.config).status == status
    assert (setup.waits, setup.scans) == (waits, [])


def test_setup_knows_a_refused_model_test_as_doctor_itself_reports_it(setup):
    refused = ObservationUnavailable('model_probe_unavailable', details=('reranker: Available memory is too low.',))
    runner, _catalog, _calls = _runner(errors={'models.inference.provider': refused})
    setup.scans = [runner.run(), HEALTHY]

    assert doctor.verify(setup.config).status == 'ok'
    assert (setup.waits, setup.scans) == (1, [])


def test_setup_says_why_it_waits_and_shows_only_the_last_check(setup, capsys):
    setup.scans = [SHORT, SHORT]

    doctor.verify(setup.config)
    shown = capsys.readouterr().out
    assert shown.count('Waiting to test the models again') == 1
    assert shown.count('The model test could not finish') == 1


def test_a_runtime_that_checks_itself_for_setup_waits_too(setup, monkeypatch, capsys):
    runtime = Path(sys.prefix)
    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime',
                        lambda _: SimpleNamespace(require_target=lambda: runtime))
    setup.scans = [SHORT, HEALTHY]

    with yield_operation_admission():
        assert doctor.report(['--authority', setup.config.source_hash, '--runtime', str(runtime)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer['step']['status'], setup.waits, setup.scans) == ('ok', 1, [])
    assert 'Waiting to test the models again' in answer['text'], 'setup shows why the check took longer'
