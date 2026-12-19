"""Installation's final proof follows the activated interpreter and frozen config."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from daecore.assurance.access import AssuranceAuthorityError, AuthorityState
from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
from daecore.setup.bootstrap import doctor
from daecore.setup.bootstrap.types import RuntimeConfigPlan, StepResult
from tests._helpers.doctor import doctor_result


@pytest.fixture
def switched(tmp_path, monkeypatch):
    from daecore.config import (
        authority_config_path,
        load_daemon_config,
        packaged_authority_template_bytes,
    )
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(doctor, 'await_health_record', lambda _config: None)
    target = tmp_path / 'active'
    selection = SimpleNamespace(require_target=lambda: target)
    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime', lambda _: selection)
    with operation_scope('daecore.cli.install', initiator=Initiator.CLI):
        path = authority_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = packaged_authority_template_bytes()
        path.write_bytes(payload)
        config = RuntimeConfigPlan(config=load_daemon_config(), source_path=path.resolve(),
                                   source_exists=True, source_hash=hashlib.sha256(payload).hexdigest())
        yield config, target


@pytest.mark.parametrize('fault', ['none', 'malformed', 'disagreement', 'stale', 'interrupted'])
def test_active_interpreter_receipt_and_staleness_are_enforced(switched, monkeypatch, fault):
    config, target = switched
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        result = asdict(StepResult('doctor', 'ok', 0, 'All checks completed'))
        if fault == 'disagreement':
            result['status'] = 'failed'
        if fault == 'stale':
            config.source_path.write_bytes(config.source_path.read_bytes() + b'\n# concurrent edit\n')
        return SimpleNamespace(returncode=130 if fault == 'interrupted' else 0, stderr='',
                               stdout='{}' if fault == 'malformed' else json.dumps({'step': result, 'text': 'Proof'}))
    monkeypatch.setattr('daecore.subprocesses.run_captured', run)
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **_: pytest.fail('must not inspect the old interpreter'))
    if fault == 'interrupted':
        with pytest.raises(KeyboardInterrupt):
            doctor.verify(config)
    else:
        result = doctor.verify(config)
        assert result.status == ('ok' if fault == 'none' else 'failed')
    assert len(calls) == 1
    assert str(target) in calls[0][0]
    assert calls[0][1:7] == ['-I', '-X', 'utf8', '-m', 'daecore.entry', 'doctor']



def test_an_interrupted_verification_exits_with_the_status_setup_reads_as_an_interrupt(monkeypatch):
    from daecore import entry
    from daecore.relay_support import environment

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(doctor.argparse, 'ArgumentParser', interrupted)
    assert entry.main(['doctor', '--authority', '0' * 64, '--runtime', 'runtime']) == 130
    monkeypatch.setattr(environment, 'capture_handoffs', interrupted)
    assert entry.main(['doctor']) == 130, 'an interruption while the entry starts counts too'

@pytest.mark.parametrize('persisted', [False, True])
def test_in_process_diagnostics_record_the_actual_exit_status(switched, monkeypatch, persisted):
    config, _target = switched
    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime', lambda _: SimpleNamespace(require_target=lambda: None))
    monkeypatch.setattr('daecore.doctor.session.run_doctor',
                        lambda **_: replace(doctor_result(), evidence_persisted=persisted))
    result = doctor.verify(config)
    assert result.status == ('ok' if persisted else 'failed') and result.rc == int(not persisted)
    events = [json.loads(line) for line in (config.source_path.parent / 'daemon_events.jsonl').read_text().splitlines()]
    completed = [event for event in events if event['kind'] == 'operation.completed'
                 and event['operation_type'] == 'daecore.cli.doctor']
    assert len(completed) == 1 and completed[0]['exit_code'] == result.rc


@pytest.mark.parametrize('changed, second, expected', [
    (('storage.integrity-signals.health',), 'healthy', 'ok'),
    (('project_stores',), 'healthy', 'ok'),
    (('background.live-updates.health',), 'healthy', 'ok'),
    (('background.tasks.health',), 'healthy', 'ok'),
    (('storage.integrity-signals.health',), 'changed_again', 'failed'),
    (('storage.integrity-signals.health',), 'changed_twice', 'ok'),
    (('storage.integrity-signals.health',), 'unhealthy', 'failed'),
    (('configuration', 'project_stores'), None, 'failed'),
    (('background.live-updates.health', 'assurance_record'), None, 'failed'),
    (('unrecognized.health',), None, 'failed'),
    ((), None, 'failed'),
])
def test_setup_rechecks_changing_observations(switched, monkeypatch, changed, second, expected):
    config, _target = switched
    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime',
                        lambda _: SimpleNamespace(require_target=lambda: None))
    monkeypatch.setattr(doctor.time, 'sleep', lambda _seconds: None)
    voided = doctor_result(completeness=ScanCompleteness.INVALIDATED, evidence_persisted=False)
    voided = replace(voided, scan=replace(voided.scan, changed=changed))
    scans = [voided]
    if second == 'changed_again':
        scans.extend([voided] * doctor.DOCTOR_INVALIDATION_RETRIES)
    elif second == 'changed_twice':
        scans.extend([voided, voided, doctor_result()])
    elif second is not None:
        scans.append({
            'healthy': doctor_result(),
            'unhealthy': doctor_result(DoctorVerdict.FAILED),
        }[second])
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **_: scans.pop(0))

    assert doctor.verify(config).status == expected
    assert not scans


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('change', ['none', 'authority', 'runtime', 'admission-resume'])
def test_in_process_proof_revalidates_the_same_identity(switched, monkeypatch, capsys, managed, change):
    import sys
    from pathlib import Path

    config, other = switched
    selected = [Path(sys.prefix) if managed else None]
    monkeypatch.setattr('daecore.relay_support.runtime_selection.select_runtime',
                        lambda _: SimpleNamespace(require_target=lambda: selected[0]))
    monkeypatch.setattr('daecore.subprocesses.run_captured', lambda *a, **kw: pytest.fail('same interpreter'))
    if change == 'admission-resume':
        from contextlib import contextmanager

        from daecore.operations.runtime import yield_operation_admission

        @contextmanager
        def change_before_resume():
            with yield_operation_admission():
                yield
                config.source_path.write_bytes(config.source_path.read_bytes() + b'\n# changed before admission resumes\n')
        monkeypatch.setattr('daecore.operations.runtime.yield_operation_admission', change_before_resume)
    def inspect(**kwargs):
        if change == 'authority':
            config.source_path.write_bytes(config.source_path.read_bytes() + b'\n# concurrent edit\n')
        elif change == 'runtime':
            selected[0] = other
        return doctor_result()
    monkeypatch.setattr('daecore.doctor.session.run_doctor', inspect)
    monkeypatch.setenv('NO_COLOR', '1')
    result = doctor.verify(config)
    assert result.status == ('ok' if change == 'none' else 'failed')
    if change != 'none':
        # Doctor's rows show no problem, so the final check's own row says why it gave no result.
        assert result.note == 'the runtime or settings changed while the check ran'
        assert 'Full diagnostics — the runtime or settings changed while the check ran' in capsys.readouterr().out


def _authority_attempts(monkeypatch, states):
    """Each open raises the next state; ``None`` opens. Returns the attempts made."""
    remaining = iter(states)
    made = []

    @contextmanager
    def attempt(*, config_override):
        state = next(remaining)
        made.append(state)
        if state is not None:
            raise AssuranceAuthorityError(state, 'not yet')
        yield

    monkeypatch.setattr('daecore.assurance_runtime.authority.open_assurance_authority', attempt)
    monkeypatch.setattr(doctor.time, 'sleep', lambda _seconds: None)
    return made


def test_setup_waits_for_the_record_a_new_daemon_is_creating(monkeypatch):
    states = [AuthorityState.ABSENT, AuthorityState.ABSENT, AuthorityState.UNAVAILABLE, None]
    made = _authority_attempts(monkeypatch, states)
    doctor.await_health_record(object())
    assert made == states


def test_a_locked_record_is_left_for_doctor_at_once(monkeypatch):
    made = _authority_attempts(monkeypatch, [AuthorityState.LOCKED])
    doctor.await_health_record(object())
    assert made == [AuthorityState.LOCKED]


def test_a_record_that_never_appears_is_left_for_doctor(monkeypatch):
    made = _authority_attempts(monkeypatch, [AuthorityState.ABSENT] * 3)
    clock = iter([0.0, 1.0, doctor.HEALTH_RECORD_WAIT_SECONDS])
    monkeypatch.setattr(doctor.time, 'monotonic', lambda: next(clock))
    doctor.await_health_record(object())
    assert made == [AuthorityState.ABSENT] * 2
