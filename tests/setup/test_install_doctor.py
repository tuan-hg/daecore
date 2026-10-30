"""Installation's final proof follows the activated interpreter and frozen config."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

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
    assert calls[0][1:6] == ['-I', '-X', 'utf8', '-m', 'daecore.setup.bootstrap.doctor']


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


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('change', ['none', 'authority', 'runtime', 'admission-resume'])
def test_in_process_proof_revalidates_the_same_identity(switched, monkeypatch, managed, change):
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
    result = doctor.verify(config)
    assert result.status == ('ok' if change == 'none' else 'failed')
    if change != 'none':
        assert 'changed during verification' in result.note
