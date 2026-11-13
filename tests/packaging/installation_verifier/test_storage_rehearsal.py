"""Reject missing proof at each new installed retirement boundary."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import profiles, runner
from installation_verifier import storage_rehearsal as rehearsal


@pytest.mark.parametrize('defect', [None, 'pin', 'refusal', 'exit', 'bytes', 'disclosure', 'retirement', 'state', 'readback', 'selector'])
def test_retirement_receipt_requires_every_observation(tmp_path, monkeypatch, defect):
    home = tmp_path / 'home'
    root = home / 'runtime' / 'old'
    root.mkdir(parents=True)
    unsupported = home / 'recovery' / 'checkpoints' / 'unsupported-rehearsal'
    held = SimpleNamespace(
        predecessor=root / 'Scripts' / 'python.exe', identity=[1, 2],
        process=SimpleNamespace(poll=lambda: None), released=False,
        samples=SimpleNamespace(close=lambda: {'samples': 1}),
    )
    held.release = lambda: setattr(held, 'released', True)
    rows = []
    resources = {'disk': {'state': 'available'}, 'artifacts': {'state': 'available', 'items': [{
        'path': str(unsupported), 'compatibility': 'unsupported', 'cleanup': 'protected', 'blockers': ['format'],
    }]}}
    if defect == 'disclosure':
        resources['artifacts']['items'][0]['compatibility'] = 'supported'

    def run(*args, **kwargs):
        output, code = 'unsupported format', 0
        if args[:2] == ('memory', 'restore'):
            output = json.dumps({'ok': False, 'detail': (
                "this version cannot read the backup's format" if defect != 'refusal' else 'permission denied'
            )})
            code = 3 if defect == 'exit' else 1
        return runner.Outcome(('daecore', *args), code, output, '', 1, kwargs.get('accept', (0,)))

    drive = SimpleNamespace(
        box=SimpleNamespace(root=tmp_path, home=home), run=run,
        active_runtime_python=lambda: None if defect == 'selector' and held.released else Path('candidate'),
        record=lambda name, **kwargs: rows.append((name, kwargs)),
    )

    def probe(_drive, operation, **kwargs):
        if operation == 'gate':
            return {'exclusive': held.released or defect == 'pin'}
        if operation == 'unsupported':
            return {'path': str(unsupported), 'digest': 'a' * 64}
        if operation == 'checkpoint':
            return {'digest': ('b' if defect == 'bytes' else 'a') * 64}
        if operation == 'retirement':
            if held.released and defect != 'retirement':
                if root.exists():
                    root.rmdir()
                return {'physically_absent': True, 'locations': []}
            return {'physically_absent': False, 'locations': [str(root)]}
        pytest.fail(f'unexpected probe {operation}')

    monkeypatch.setattr(rehearsal, '_probe', probe)
    monkeypatch.setattr(rehearsal, '_restart_due', lambda _drive: resources)
    reads = []

    def read_memory(*_args, **_kwargs):
        reads.append(True)
        return run('search'), not (defect == 'readback' and len(reads) > 1), {}

    def exercise():
        return rehearsal.exercise(
            drive, held, read_memory=read_memory,
            read_state=lambda *_args, **_kwargs: (run('probe'), {'records': 1}),
            state_problems=lambda *_args, **_kwargs: ['memory lost'] if defect == 'state' else [],
            state_evidence=lambda state: state,
        )

    if defect:
        with pytest.raises(rehearsal.RehearsalError):
            exercise()
        assert rows == [], 'partial proof must never publish the required passed step'
    else:
        assert exercise()
        assert rows[0][0] == 'candidate_storage_retirement'
        assert rows[0][0] in profiles.resolve(profiles.UPDATE).scenarios
        assert rows[0][1]['status'] == 'passed'


def test_failed_installed_probe_retains_diagnostics(monkeypatch):
    failures = []
    drive = SimpleNamespace(
        box=SimpleNamespace(root=Path('root'), home=Path('root/home')),
        probe_python=lambda *_args, **_kwargs: runner.Outcome(('python',), 1, '{}', 'failure', 1),
        active_runtime_python=lambda: Path('candidate'), retain_for_diagnosis=failures.append,
    )
    with pytest.raises(rehearsal.RehearsalError, match='installed storage probe failed'):
        rehearsal._probe(drive, 'retirement')
    assert len(failures) == 1


def test_missing_candidate_selector_cannot_fall_back_to_seed():
    drive = SimpleNamespace(
        active_runtime_python=lambda: None,
        probe_python=lambda *_args, **_kwargs: pytest.fail('must not launch the seed interpreter'),
    )
    with pytest.raises(rehearsal.RehearsalError, match='selector is unavailable'):
        rehearsal._probe(drive, 'checkpoint')
