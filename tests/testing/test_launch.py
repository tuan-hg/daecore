"""Test controls require a live, explicit launch, including in fresh children."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from daecore.testing.launch import TEST_LAUNCH_ENV, activate, admitted
from tests._helpers.processes import PROCESS_START


def test_launcher_requires_a_command(capsys):
    from daecore.testing.launch import main

    assert main([]) == 2
    out, err = capsys.readouterr()
    assert out == ''
    assert 'No test command supplied' in err
    assert 'python -m daecore.testing.launch' in err


def run_child(program, *, environment=None, launcher=False):
    env = dict(os.environ)
    env.pop(TEST_LAUNCH_ENV, None)
    env.update(environment or {})
    command = [sys.executable, '-c', PROCESS_START + program]
    if launcher:
        command = [sys.executable, '-m', 'daecore.testing.launch', '--', *command]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize('weak', ['1', 'true', '', 'invalid'])
def test_ordinary_process_ignores_test_controls(weak):
    result = run_child('''
from daecore.security.key_material import development_key_enabled
from daecore.testing.crashpoints import armed_crashpoint, crashpoint
assert not development_key_enabled()
assert armed_crashpoint() is None
crashpoint('selected')
print('ordinary')
''', environment={'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': weak, 'DAECORE_CRASHPOINT': 'drill:selected'})
    assert (result.returncode, result.stdout, result.stderr) == (0, 'ordinary\n', '')


def test_explicit_launcher_provisions_test_key():
    before = dict(os.environ)
    result = run_child('''
from daecore.security import key_material
from daecore.security.key_material import _bootstrap
_bootstrap.provisioning_order = tuple
master = key_material.bootstrap_master()
assert master.provider is key_material.ProviderId.MACHINE_DERIVED
assert len(master.key) == 32
assert not key_material.provider_record_path().exists()
print('provisioned')
''', environment={'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1'}, launcher=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'provisioned\n'
    assert dict(os.environ) == before


def test_explicit_launcher_arms_crashpoint():
    result = run_child('''
from daecore.testing.crashpoints import crashpoint
try:
    crashpoint('selected')
finally:
    print('cleanup', flush=True)
''', environment={'DAECORE_CRASHPOINT': 'drill:selected'}, launcher=True)
    assert (result.returncode, result.stdout, result.stderr) == (97, '', '')


def test_lease_admits_children_until_release(tmp_path, monkeypatch):
    with activate(tmp_path) as proof:
        monkeypatch.setenv(TEST_LAUNCH_ENV, proof[TEST_LAUNCH_ENV])
        assert admitted()
        result = run_child('''
import subprocess, sys
from daecore.testing.launch import admitted
assert admitted()
raise SystemExit(subprocess.run([sys.executable, '-c',
    'from daecore.testing.launch import admitted; assert admitted()']).returncode)
''', environment=proof)
        assert (result.returncode, result.stdout, result.stderr) == (0, '', '')
    assert not admitted()
    result = run_child('from daecore.testing.launch import admitted; assert not admitted()', environment=proof)
    assert (result.returncode, result.stdout, result.stderr) == (0, '', '')


@pytest.mark.parametrize('raw', [
    '1', '{}', '[]', 'null', '{', '{"path": false, "pid": 1, "start": "x"}',
    pytest.param('[' * 16000 + '0' + ']' * 16000, id='deep-json'),
])
def test_malformed_proof_is_silent(raw, monkeypatch, capsys):
    monkeypatch.setenv(TEST_LAUNCH_ENV, raw)
    assert not admitted()
    assert capsys.readouterr() == ('', '')


def test_wrong_owner_and_unlocked_proof_are_inert(tmp_path, monkeypatch):
    with activate(tmp_path) as environment:
        proof = json.loads(environment[TEST_LAUNCH_ENV])
        for change in ({'start': 'different'}, {'pid': -1}, {'path': str(tmp_path / 'absent' / 'daecore-test-launch-example.lock')}):
            monkeypatch.setenv(TEST_LAUNCH_ENV, json.dumps({**proof, **change}))
            assert not admitted()
        path = tmp_path / 'daecore-test-launch-example.lock'
        contents = json.dumps({'pid': proof['pid'], 'state': 'active', 'purpose': 'test-launch'}).encode()
        path.write_bytes(contents)
        monkeypatch.setenv(TEST_LAUNCH_ENV, json.dumps({**proof, 'path': str(path)}))
        assert not admitted()
        assert path.read_bytes() == contents
        assert not (tmp_path / 'absent').exists()


def test_activation_refuses_an_unobservable_owner_without_creating_a_lease(tmp_path, monkeypatch):
    from daecore.testing import launch

    monkeypatch.setattr(launch, 'process_start_identity', lambda _pid: None)
    with pytest.raises(RuntimeError, match='psutil dependency'):
        with activate(tmp_path):
            pytest.fail('an unobservable owner must not admit a test')
    assert list(tmp_path.iterdir()) == []


def test_owner_death_releases_admission(monkeypatch):
    child = subprocess.Popen([sys.executable, '-c', '''
from daecore.testing.launch import activate, TEST_LAUNCH_ENV
with activate() as admission:
    print(admission[TEST_LAUNCH_ENV], flush=True)
    input()
'''], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        proof = child.stdout.readline().strip()
        assert proof
        monkeypatch.setenv(TEST_LAUNCH_ENV, proof)
        assert admitted()
    finally:
        child.kill()
        child.communicate(timeout=10)
    assert not admitted()
