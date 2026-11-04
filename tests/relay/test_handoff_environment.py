"""Internal handoffs require receiver evidence and explicit child delivery."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from daecore import subprocesses
from daecore.relay_support import environment, spawn_tracking
from tests._helpers.handoffs import capture_handoffs, register_current_receiver
from tests.relay._support import load_relay

pytestmark = pytest.mark.ci


@pytest.mark.parametrize('owner', ['source', 'relay', 'seed'])
def test_copier_keeps_host_and_test_configuration_without_mutating_input(owner):
    import _daecore_entry

    copier = {'source': environment.child_environment, 'relay': load_relay().child_environment,
              'seed': _daecore_entry.child_environment}[owner]
    original = {name: 'poison' for name in environment.HANDOFF_ENV_VARS}
    original.update(DAECORE_CLI='host-command', DAECORE_TEST_LAUNCH='test-proof', PATH='tools')
    original['daecore_spawn_outcome'] = 'case-variant'
    before = original.copy()
    clean = copier(original, handoff={'DAECORE_SPAWN_OUTCOME': 'intended-child'})
    assert clean == {'DAECORE_CLI': 'host-command', 'DAECORE_TEST_LAUNCH': 'test-proof',
                     'PATH': 'tools', 'DAECORE_SPAWN_OUTCOME': 'intended-child'}
    assert original == before


def test_foreground_child_and_its_grandchild_never_receive_ambient_handoffs(monkeypatch):
    for name in environment.HANDOFF_ENV_VARS:
        monkeypatch.setenv(name, 'ambient-value')
    monkeypatch.setenv('DAECORE_CLI', 'host-command')
    names = sorted(environment.HANDOFF_ENV_VARS)
    probe = f'import os,json; print(json.dumps([os.environ.get(n) for n in {names!r}]))'
    command = [sys.executable, '-c',
               f'import subprocess,sys; subprocess.run([sys.executable,"-c",{probe!r}],check=True)']
    result = subprocesses.run_captured(command, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [None] * len(names)
    assert all(os.environ[name] == 'ambient-value' for name in names)


def test_worker_imports_begin_with_a_clean_environment(tmp_path, monkeypatch):
    for name in environment.HANDOFF_ENV_VARS:
        monkeypatch.setenv(name, 'ambient-value')
    script = tmp_path / 'worker.py'
    script.write_bytes(f'''
import json, os, sys
from pathlib import Path
observed = {{name: os.environ.get(name) for name in {sorted(environment.HANDOFF_ENV_VARS)!r}}}
from daecore.subprocesses import windowless_spawn_context
def report(destination):
    Path(destination).write_bytes(json.dumps(observed).encode())
if __name__ == '__main__':
    from daecore.relay_support.environment import capture_handoffs
    capture_handoffs()
    process = windowless_spawn_context().Process(target=report, args=(sys.argv[1],))
    process.start()
    try:
        process.join(15)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
'''.encode())
    destination = tmp_path / 'worker-environment.json'
    result = subprocess.run([sys.executable, str(script), str(destination)], capture_output=True, text=True, timeout=30,
                            **subprocesses.no_window_kwargs())
    assert result.returncode == 0, result.stderr
    assert json.loads(destination.read_bytes()) == dict.fromkeys(environment.HANDOFF_ENV_VARS)


def current_receiver(monkeypatch):
    env = {}
    attempt = spawn_tracking.DaemonSpawnAttempt(env)
    register_current_receiver(spawn_tracking, monkeypatch, env)
    monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, str(attempt.path))
    capture_handoffs(monkeypatch)
    return attempt


@pytest.mark.parametrize('fault', ['no-child', 'wrong-owner', 'wrong-start', 'cancelled', 'settled',
                                 'wrong-home', 'missing-state', 'released-reservation'])
def test_invalid_outcome_authority_is_silent_and_never_changes_result(tmp_path, monkeypatch, capsys, fault):
    attempt = current_receiver(monkeypatch)
    state = json.loads(attempt.state_path.read_bytes())
    if fault == 'no-child':
        state['children'] = []
    elif fault == 'wrong-owner':
        state['owner']['pid'] = 2147483647
    elif fault == 'wrong-start':
        state['children'][0]['start'] = 'different-incarnation'
    elif fault in {'cancelled', 'settled'}:
        state[fault] = True
    elif fault == 'wrong-home':
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'other-home'))
    elif fault == 'released-reservation':
        state['reserved'] = True
    attempt.state_path.write_bytes(json.dumps(state).encode())
    if fault == 'missing-state':
        attempt.state_path.unlink()
    before = attempt.path.read_bytes()
    try:
        spawn_tracking.publish_spawn_outcome('disabled')
        assert spawn_tracking.spawn_outcome_channel() is None
        assert attempt.path.read_bytes() == before
        assert capsys.readouterr() == ('', '')
    finally:
        attempt.close()


def test_handoff_marker_requires_a_live_child_and_handed_off_result(monkeypatch):
    monkeypatch.setenv('DAECORE_SERVE_HANDOFF', '1')
    capture_handoffs(monkeypatch)
    assert not spawn_tracking.serve_handoff_received()
    monkeypatch.setenv('DAECORE_SERVE_HANDOFF', '1')
    attempt = current_receiver(monkeypatch)
    try:
        assert not spawn_tracking.serve_handoff_received()
        spawn_tracking.publish_spawn_outcome('handed-off')
        assert spawn_tracking.serve_handoff_received()
        spawn_tracking.relinquish_spawn_outcome()
        spawn_tracking.publish_spawn_outcome('failed')
        assert attempt.outcome() == 'handed-off'
        assert spawn_tracking.SPAWN_OUTCOME_ENV not in os.environ
        assert environment.handoff_value(spawn_tracking.SPAWN_OUTCOME_ENV) is None
    finally:
        attempt.close()


def test_fast_child_waits_until_its_identity_is_recorded(monkeypatch):
    env = {}
    attempt = spawn_tracking.DaemonSpawnAttempt(env)
    monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, str(attempt.path))
    capture_handoffs(monkeypatch)
    entered, finished = threading.Event(), threading.Event()

    def publish():
        entered.set()
        spawn_tracking.publish_spawn_outcome('disabled')
        finished.set()

    child = threading.Thread(target=publish)

    def launch(*_a, **_k):
        child.start()
        assert entered.wait(2)
        assert not finished.wait(0.05), 'publication raced the child identity record'
        return SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(subprocess, 'Popen', launch)
    try:
        spawn_tracking.tracked_daemon_popen(['synthetic-daemon'], env=env)
        child.join(3)
        assert finished.is_set()
        assert attempt.outcome() == 'disabled'
    finally:
        if child.ident is not None:
            child.join(3)
        attempt.close()


@pytest.mark.parametrize('owner', ['source', 'relay'])
@pytest.mark.parametrize('response', ['live', 'zombie', 'short', 'wrong-pid', 'gone'])
def test_macos_spawn_identity_uses_native_start_time(monkeypatch, response, owner):
    import ctypes
    import errno
    import struct

    from daecore.relay_support import processes

    relay = processes if owner == 'source' else load_relay()
    pid = os.getpid()
    fields = [0, 5 if response == 'zombie' else 2, 0, pid + (response == 'wrong-pid'), 1, *([0] * 7)]
    payload = struct.pack('=12I48s6I2Q', *fields, b'', *([0] * 6), 42, 123)

    class Query:
        def __call__(self, observed_pid, flavor, argument, pointer, size):
            assert (observed_pid, flavor, argument, size) == (pid, 3, 0, len(payload))
            # A reaped process answers zero with ESRCH.
            ctypes.set_errno(errno.ESRCH if response == 'gone' else 0)
            if response == 'gone':
                return 0
            ctypes.memmove(pointer, payload, size)
            return size - 1 if response == 'short' else size

    monkeypatch.setattr(relay, 'os', SimpleNamespace(name='posix'))
    monkeypatch.setattr(relay, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(ctypes, 'CDLL', lambda *_a, **_k: SimpleNamespace(proc_pidinfo=Query()))
    expected = {'live': '42000123', 'zombie': '', 'short': None, 'wrong-pid': None, 'gone': ''}[response]
    assert relay.process_start_token(pid) == expected


@pytest.mark.skipif(os.name != 'nt', reason='Windows process query rights')
@pytest.mark.parametrize('owner', ['source', 'relay'])
@pytest.mark.parametrize('exited', [False, True])
def test_identity_can_be_read_when_termination_access_is_denied(monkeypatch, owner, exited):
    import ctypes

    from daecore.relay_support import processes

    reader = processes if owner == 'source' else load_relay()
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as child:
        expected = reader.process_start_token(child.pid)
        assert expected
        if exited:
            child.stdin.close()
            child.wait(timeout=10)
        load = ctypes.WinDLL
        kernel = load('kernel32', use_last_error=True)

        def open_process(access, inherit, pid):
            if access & 1:  # PROCESS_TERMINATE
                ctypes.set_last_error(5)
                return 0
            kernel.OpenProcess.argtypes = open_process.argtypes
            kernel.OpenProcess.restype = open_process.restype
            return kernel.OpenProcess(access, inherit, pid)

        class QueryOnly:
            OpenProcess = staticmethod(open_process)

            def __getattr__(self, name):
                return getattr(kernel, name)

        monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **kw: QueryOnly())
        try:
            assert reader.process_start_token(child.pid) == ('' if exited else expected)
        finally:
            if child.poll() is None:
                child.stdin.close()
            child.wait(timeout=10)


def test_looping_outcome_hint_is_silently_ignored(monkeypatch, tmp_path, capsys):
    from pathlib import Path

    monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, str(tmp_path / 'loop/.daemon-outcome-' ) + 'a' * 32 + '.json')
    capture_handoffs(monkeypatch)
    resolve = Path.resolve

    def resolve_loop(path, *args, **kwargs):
        if path.name == 'loop':
            raise RuntimeError('symlink loop')
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', resolve_loop)
    spawn_tracking.publish_spawn_outcome('failed')
    assert spawn_tracking.spawn_outcome_channel() is None
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('owner', ['source', 'relay', 'seed'])
def test_capture_is_once_and_consumption_cannot_be_revived(monkeypatch, owner):
    import _daecore_entry

    module = {'source': environment, 'relay': load_relay(), 'seed': _daecore_entry}[owner]
    values = {name: name for name in environment.HANDOFF_ENV_VARS}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('DAECORE_CLI', 'host-command')
    monkeypatch.setenv('DAECORE_TEST_LAUNCH', 'test-lease')
    assert module.handoff_value('DAECORE_SEED_VENV') is None
    module.capture_handoffs()
    assert not environment.HANDOFF_ENV_VARS.intersection(os.environ)
    assert os.environ['DAECORE_CLI'] == 'host-command'
    assert os.environ['DAECORE_TEST_LAUNCH'] == 'test-lease'
    for name, value in values.items():
        assert module.handoff_value(name) == value
        assert module.handoff_value(name, consume=True) == value
        assert module.handoff_value(name) is None
        monkeypatch.setenv(name, 'late-value')
    module.capture_handoffs()
    assert not environment.HANDOFF_ENV_VARS.intersection(os.environ)
    assert all(module.handoff_value(name) is None for name in values)


def test_capture_transfer_drains_its_source_and_removes_case_variants():
    source = {'DAECORE_SEED_VENV': 'seed', 'daecore_seed_venv': 'stray', 'PATH': 'tools'}
    environment.capture_handoffs(source)
    assert source == {'PATH': 'tools'}
    assert environment.handoff_value('DAECORE_SEED_VENV') == 'seed'


@pytest.mark.parametrize('bundled', [False, True])
def test_redirector_publisher_remains_recorded_after_it_exits(monkeypatch, bundled):
    from daecore.relay_support import processes, spawn_process

    owner = load_relay() if bundled else spawn_tracking
    evidence = owner if bundled else processes
    capture = owner if bundled else environment
    env = {}
    attempt = owner.DaemonSpawnAttempt(env)
    redirector = {'pid': 410001, 'start': '100'}
    publisher = {'pid': 410002, 'start': '200'}
    successor = {'pid': 410003, 'start': '300'}
    state = attempt._read()
    tokens = {state['owner']['pid']: state['owner']['start'], **{
        record['pid']: record['start'] for record in (redirector, publisher, successor)
    }}
    state['children'] = [redirector]
    attempt._write(state)
    current = [publisher['pid']]
    monkeypatch.setattr(owner, 'os', SimpleNamespace(**(vars(os) | {'getpid': lambda: current[0]})))
    monkeypatch.setattr(evidence, 'process_start_token', lambda pid: tokens.get(pid, ''))
    monkeypatch.setattr(owner if bundled else spawn_process, '_spawn_descendants', lambda record: [publisher] if record == redirector else [])
    monkeypatch.setenv(owner.SPAWN_OUTCOME_ENV, str(attempt.path))
    capture_handoffs(monkeypatch, capture)
    replace = os.replace

    def publish(source, target):
        assert publisher in attempt._read()['children'], 'result became visible before publisher identity'
        replace(source, target)

    monkeypatch.setattr(owner.os, 'replace', publish)
    try:
        owner.publish_spawn_outcome('handed-off')
        assert attempt.outcome() == 'handed-off'
        state = attempt._read()
        assert publisher in state['children']
        state['children'].append(successor)
        attempt._write(state)
        tokens[publisher['pid']] = tokens[redirector['pid']] = ''
        current[0] = successor['pid']
        monkeypatch.setenv(owner.SPAWN_OUTCOME_ENV, str(attempt.path))
        monkeypatch.setenv('DAECORE_SERVE_HANDOFF', '1')
        capture_handoffs(monkeypatch, capture)
        assert owner.serve_handoff_received()
        result = json.loads(attempt.path.read_bytes())
        result['pid'] = 410004
        attempt.path.write_bytes(json.dumps(result).encode())
        assert not owner.serve_handoff_received()
    finally:
        attempt.close()
