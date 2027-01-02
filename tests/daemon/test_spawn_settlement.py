"""Managed imports and failed starts are contained at the spawning boundary."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import replacement, spawn_guard, spawning, trust
from daecore.relay_support import (
    identity,
    processes,
    protocol,
    runtime_selection,
    spawn_launch,
    spawn_tracking,
)
from tests._helpers.processes import assert_stopped, require_breakaway
from tests._helpers.runtime_targets import make_runtime_target


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(spawn_launch, '_windows_process_in_job', lambda: False)
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: None)
    return home


@pytest.mark.parametrize('caller', ['control', 'handoff'])
@pytest.mark.parametrize('fallback', [False, True])
def test_managed_start_cannot_import_the_callers_package(isolated_home, tmp_path, monkeypatch, caller, fallback):
    target = make_runtime_target(isolated_home)
    configuration = Path(sys.prefix) / 'pyvenv.cfg'
    assert configuration.is_file()
    shutil.copy2(configuration, target / 'pyvenv.cfg')
    binaries = target / ('Scripts' if os.name == 'nt' else 'bin')
    for name in (('python.exe', 'pythonw.exe') if os.name == 'nt' else ('python',)):
        shutil.copy2(sys.executable, binaries / name)
    (target.parent / 'current').write_text(str(target if not fallback else target.parent / 'missing'))
    output = tmp_path / 'import.json'
    probe = "import json, os, sys\nfrom pathlib import Path\nPath(os.environ['IMPORT_RESULT']).write_text(json.dumps({'source': __file__, 'isolated': sys.flags.isolated, 'prefix': sys.prefix}))\n"
    installed = runtime_selection.installed_package_root(target)
    assert installed is not None
    (installed / 'cli.py').write_text(probe)
    caller_dir = tmp_path / 'caller'
    package = caller_dir / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'cli.py').write_text(probe)
    monkeypatch.chdir(caller_dir)
    monkeypatch.setenv('IMPORT_RESULT', str(output))
    monkeypatch.setenv('PYTHONPATH', str(caller_dir))
    attempts = []
    try:
        if caller == 'control':
            attempts.append(spawning.spawn_detached('127.0.0.1', 12345))
            attempts[-1].process.wait(timeout=10)
        else:
            def wait(process, *_args):
                process.wait(timeout=10)
                return output.exists()
            monkeypatch.setattr(spawn_guard, '_wait_for_successor_bind', wait)
            divergence = spawn_guard.OutdatedRuntimeDivergence(
                current_target=target, running_fingerprint='old', current_fingerprint='new',
            )
            assert spawn_guard.hand_off_serve_to_current(divergence, host='127.0.0.1', port=12345)
        observed = json.loads(output.read_text())
        assert Path(observed['source']).parent == installed
        assert observed['isolated'] == 1
        assert Path(observed['prefix']) == target
    finally:
        for attempt in attempts:
            if attempt.process.poll() is None:
                attempt.process.kill()
            attempt.process.wait(timeout=5)
            attempt.close()


@pytest.mark.parametrize('expires_during', ['election', 'probe'])
def test_expired_caller_budget_cannot_begin_recovery(monkeypatch, expires_during):
    clock = [0.0]
    monkeypatch.setattr(spawning.time, 'monotonic', lambda: clock[0])

    @contextlib.contextmanager
    def election(**_kwargs):
        if expires_during == 'election':
            clock[0] = 1.1
        yield True

    def trusted(*_args, **_kwargs):
        clock[0] = 1.1
        return False

    monkeypatch.setattr(spawning, 'spawn_lock', election)
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: None)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a: True)
    monkeypatch.setattr(trust, 'daemon_trusted', trusted)
    recovered = []
    monkeypatch.setattr(replacement, 'recover_untrusted_daemon', lambda *_a: recovered.append(True) or True)
    assert not spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=1, recover_untrusted=True)
    assert recovered == [], 'an expired caller began destructive recovery'


def test_expired_budget_after_last_probe_never_dispatches(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(spawning.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(spawning, 'spawn_lock', lambda **_k: contextlib.nullcontext(True))
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: None)
    monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_k: False)

    def slow_probe(*_args, **_kwargs):
        clock[0] = 2.0
        return False

    starts = []
    monkeypatch.setattr(identity, 'tcp_alive', slow_probe)
    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: starts.append(True))
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: False)
    assert not spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=1, recover_untrusted=False)
    assert not starts


def test_timed_out_child_is_dead_before_the_next_election(isolated_home, monkeypatch):
    require_breakaway()
    children = []
    actual_spawn = spawn_launch.spawn_daemon_process
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)']

    def spawn(*_args, **_kwargs):
        assert all(child.poll() is not None for child in children), 'a second live child was started'
        accepted, attempt = actual_spawn(command, env=dict(os.environ), boot_log=None)
        assert accepted
        children.append(attempt.process)
        return attempt

    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(spawning, 'spawn_detached', spawn)
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: False)
    try:
        for _ in range(2):
            assert not spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=1)
        assert all(child.poll() is not None for child in children)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize('on_demand', [True, False])
def test_only_a_start_on_demand_leaves_a_slow_one_running(isolated_home, monkeypatch, on_demand):
    """After a search or an agent connection, the next one can wait for the same service. Restart and maintenance stop it."""
    require_breakaway()
    attempts = []

    def spawn(*_args, **options):
        attempts.append(_sleeping_attempt(port=12345, ready_within_sec=options['ready_within_sec']))
        return attempts[-1]

    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '20')
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(spawning, 'spawn_detached', spawn)
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: False)
    try:
        assert not spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=1, recover_untrusted=on_demand)
        [attempt] = attempts
        assert (attempt.process.poll() is None) is on_demand
        assert spawn_tracking.unattended_start_runs(isolated_home, 12345) is on_demand
        # This process began the start and is still running. That must not keep a restart from stopping the service.
        with spawning.spawn_lock() as elected:
            assert elected
        assert_stopped(attempt.process)
    finally:
        for attempt in attempts:
            _cleanup(attempt)


def _sleeping_attempt(**options):
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)']
    accepted, attempt = spawn_launch.spawn_daemon_process(command, env=dict(os.environ), boot_log=None, **options)
    assert accepted
    return attempt


def _lose_starter(attempt):
    pending = json.loads(attempt.pending_path.read_text())
    pending['owner']['start'] = f"gone-{pending['owner']['start']}"
    attempt.pending_path.write_text(json.dumps(pending))


@pytest.fixture
def unattended(isolated_home):
    """A running start with a minute of its time left, whose starter is gone."""
    require_breakaway()
    attempt = _sleeping_attempt(port=12345, ready_within_sec=60.0)
    _lose_starter(attempt)
    yield attempt
    _cleanup(attempt)


def _set_clock(monkeypatch, *, sleep, monotonic=time.monotonic):
    """Replace the clock of the start code alone. Outside Windows, waiting for a child sleeps too."""
    monkeypatch.setattr(spawning, 'time', SimpleNamespace(sleep=sleep, monotonic=monotonic))


def _publish(home, attempt):
    (home / 'daemon.pid').write_text(json.dumps({
        'schema': protocol.PIDFILE_SCHEMA, 'pid': attempt.pid,
        'process_start_token': processes.process_start_token(attempt.pid),
    }))


@pytest.mark.parametrize('on_demand', [True, False])
def test_only_a_start_on_demand_joins_one_that_lost_its_starter(isolated_home, unattended, monkeypatch, on_demand):
    """A search or an agent connection joins it. Restart, enable and maintenance want a fresh service."""
    started, looks = [], []

    def wait(seconds):
        looks.append(seconds)
        if len(looks) == 3:
            _publish(isolated_home, unattended)

    def start(*_args, **_kwargs):
        # The old start must not run beside the new one.
        assert_stopped(unattended.process)
        started.append(True)

    _set_clock(monkeypatch, sleep=wait)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: bool(looks))
    monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_k: True)
    monkeypatch.setattr(spawning, 'spawn_detached', start)
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: True)
    assert spawning.spawn_and_wait('127.0.0.1', 12345, False, recover_untrusted=on_demand)
    if on_demand:
        assert started == [] and len(looks) == 3 and unattended.process.poll() is None
    else:
        assert looks == [] and started == [True]
    assert not unattended.pending_path.exists()


def test_a_start_on_demand_joins_one_that_loses_its_starter_during_the_election(isolated_home, monkeypatch):
    require_breakaway()
    with contextlib.ExitStack() as starter:
        assert starter.enter_context(spawning.spawn_lock())
        attempt = _sleeping_attempt(port=12345, ready_within_sec=60.0)
        try:
            def starter_dies(_seconds):
                _lose_starter(attempt)
                starter.close()

            _set_clock(monkeypatch, sleep=starter_dies)
            monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
            monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('a second start began'))
            monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: True)
            assert spawning.spawn_and_wait('127.0.0.1', 12345, False, recover_untrusted=True)
            assert attempt.process.poll() is None
        finally:
            _cleanup(attempt)


@pytest.mark.parametrize('ends', ['crashes', 'hangs'])
@pytest.mark.parametrize('budget_sec', [None, 30.0])
def test_a_start_on_demand_replaces_a_joined_start_that_ends(unattended, monkeypatch, ends, budget_sec):
    started, waited, looks, clock = [], [], [], [100.0]

    def wait(seconds):
        looks.append(seconds)
        clock[0] += 20.0
        assert unattended.process.poll() is None
        if ends == 'crashes':
            unattended.process.kill()
            unattended.process.wait(timeout=5)
        else:
            pending = json.loads(unattended.pending_path.read_text())
            unattended.pending_path.write_text(json.dumps({**pending, 'written_at': pending['written_at'] - 60}))

    def start(*_args, ready_within_sec, **_kwargs):
        # The old start must not run beside the new one.
        assert_stopped(unattended.process)
        started.append(ready_within_sec)

    def ready(*_args, timeout_sec, **_kwargs):
        waited.append(timeout_sec)
        return True

    _set_clock(monkeypatch, sleep=wait, monotonic=lambda: clock[0])
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(spawning, 'spawn_detached', start)
    monkeypatch.setattr(spawning, 'wait_for_daemon', ready)
    assert spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=budget_sec, recover_untrusted=True)
    assert len(looks) == 1
    # Waiting does not shorten the wait for a new start, unless the caller set a deadline. The start itself may go on.
    assert waited == [pytest.approx(30.0 if budget_sec is None else 10.0)]
    assert started == [pytest.approx(180.0)]


def test_a_start_on_demand_leaves_a_joined_start_alone_when_its_own_time_is_up(unattended, monkeypatch):
    clock = [100.0]
    _set_clock(monkeypatch, sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds), monotonic=lambda: clock[0])
    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('a second start began'))
    assert not spawning.spawn_and_wait('127.0.0.1', 12345, False, budget_sec=5, recover_untrusted=True)
    assert clock[0] == pytest.approx(105.0, abs=.3)
    assert unattended.process.poll() is None and unattended.pending_path.exists()


def _cleanup(attempt):
    if attempt.process is not None and attempt.process.poll() is None:
        attempt.process.kill()
    if attempt.process is not None:
        attempt.process.wait(timeout=5)
    attempt.close()


def test_older_outcome_publisher_cannot_erase_child_custody(isolated_home):
    require_breakaway()
    attempt = _sleeping_attempt()
    try:
        attempt.path.write_text(json.dumps({
            'schema': 1, 'attempt': attempt.identity, 'outcome': 'failed', 'pid': attempt.pid,
        }))
        assert attempt.finish()
        assert attempt.process.poll() is not None
        assert not attempt.state_path.exists() and not attempt.pending_path.exists()
    finally:
        _cleanup(attempt)


def test_verified_ready_child_is_preserved(isolated_home, monkeypatch):
    require_breakaway()
    attempt = _sleeping_attempt()
    try:
        (isolated_home / 'daemon.pid').write_text(json.dumps({
            'schema': protocol.PIDFILE_SCHEMA, 'pid': attempt.pid,
            'process_start_token': processes.process_start_token(attempt.pid),
        }))
        assert attempt.finish()
        assert attempt.process.poll() is None
        assert not attempt.path.exists() and not attempt.pending_path.exists()
    finally:
        _cleanup(attempt)


def test_retrying_ready_cleanup_preserves_the_adopted_daemon(isolated_home, monkeypatch):
    require_breakaway()
    attempt = _sleeping_attempt()
    unlink = Path.unlink

    def fail_pending_removal(path, *args, **kwargs):
        if path == attempt.pending_path:
            raise PermissionError('temporarily busy')
        return unlink(path, *args, **kwargs)

    try:
        (isolated_home / 'daemon.pid').write_text(json.dumps({
            'schema': protocol.PIDFILE_SCHEMA, 'pid': attempt.pid,
            'process_start_token': processes.process_start_token(attempt.pid),
        }))
        monkeypatch.setattr(Path, 'unlink', fail_pending_removal)
        assert not attempt.finish()
        assert attempt.process.poll() is None
        monkeypatch.setattr(Path, 'unlink', unlink)
        with spawning.spawn_lock(.2) as elected:
            assert elected
        assert attempt.process.poll() is None
        assert not attempt.pending_path.exists()
    finally:
        monkeypatch.setattr(Path, 'unlink', unlink)
        _cleanup(attempt)


def test_missing_child_identity_record_blocks_while_owner_is_live(isolated_home):
    require_breakaway()
    attempt = _sleeping_attempt()
    state = attempt.state_path.read_bytes()
    try:
        attempt.state_path.unlink()
        with spawning.spawn_lock(.2) as elected:
            assert not elected
        assert attempt.process.poll() is None
        assert attempt.pending_path.exists()
    finally:
        attempt.state_path.write_bytes(state)
        _cleanup(attempt)


def test_retired_attempt_cleanup_cannot_remove_a_successors_reservation(isolated_home):
    require_breakaway()
    old = _sleeping_attempt()
    assert old.finish()
    new = _sleeping_attempt()
    try:
        assert old.finish()
        old.close()
        assert new.pending_path.exists() and new.state_path.exists()
        assert json.loads(new.pending_path.read_text())['attempt'] == new.identity
        assert new.finish()
    finally:
        _cleanup(old)
        _cleanup(new)


def test_handoff_successor_is_settled_after_its_predecessor_exits(isolated_home, tmp_path, monkeypatch):
    import psutil

    target = make_runtime_target(isolated_home)
    shutil.copy2(Path(sys.prefix) / 'pyvenv.cfg', target / 'pyvenv.cfg')
    binaries = target / ('Scripts' if os.name == 'nt' else 'bin')
    for name in (('python.exe', 'pythonw.exe') if os.name == 'nt' else ('python',)):
        shutil.copy2(sys.executable, binaries / name)
    (target.parent / 'current').write_text(str(target))
    installed = runtime_selection.installed_package_root(target)
    assert installed is not None
    (installed / 'cli.py').write_text('import time; time.sleep(60)')
    evidence = tmp_path / 'successor.json'
    script = '''
from daecore.relay_support.environment import capture_handoffs
capture_handoffs()
import json, sys
from pathlib import Path
from daecore.daemon import spawn_guard
from daecore.relay_support import identity, processes
def observe(process, *_args):
    Path(sys.argv[2]).write_text(json.dumps({
        'pid': process.pid, 'start': processes.process_start_token(process.pid),
    }))
    return False
spawn_guard._wait_for_successor_bind = observe
divergence = spawn_guard.OutdatedRuntimeDivergence(Path(sys.argv[1]), 'old', 'new')
assert not spawn_guard.hand_off_serve_to_current(divergence, host='127.0.0.1', port=12345)
'''
    accepted, attempt = spawn_launch.spawn_daemon_process(
        [sys.executable, '-c', script, str(target), str(evidence)],
        env=dict(os.environ), boot_log=None,
    )
    assert accepted
    successor = None
    try:
        assert attempt.process.wait(timeout=15) == 0
        record = json.loads(evidence.read_bytes())
        successor = psutil.Process(record['pid'])
        assert processes.process_start_token(record['pid']) == record['start']
        assert record in json.loads(attempt.state_path.read_bytes())['children']
        assert attempt.finish()
        assert processes.process_start_token(record['pid']) == ''
    finally:
        if successor is None and evidence.exists():
            with contextlib.suppress(psutil.NoSuchProcess):
                successor = psutil.Process(json.loads(evidence.read_bytes())['pid'])
        if successor is not None and successor.is_running():
            successor.kill()
            successor.wait(timeout=5)
        _cleanup(attempt)


@pytest.mark.skipif(os.name != 'nt', reason='Windows venv redirector child')
def test_settlement_stops_the_venv_redirectors_actual_child(isolated_home):
    require_breakaway()
    import psutil

    accepted, attempt = spawn_launch.spawn_daemon_process(
        [sys.executable, '-I', '-c', 'import time; time.sleep(60)'],
        env=dict(os.environ), boot_log=None,
    )
    assert accepted
    descendants = []
    try:
        deadline = time.monotonic() + 5
        while not descendants and time.monotonic() < deadline:
            descendants = psutil.Process(attempt.pid).children()
            time.sleep(.01)
        assert descendants, 'fixture did not exercise a venv redirector'
        assert attempt.finish()
        assert attempt.process.poll() is not None
        _, alive = psutil.wait_procs(descendants, timeout=5)
        assert not alive
    finally:
        for child in descendants:
            if child.is_running():
                child.kill()
                child.wait(timeout=5)
        _cleanup(attempt)
