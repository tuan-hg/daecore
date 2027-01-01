"""Abandoned startup reservations recover without overriding live processes."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time

import pytest

from tests._helpers.processes import assert_stopped, kill_process_tree, require_breakaway
from tests.relay._support import load_relay

WAIT = 915.0  # Three 300-second readiness intervals and the broker's 15 seconds.
OWNER = {'pid': 10101, 'start': 'recorded-owner'}
PORT = 17424


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    relay = load_relay('daecore_relay_abandoned_spawn')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    clock = [1800000000.0]
    monkeypatch.setattr(relay.time, 'time', lambda: clock[0])
    identity = relay.process_start_token
    owner_state = ['']
    monkeypatch.setattr(relay, 'process_start_token', lambda pid: owner_state[0] if pid == OWNER['pid'] else identity(pid))
    return relay, tmp_path, clock, owner_state


def _reserve(recovery, *, child=False, **waiting):
    relay, _home, clock, _owner = recovery
    if child:
        accepted, attempt = relay.spawn_daemon_process(
            [sys.executable, '-I', '-c', 'import time; time.sleep(60)'],
            env=dict(os.environ), boot_log=None,
        )
        assert accepted
    else:
        attempt = relay.DaemonSpawnAttempt({})
        attempt.reserve()
    pending = json.loads(attempt.pending_path.read_text())
    pending.update(owner=OWNER, written_at=clock[0], startup_allowance_sec=WAIT, **waiting)
    attempt.pending_path.write_text(json.dumps(pending))
    state = json.loads(attempt.state_path.read_text())
    state['owner'] = OWNER
    attempt.state_path.write_text(json.dumps(state))
    return attempt


def _break_state(attempt, fault):
    if fault == 'missing':
        attempt.state_path.unlink()
    elif fault == 'corrupt':
        attempt.state_path.write_text('{broken')
    elif fault == 'oversized':
        attempt.state_path.write_text(' ' * 16385)
    elif fault == 'corrupt-reservation':
        stamp = json.loads(attempt.pending_path.read_text())['written_at']
        attempt.pending_path.write_text('{broken')
        os.utime(attempt.pending_path, (stamp, stamp))
    elif fault in {'dispatch', 'settling'}:
        state = json.loads(attempt.state_path.read_text())
        state['launching' if fault == 'dispatch' else 'settling'] = True
        attempt.state_path.write_text(json.dumps(state))


@pytest.mark.parametrize('fault', ['dispatch', 'missing', 'corrupt', 'oversized', 'settling', 'unknown-owner', 'corrupt-reservation'])
def test_unprovable_abandoned_start_releases_at_its_bound_once(recovery, fault):
    relay, home, clock, owner = recovery
    attempt = _reserve(recovery)
    _break_state(attempt, fault)
    if fault == 'unknown-owner':
        owner[0] = None
    start = clock[0]
    for age in (0, WAIT - 1):
        clock[0] = start + age
        with relay.daemon_spawn_election(home) as elected:
            assert not elected
        assert attempt.pending_path.exists()
    clock[0] = start + WAIT
    with relay.daemon_spawn_election(home) as elected:
        assert elected, 'abandoned startup remained permanently blocked'
    assert not attempt.pending_path.exists()
    with relay.daemon_spawn_election(home) as elected:
        assert elected
    lines = relay.boot_log_path(home).read_text().splitlines()
    released = [line for line in lines if 'cleared the record of an abandoned Daecore start' in line]
    assert len(released) == 1
    assert re.search(r' after \d+s \(.+\): .+spawn-pending\.json$', released[0])


@pytest.mark.parametrize('fault', ['dispatch', 'missing', 'corrupt', 'oversized', 'settling'])
def test_a_proven_live_owner_is_never_expired(recovery, fault):
    relay, home, clock, owner = recovery
    attempt = _reserve(recovery)
    _break_state(attempt, fault)
    owner[0] = OWNER['start']
    clock[0] += 10 * WAIT
    with relay.daemon_spawn_election(home) as elected:
        assert not elected
    assert attempt.pending_path.exists()


def test_dead_owner_with_complete_exit_evidence_releases_immediately(recovery):
    relay, home, _clock, _owner = recovery
    attempt = _reserve(recovery)
    with relay.daemon_spawn_election(home) as elected:
        assert elected
    assert not attempt.pending_path.exists()


@pytest.mark.parametrize('observed', [None, '', 'child-start'])
def test_unreadable_pidfile_expires_only_without_a_proven_live_child(recovery, monkeypatch, observed):
    relay, home, clock, _owner = recovery
    attempt = _reserve(recovery)
    state = json.loads(attempt.state_path.read_text())
    state['children'] = [{'pid': 20202, 'start': 'child-start'}]
    attempt.state_path.write_text(json.dumps(state))
    (home / 'daemon.pid').write_text('{incomplete')
    identity = relay.process_start_token
    monkeypatch.setattr(relay, 'process_start_token', lambda pid: observed if pid == 20202 else identity(pid))
    monkeypatch.setattr(relay, '_stop_spawn_process', lambda *_a, **_k: pytest.fail('unknown pidfile authorized a stop'))
    with relay.daemon_spawn_election(home) as elected:
        assert not elected
    clock[0] += WAIT
    with relay.daemon_spawn_election(home) as elected:
        assert elected is (observed != 'child-start')
    assert attempt.pending_path.exists() is (observed == 'child-start')


@pytest.mark.skipif(os.name != 'nt', reason='the spawn broker runs only on Windows')
def test_expiry_cannot_retire_a_paused_brokers_reservation(recovery, monkeypatch):
    relay, home, clock, owner = recovery
    attempt = _reserve(recovery)
    owner[0] = OWNER['start']
    env = dict(os.environ, **{relay.SPAWN_OUTCOME_ENV: str(attempt.path)})
    entered, resume = threading.Event(), threading.Event()
    popen = subprocess.Popen
    children, results = [], []

    def paused_popen(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, 'Popen', paused_popen)
    request = relay._write_spawn_request(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)'],
        env=env, cwd=None, boot_log_path=None,
    )
    broker = threading.Thread(target=lambda: results.append(relay._run_daemon_spawn_broker(request)))
    broker.start()
    try:
        assert entered.wait(3)
        # The requester has exited, but the broker still owns the dispatch lock
        # after validating the reservation and before creating its child.
        owner[0] = ''
        clock[0] += WAIT + 1
        with relay.daemon_spawn_election(home) as elected:
            assert not elected, 'expiry authorized a competing child during dispatch'
        assert attempt.pending_path.exists() and not children
        resume.set()
        broker.join(5)
        assert not broker.is_alive() and results == [0]
        # Settling the expired reservation stops the broker's child first; a
        # loaded machine can need more than one election to confirm that stop.
        deadline = time.monotonic() + 15
        while True:
            with relay.daemon_spawn_election(home) as elected:
                if elected or time.monotonic() >= deadline:
                    child_exit = children[0].poll() if children else 'no child'
                    assert elected, f'child exit {child_exit}; pending {attempt.pending_path.exists()}'
                    assert len(children) == 1
                    assert_stopped(children[0])
                    break
            time.sleep(0.2)
        assert not attempt.pending_path.exists()
    finally:
        resume.set()
        broker.join(5)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        attempt.close()


def test_reservation_records_owner_time_and_preserves_them_on_cancel(recovery):
    relay, _home, clock, _owner = recovery
    attempt = relay.DaemonSpawnAttempt({})
    attempt.reserve(ready_within_sec=1200)
    initial = json.loads(attempt.pending_path.read_text())
    assert initial['owner'] == json.loads(attempt.state_path.read_text())['owner']
    assert initial['owner']['pid'] == os.getpid() and initial['owner']['start']
    assert initial['written_at'] == clock[0]
    assert initial['startup_allowance_sec'] == initial['ready_within_sec'] == 1200
    _break_state(attempt, 'dispatch')
    clock[0] += 100
    assert not attempt.finish()
    later = json.loads(attempt.pending_path.read_text())
    assert later['written_at'] == initial['written_at']
    assert later['owner'] == initial['owner']
    assert later['startup_allowance_sec'] == 1200
    assert 'a new start waits at least 1100s more' in relay.pending_spawn_message(recovery[1])


def test_expired_live_owner_block_releases_only_after_owner_exit(recovery):
    relay, home, clock, owner = recovery
    attempt = _reserve(recovery)
    _break_state(attempt, 'missing')
    clock[0] += WAIT
    owner[0] = OWNER['start']
    with relay.daemon_spawn_election(home) as elected:
        assert not elected
    owner[0] = ''
    with relay.daemon_spawn_election(home) as elected:
        assert elected


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 10 ** 500, -1])
def test_damaged_clock_fields_are_repaired_once_and_still_expire(recovery, value):
    relay, home, clock, _owner = recovery
    attempt = _reserve(recovery)
    _break_state(attempt, 'missing')
    pending = json.loads(attempt.pending_path.read_text())
    pending['written_at'] = value
    pending['startup_allowance_sec'] = value
    attempt.pending_path.write_text(json.dumps(pending))
    os.utime(attempt.pending_path, (clock[0], clock[0]))
    with relay.daemon_spawn_election(home) as elected:
        assert not elected
    repaired = json.loads(attempt.pending_path.read_text())
    assert repaired['written_at'] == clock[0]
    assert repaired['startup_allowance_sec'] == WAIT
    clock[0] += WAIT
    with relay.daemon_spawn_election(home) as elected:
        assert elected


def test_real_spawner_crash_releases_its_os_lock_and_recovers_after_the_bound(recovery):
    relay, home, clock, _owner = recovery
    script = '''
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location('relay_worker', sys.argv[1])
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)
with relay.daemon_spawn_election(relay.daecore_home()) as elected:
    assert elected
    attempt = relay.DaemonSpawnAttempt({})
    attempt.reserve()
    state = attempt._read()
    state['settling'] = True
    attempt._write(state)
    os._exit(0)
'''
    result = subprocess.run(
        [sys.executable, '-I', '-c', script, relay.__file__],
        env=dict(os.environ), capture_output=True, text=True, timeout=10,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    assert result.returncode == 0, result.stderr
    path = relay.lifecycle_control_dir(home) / 'spawn-pending.json'
    pending = json.loads(path.read_text())
    clock[0] = pending['written_at']
    with relay.daemon_spawn_election(home) as elected:
        assert not elected
    clock[0] += WAIT
    with relay.daemon_spawn_election(home) as elected:
        assert elected
    assert not path.exists()


@pytest.mark.parametrize('interrupted', [False, True])
def test_a_recorded_live_child_is_stopped_before_releasing(recovery, interrupted):
    require_breakaway()
    relay, home, clock, _owner = recovery
    attempt = _reserve(recovery, child=True)
    if interrupted:
        _break_state(attempt, 'settling')
    clock[0] += WAIT
    try:
        with relay.daemon_spawn_election(home) as elected:
            assert elected
            assert_stopped(attempt.process)
        assert not attempt.pending_path.exists()
    finally:
        if attempt.process.poll() is None:
            attempt.process.kill()
        attempt.process.wait(timeout=5)
        attempt.close()


@pytest.fixture
def unattended(recovery):
    """A start whose process runs. Its starter would have waited a minute for it, and is gone."""
    require_breakaway()
    attempt = _reserve(recovery, child=True, port=PORT, ready_within_sec=60)
    yield attempt
    if attempt.process.poll() is None:
        kill_process_tree(attempt.process)
    attempt.process.wait(timeout=5)
    attempt.close()


def _records(attempt):
    return attempt.pending_path.read_bytes(), attempt.state_path.read_bytes()


def _publish(relay, home, attempt):
    (home / 'daemon.pid').write_text(json.dumps({
        'schema': relay.PIDFILE_SCHEMA, 'pid': attempt.pid, 'process_start_token': relay.process_start_token(attempt.pid),
    }))


@pytest.mark.parametrize('pidfile', ['missing', 'unreadable'])
def test_a_running_start_without_its_starter_is_joined_until_its_time_is_over(recovery, unattended, pidfile):
    relay, home, clock, _owner = recovery
    if pidfile == 'unreadable':
        (home / 'daemon.pid').write_text('{incomplete')
    began, records = clock[0], _records(unattended)
    for age in (0, 59):
        clock[0] = began + age
        with relay.daemon_spawn_election(home, PORT) as elected:
            assert not elected, 'a second start began beside a running one'
        assert unattended.process.poll() is None and _records(unattended) == records
    assert f'a new start waits up to {60 - age}s more' in relay.pending_spawn_message(home)
    clock[0] = began + 60
    (home / 'daemon.pid').unlink(missing_ok=True)
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert elected, 'a start that hangs was never replaced'
        assert_stopped(unattended.process)
    assert not unattended.pending_path.exists()


def test_a_joined_start_that_ends_is_replaced_at_once(recovery, unattended):
    relay, home, _clock, _owner = recovery
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert not elected
    kill_process_tree(unattended.process)
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert elected
    assert not unattended.pending_path.exists()


@pytest.mark.parametrize('age', [1, 61])
def test_a_joined_start_that_became_ready_is_kept_and_its_record_retired(recovery, unattended, age):
    relay, home, clock, _owner = recovery
    clock[0] += age
    _publish(relay, home, unattended)
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert elected
    assert unattended.process.poll() is None
    assert not unattended.pending_path.exists() and not unattended.state_path.exists()


@pytest.mark.parametrize('ended', ['reservation', 'progress'])
def test_a_start_that_was_called_off_is_not_joined(recovery, unattended, ended):
    relay, home, _clock, _owner = recovery
    path = unattended.pending_path if ended == 'reservation' else unattended.state_path
    path.write_text(json.dumps({**json.loads(path.read_text()), 'cancelled': True}))
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert elected
        assert_stopped(unattended.process)


@pytest.mark.parametrize('wanted', ['another port', 'another home', 'a fresh service'])
def test_a_start_of_another_service_is_not_joined(recovery, unattended, wanted):
    """The caller could not use that service, or asked for a new one. It would wait in vain."""
    relay, home, _clock, _owner = recovery
    if wanted == 'another home':
        home = home / 'another'
        home.mkdir()
    port = {'another port': PORT + 1, 'a fresh service': None}.get(wanted, PORT)
    with relay.daemon_spawn_election(home, port) as elected:
        assert elected
        assert_stopped(unattended.process)


@pytest.mark.parametrize('recorded', [None, 0, -5, '60', True, float('nan'), float('inf'), 10 ** 500, WAIT + 1, 'absent'])
def test_a_start_without_a_usable_time_is_replaced_at_once(recovery, unattended, recorded):
    relay, home, _clock, _owner = recovery
    pending = {**json.loads(unattended.pending_path.read_text()), 'ready_within_sec': recorded}
    if recorded == 'absent':
        # An older version of Daecore began this start.
        pending.pop('ready_within_sec')
    unattended.pending_path.write_text(json.dumps(pending))
    with relay.daemon_spawn_election(home, PORT) as elected:
        assert elected
        assert_stopped(unattended.process)


def test_live_child_that_cannot_be_stopped_is_not_abandoned(recovery, monkeypatch):
    require_breakaway()
    relay, home, clock, _owner = recovery
    attempt = _reserve(recovery, child=True)
    stop = relay._stop_spawn_process
    monkeypatch.setattr(relay, '_stop_spawn_process', lambda *_a, **_k: False)
    clock[0] += 10 * WAIT
    try:
        with relay.daemon_spawn_election(home) as elected:
            assert not elected
        assert attempt.pending_path.exists() and attempt.process.poll() is None
    finally:
        monkeypatch.setattr(relay, '_stop_spawn_process', stop)
        assert attempt.finish()
        attempt.process.wait(timeout=5)


@pytest.mark.parametrize('settled', [False, True])
def test_sweep_never_removes_state_named_by_a_live_reservation(recovery, settled):
    relay, _home, clock, owner = recovery
    attempt = _reserve(recovery)
    owner[0] = OWNER['start']
    state = json.loads(attempt.state_path.read_text())
    state['reserved'] = False
    state['settled'] = settled
    attempt.state_path.write_text(json.dumps(state))
    for path in (attempt.path, attempt.state_path):
        os.utime(path, (clock[0] - 2 * 86400, clock[0] - 2 * 86400))
    other = relay.DaemonSpawnAttempt({})
    try:
        assert attempt.path.exists() and attempt.state_path.exists()
    finally:
        other.close()


def test_sweep_removes_unreferenced_state_even_when_its_receipt_is_missing(recovery):
    relay, _home, clock, _owner = recovery
    attempt = relay.DaemonSpawnAttempt({})
    attempt.path.unlink()
    attempt.state_path.write_text('{corrupt orphan')
    old = clock[0] - 2 * 86400
    os.utime(attempt.state_path, (old, old))
    other = relay.DaemonSpawnAttempt({})
    try:
        assert not attempt.state_path.exists()
    finally:
        other.close()


def test_relay_reports_the_blocking_reservation_and_remaining_wait(recovery, monkeypatch, capsys):
    relay, _home, _clock, _owner = recovery
    _break_state(_reserve(recovery), 'missing')
    monkeypatch.setattr(relay, '_native_uninstall_spawn_refusal', lambda: None)
    monkeypatch.setattr(relay, 'native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setattr(relay, '_native_maintenance_artifact_refusal', lambda: None)
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    assert not relay.maybe_spawn_daemon('127.0.0.1', 12345, .02)
    error = capsys.readouterr().err
    assert error.count('spawn-pending.json') == 1
    assert 'a new start waits at least 915s more' in error
