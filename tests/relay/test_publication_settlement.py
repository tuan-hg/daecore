"""Publication and child settlement share one OS-held authority."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from daecore.daemon import pidfile
from tests._helpers.processes import assert_stopped, require_breakaway
from tests._helpers.renames import lands_at
from tests.relay._settlement_trace import traced_settlement
from tests.relay._support import load_relay


@pytest.fixture
def attempt(tmp_path, monkeypatch):
    require_breakaway()
    relay = load_relay('relay_publication_settlement')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    accepted, monitor = relay.spawn_daemon_process(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)'],
        env=dict(os.environ), cwd=None, boot_log=None,
    )
    assert accepted
    try:
        yield relay, monitor, tmp_path
    finally:
        if monitor.process.poll() is None:
            monitor.process.kill()
        monitor.process.wait(timeout=5)
        monitor.close()


def _publication_held(path):
    with path.with_name(f'.{path.name}.publish.lock').open('a+') as stream:
        try:
            if os.name == 'nt':
                import msvcrt

                stream.seek(0xFFFFFFFE)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
    return False


@pytest.mark.parametrize('expiry', [False, True])
def test_publication_cannot_enter_between_decision_and_stop(attempt, monkeypatch, expiry):
    relay, monitor, home = attempt
    path = home / 'daemon.pid'
    attempted, published = threading.Event(), threading.Event()
    workers = []
    acquired = []
    if os.name == 'nt':
        import msvcrt as locks
        operation = 'locking'
    else:
        import fcntl as locks
        operation = 'flock'
    native_lock = getattr(locks, operation)

    def observe_acquisition(*args, **kwargs):
        watching = threading.current_thread() in workers
        try:
            result = native_lock(*args, **kwargs)
        except OSError:
            if watching:
                acquired.append(False)
                attempted.set()
            raise
        if watching:
            acquired.append(True)
            attempted.set()
        return result

    monkeypatch.setattr(locks, operation, observe_acquisition)

    def publish():
        pidfile.write_pidfile(path, {'schema': 3, 'pid': monitor.pid, 'started_at': time.time()})
        published.set()

    protection = relay._spawn_children_protection

    def checked(*args):
        result = protection(*args)
        assert result is False
        if not workers:
            worker = threading.Thread(target=publish)
            workers.append(worker)
            worker.start()
            assert attempted.wait(2)
            if acquired[0]:
                assert published.wait(2)
        return result

    stop = relay._stop_spawn_process

    def stop_under_publication_lock(*args, **kwargs):
        assert _publication_held(path), 'settlement has no publication lock'
        assert not published.is_set(), 'child published between the decision and stop'
        return stop(*args, **kwargs)

    monkeypatch.setattr(relay, '_spawn_children_protection', checked)
    monkeypatch.setattr(relay, '_stop_spawn_process', stop_under_publication_lock)
    if expiry:
        state = json.loads(monitor.state_path.read_text())
        state['schema'] = -1
        monitor.state_path.write_text(json.dumps(state))
        pending = json.loads(monitor.pending_path.read_text())
        pending['owner']['start'] = 'exited-owner'
        pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
        monitor.pending_path.write_text(json.dumps(pending))
    try:
        settled, account = traced_settlement(
            relay, monitor, (lambda: relay.settle_pending_spawn(home)) if expiry else monitor.finish,
        )
        assert settled, account
        assert_stopped(monitor.process)
    finally:
        for worker in workers:
            worker.join(3)
        monkeypatch.setattr(relay, '_spawn_children_protection', protection)
        monkeypatch.setattr(relay, '_stop_spawn_process', stop)


def test_publication_owner_blocks_settlement_and_keeps_its_child(attempt, monkeypatch):
    relay, monitor, home = attempt
    entered, release = threading.Event(), threading.Event()
    publish = os.replace
    path = home / 'daemon.pid'

    def paused(source, target, **directories):
        if lands_at(target, path, **directories):
            entered.set()
            assert release.wait(5)
        return publish(source, target, **directories)

    monkeypatch.setattr(os, 'replace', paused)
    worker = threading.Thread(target=lambda: pidfile.write_pidfile(
        path, {'schema': 3, 'pid': monitor.pid, 'started_at': time.time()},
    ))
    worker.start()
    try:
        assert entered.wait(2)
        assert _publication_held(path)
        assert not monitor.finish()
        assert monitor.process.poll() is None
    finally:
        release.set()
        worker.join(3)


def test_expiry_uses_the_recorded_childs_home_after_the_caller_moves(attempt):
    relay, monitor, home = attempt
    pidfile.write_pidfile(home / 'daemon.pid', {
        'schema': 3, 'pid': monitor.pid,
        'process_start_token': relay.process_start_token(monitor.pid),
    })
    state = json.loads(monitor.state_path.read_text())
    state['schema'] = -1
    monitor.state_path.write_text(json.dumps(state))
    pending = json.loads(monitor.pending_path.read_text())
    pending['owner']['start'] = 'exited-owner'
    pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
    monitor.pending_path.write_text(json.dumps(pending))
    other = home / 'another-home'
    other.mkdir()
    assert relay.settle_pending_spawn(other)
    assert monitor.process.poll() is None


@pytest.mark.parametrize('expiry', [False, True])
@pytest.mark.parametrize('clock_step', [-3600, 3600])
def test_clock_changes_cannot_stop_a_published_child(attempt, expiry, clock_step):
    relay, monitor, home = attempt
    pidfile.write_pidfile(home / 'daemon.pid', {
        'schema': relay.PIDFILE_SCHEMA,
        'pid': monitor.pid,
        'started_at': time.time() + clock_step,
        'process_start_token': relay.process_start_token(monitor.pid),
    })
    if expiry:
        state = json.loads(monitor.state_path.read_text())
        state['schema'] = -1
        monitor.state_path.write_text(json.dumps(state))
        pending = json.loads(monitor.pending_path.read_text())
        pending['owner']['start'] = 'exited-owner'
        pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
        monitor.pending_path.write_text(json.dumps(pending))
    assert (relay.settle_pending_spawn(home) if expiry else monitor.finish())
    assert monitor.process.poll() is None
    assert not monitor.pending_path.exists()


@pytest.mark.parametrize('record', [{'pid': 'bad', 'start': 'bad'}, {'pid': 1, 'start': {}}])
def test_expiry_never_sends_malformed_child_identities_to_native_census(attempt, monkeypatch, record):
    relay, monitor, home = attempt
    state = json.loads(monitor.state_path.read_text())
    state.update(schema=-1, children=[record])
    monitor.state_path.write_text(json.dumps(state))
    pending = json.loads(monitor.pending_path.read_text())
    pending['owner']['start'] = 'exited-owner'
    pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
    monitor.pending_path.write_text(json.dumps(pending))
    monkeypatch.setattr(relay, '_spawn_descendants', lambda *_a, **_k: pytest.fail('unverified identity reached native census'))
    assert relay.settle_pending_spawn(home)
    assert monitor.process.poll() is None


@pytest.mark.parametrize('stamp', [
    'previous', 'current', 'missing', 'invalid', 'empty', 'non-string',
    'noncanonical', 'overflow', 'unknown-incarnation',
])
def test_only_this_incarnations_publication_releases_custody(attempt, monkeypatch, stamp):
    relay, monitor, home = attempt
    token = relay.process_start_token(monitor.pid)
    prefix, separator, ticks = token.rpartition(':')
    record = {'schema': 3, 'pid': monitor.pid, 'started_at': 1}
    if stamp != 'missing':
        record['process_start_token'] = {
            'invalid': 'not-a-native-token', 'empty': '', 'non-string': {},
            'noncanonical': prefix + separator + '01',
            'overflow': prefix + separator + '18446744073709551616',
        }.get(stamp, token)
    if stamp == 'previous':
        record['process_start_token'] = prefix + separator + str(int(ticks) - 1)
    if stamp == 'unknown-incarnation':
        identity = relay.process_start_token
        monkeypatch.setattr(relay, 'process_start_token', lambda pid: None if pid == monitor.pid else identity(pid))
    pidfile.write_pidfile(home / 'daemon.pid', record)
    result = monitor.finish()
    assert result is (stamp in {'previous', 'current'})
    assert (monitor.process.poll() is None) is (stamp != 'previous')
    assert monitor.pending_path.exists() is (stamp not in {'previous', 'current'})


@pytest.mark.parametrize('expiry', [False, True])
def test_tokenless_publication_keeps_custody_until_the_child_exits(attempt, expiry):
    relay, monitor, home = attempt
    pidfile.write_pidfile(home / 'daemon.pid', {
        'schema': 3, 'pid': monitor.pid, 'started_at': 1,
    })
    if expiry:
        state = json.loads(monitor.state_path.read_text())
        state['schema'] = -1
        monitor.state_path.write_text(json.dumps(state))
        pending = json.loads(monitor.pending_path.read_text())
        pending['owner']['start'] = 'exited-owner'
        pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
        monitor.pending_path.write_text(json.dumps(pending))
    settle = (lambda: relay.settle_pending_spawn(home)) if expiry else monitor.finish
    assert not settle()
    assert monitor.process.poll() is None and monitor.pending_path.exists()
    monitor.process.terminate()
    monitor.process.wait(timeout=5)
    settled, account = traced_settlement(relay, monitor, settle)
    assert settled, account
    assert not monitor.pending_path.exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction and overlapping handle locks')
@pytest.mark.parametrize('alias', ['parent-traversal', 'junction'])
def test_expired_reservation_deduplicates_dispatch_lock_identity(tmp_path, monkeypatch, alias):
    import _winapi

    relay = load_relay('relay_dispatch_alias')
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monitor = relay.DaemonSpawnAttempt({})
    monitor.reserve()
    if alias == 'junction':
        link = tmp_path / 'alias'
        _winapi.CreateJunction(str(home), str(link))
        reference = link / 'relay' / monitor.path.name
    else:
        reference = home / 'relay' / '..' / 'relay' / monitor.path.name
    assert os.path.samefile(reference.parent, monitor.path.parent)
    # These really are two Windows handles on the same locked byte.
    with relay.DaemonSpawnAttempt._locked(monitor.path.parent):
        with pytest.raises(OSError):
            with relay.DaemonSpawnAttempt._locked(reference.parent):
                pytest.fail('overlapping handle unexpectedly acquired the dispatch lock')
    pending = json.loads(monitor.pending_path.read_text())
    pending.update(path=str(reference), written_at=time.time() - relay.SPAWN_RECOVERY_WAIT_SEC - 1)
    pending['owner']['start'] = 'exited-owner'
    monitor.pending_path.write_text(json.dumps(pending))
    monitor.state_path.unlink()
    assert relay.settle_pending_spawn(home)
    assert not monitor.pending_path.exists()


def test_publication_protocol_matches_the_existing_exclusive_lock(tmp_path):
    from daecore._exclusive_lock import LockHeldError, acquire_exclusive

    relay = load_relay('relay_publication_protocol')
    path = tmp_path / 'daemon.pid'
    lock = path.with_name('.daemon.pid.publish.lock')
    with relay.pidfile_publication_lock(path):
        with pytest.raises(LockHeldError):
            with acquire_exclusive(lock):
                pytest.fail('publisher bypassed settlement')
    with acquire_exclusive(lock):
        with pytest.raises(OSError):
            with relay.pidfile_publication_lock(path):
                pytest.fail('settlement bypassed publisher')


@pytest.mark.skipif(os.name != 'nt', reason='Windows redirector descendants')
def test_expiry_discovers_a_published_descendant_before_stopping_its_parent(attempt, monkeypatch):
    relay, monitor, home = attempt
    child = subprocess.Popen(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)'],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    record = {'pid': child.pid, 'start': relay.process_start_token(child.pid)}
    try:
        pidfile.write_pidfile(home / 'daemon.pid', {
            'schema': 3, 'pid': child.pid, 'process_start_token': record['start'],
        })
        monkeypatch.setattr(relay, '_spawn_descendants', lambda root, **_k: [record] if root['pid'] == monitor.pid else [])
        state = json.loads(monitor.state_path.read_text())
        state['schema'] = -1
        monitor.state_path.write_text(json.dumps(state))
        pending = json.loads(monitor.pending_path.read_text())
        pending['owner']['start'] = 'exited-owner'
        pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1
        monitor.pending_path.write_text(json.dumps(pending))
        assert relay.settle_pending_spawn(home)
        assert monitor.process.poll() is None and child.poll() is None
        assert not monitor.pending_path.exists()
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
