"""Startup evidence is an observation, never proof of a serving endpoint."""
from __future__ import annotations

import json
import os

import pytest

from daecore import lifecycle_gate
from daecore.daemon.status import build_snapshot
from daecore.relay_support import processes, spawn_tracking, startup_files


@pytest.fixture
def home(tmp_path, monkeypatch):
    result = tmp_path / 'home'
    result.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(result))
    monkeypatch.setattr('daecore.relay_support.identity.urlopen', lambda *_a, **_kw: pytest.fail('unserved startup probed HTTP'))
    return result


@pytest.mark.parametrize('mode', list(lifecycle_gate.LifecycleMode))
def test_only_a_verified_startup_lease_reports_starting(home, mode):
    attempt = lifecycle_gate.acquire_lifecycle_lease(mode, operation='test startup observation')
    assert attempt.lease is not None
    active_bytes = attempt.lease.path.read_bytes()
    try:
        snapshot = build_snapshot(daecore_home=home)
        assert snapshot.get('starting', False) is (mode is lifecycle_gate.LifecycleMode.STARTUP)
        assert snapshot['alive'] is False
        assert snapshot['host'] is snapshot['port'] is snapshot['readiness'] is None
    finally:
        attempt.lease.release()
    # Even metadata left in the active shape cannot outlive the OS lease.
    attempt.lease.path.write_bytes(active_bytes)
    assert build_snapshot(daecore_home=home).get('starting', False) is False


def test_unverified_lease_metadata_cannot_report_starting(home, monkeypatch):
    attempt = lifecycle_gate.acquire_lifecycle_lease(lifecycle_gate.LifecycleMode.STARTUP, operation='test startup')
    assert attempt.lease is not None
    try:
        monkeypatch.setattr(lifecycle_gate, 'process_start_identity', lambda _pid: None)
        snapshot = build_snapshot(daecore_home=home)
        assert snapshot.get('starting', False) is False
        assert snapshot['alive'] is False
    finally:
        attempt.lease.release()


@pytest.mark.parametrize('observed', ['same', 'reused', 'unobservable', 'gone'])
def test_pending_start_requires_a_live_process_incarnation_and_never_adopts_it(home, monkeypatch, observed):
    attempt = spawn_tracking.DaemonSpawnAttempt({})
    attempt.reserve()
    paths = [attempt.path, attempt.state_path, attempt.pending_path]
    before = {path: path.read_bytes() for path in paths}
    real_identity = processes.process_start_token(os.getpid())
    assert real_identity
    token = {'same': real_identity, 'reused': 'another-incarnation', 'unobservable': None, 'gone': ''}[observed]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(processes, 'process_start_token', lambda _pid: token)
            snapshot = build_snapshot(daecore_home=home)
        assert snapshot.get('starting', False) is (observed == 'same')
        assert snapshot['alive'] is False
        assert snapshot['pid'] is snapshot['host'] is snapshot['port'] is None
        assert {path: path.read_bytes() for path in paths} == before
    finally:
        attempt.close()


@pytest.mark.parametrize('damaged', [False, True])
def test_stale_or_damaged_pending_bytes_cannot_invent_a_start(home, damaged):
    path = startup_files.lifecycle_control_dir(home) / 'spawn-pending.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = '{broken' if damaged else json.dumps({
        'attempt': 'a' * 32, 'owner': {'pid': os.getpid(), 'start': 'stale-incarnation'},
        'written_at': 1, 'startup_allowance_sec': 915,
    })
    path.write_text(payload, encoding='utf-8')
    before = path.read_bytes()
    snapshot = build_snapshot(daecore_home=home)
    assert snapshot.get('starting', False) is snapshot['alive'] is False
    assert path.read_bytes() == before


def test_a_live_pending_child_is_observed_after_its_spawner_exits(home):
    attempt = spawn_tracking.DaemonSpawnAttempt({})
    attempt.reserve()
    pending_bytes, state_bytes = attempt.pending_path.read_bytes(), attempt.state_path.read_bytes()
    try:
        pending = json.loads(pending_bytes)
        pending['owner']['start'] = 'an-exited-process'
        attempt.pending_path.write_text(json.dumps(pending), encoding='utf-8')
        state = json.loads(state_bytes)
        state['owner'] = pending['owner']
        state['children'] = [{'pid': os.getpid(), 'start': processes.process_start_token(os.getpid())}]
        attempt.state_path.write_text(json.dumps(state), encoding='utf-8')
        snapshot = build_snapshot(daecore_home=home)
        assert snapshot.get('starting', False) is True
        assert snapshot['alive'] is False and snapshot['pid'] is None
    finally:
        # Restore the no-child fixture before the real settlement owner closes.
        attempt.pending_path.write_bytes(pending_bytes)
        attempt.state_path.write_bytes(state_bytes)
        attempt.close()


@pytest.mark.parametrize('terminal', ['settled', 'cancelled'])
def test_a_finished_attempt_is_not_starting_even_while_its_owner_lives(home, terminal):
    attempt = spawn_tracking.DaemonSpawnAttempt({})
    attempt.reserve()
    try:
        state = json.loads(attempt.state_path.read_bytes())
        state[terminal] = True
        attempt.state_path.write_text(json.dumps(state), encoding='utf-8')
        assert build_snapshot(daecore_home=home).get('starting', False) is False
    finally:
        attempt.close()


def test_starting_observation_reaches_system_status_without_an_endpoint(home):
    from daecore.status.snapshot import build_status_snapshot

    attempt = lifecycle_gate.acquire_lifecycle_lease(lifecycle_gate.LifecycleMode.STARTUP, operation='test startup')
    assert attempt.lease is not None
    try:
        status = build_status_snapshot(requested_root=home)
        assert status.daemon.state == 'starting'
        assert status.daemon.host is status.daemon.port is None
        assert status.daemon.recall_ready is None
    finally:
        attempt.lease.release()
