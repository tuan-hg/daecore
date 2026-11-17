"""Queue lock faults preserve their cause and completion ownership."""
from __future__ import annotations

import errno
import logging
import os
import subprocess
import sys
import threading
import time

import pytest

from daecore.inference.execution import ModelScheduler, inference_request
from daecore.inference.failures import AcceleratorError


def denied():
    error = OSError(errno.EACCES, 'access denied')
    error.winerror = 5
    return error


@pytest.mark.parametrize('lock_name', ['control', 'native'])
def test_denied_queue_lock_is_a_fault_without_spending_the_wait_budget(monkeypatch, lock_name):
    from daecore._exclusive_lock import ExecutionQueueLockError

    gate = ModelScheduler()
    state = gate._state()
    original = getattr(state, f'_{lock_name}_lock')
    failure = denied()

    def fail(_fd):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(state, f'_{lock_name}_lock', fail)
        with inference_request(deadline=None) as budget:
            with pytest.raises(ExecutionQueueLockError) as caught, gate.hold():
                pytest.fail('a denied lock admitted native work')
            assert budget.wait_remaining == 2.0
    error = caught.value
    assert error.lock == lock_name
    assert (error.errno, error.winerror) == (errno.EACCES, 5)
    assert error.code == 'execution_queue_lock_failed'
    assert error.__cause__ is failure
    assert not isinstance(error, (TimeoutError, AcceleratorError))
    assert getattr(state, f'_{lock_name}_lock') is original
    assert gate.snapshot()['active'] is None
    with gate.hold():
        pass


def settled(gate):
    deadline = time.monotonic() + 5
    while True:
        state = gate.snapshot()
        if state['active'] is None and not state['waiting']:
            return
        assert time.monotonic() < deadline, 'completion was lost while its process stayed alive'
        time.sleep(.01)


@pytest.mark.parametrize('outcome', ['result', 'error'])
@pytest.mark.parametrize('quiet', [False, True])
def test_completion_fault_preserves_the_body_and_exclusion_until_repaired(monkeypatch, caplog, outcome, quiet):
    from daecore import read_posture
    from daecore._exclusive_lock import ExecutionQueueLockError, lock_contended, lock_operations
    from daecore.lifecycle_gate import lifecycle_control_dir
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'BACKGROUND_MODEL_HOLDS', rolling.RollingWindow())

    gate = ModelScheduler()
    state = gate._state()
    original = state._control_lock
    faulting = threading.Event()
    second_attempt = threading.Event()
    attempts = []
    unlocks = []
    registrations = []
    unlock_native = state._native_unlock
    register = state.register

    def native_unlock(fd):
        unlocks.append(fd)
        unlock_native(fd)

    def registering(**kwargs):
        registrations.append(True)
        return register(**kwargs)

    monkeypatch.setattr(state, '_native_unlock', native_unlock)
    monkeypatch.setattr(state, 'register', registering)

    def control(fd):
        if faulting.is_set():
            attempts.append(time.monotonic())
            if len(attempts) == 2:
                second_attempt.set()
            raise denied()
        original(fd)

    monkeypatch.setattr(state, '_control_lock', control)
    body_error = ValueError('body failed')

    def run():
        with read_posture.bind(object() if quiet else None), gate.hold():
            faulting.set()
            if outcome == 'error':
                raise body_error
            return 42

    try:
        if outcome == 'error':
            with pytest.raises(ValueError) as caught:
                run()
            assert caught.value is body_error
        else:
            assert run() == 42
        lock, unlock = lock_operations(exclusive=True)
        with (lifecycle_control_dir() / 'model-execution.lock').open('r+b') as stream:
            with pytest.raises(OSError) as held:
                lock(stream.fileno())
            assert lock_contended(held.value)
        with pytest.raises(ExecutionQueueLockError), gate.dispatch():
            pytest.fail('new work was registered behind a retained queue fault')
        assert registrations == [True] and unlocks == []
        holds = rolling.health_windows()['background_model_holds']
        assert holds['count'] == holds['unmeasured'] == int(not quiet)
        assert holds['p50_ms'] is None and holds['p95_ms'] is None
        assert second_attempt.wait(5)
        assert attempts[1] - attempts[0] >= 1.0
    finally:
        faulting.clear()
        settled(gate)
    with (lifecycle_control_dir() / 'model-execution.lock').open('r+b') as stream:
        lock(stream.fileno())
        unlock(stream.fileno())
    assert len(unlocks) == 1
    assert sum('Deferred model queue cleanup failed' in row.message for row in caplog.records) == int(not quiet)
    with gate.hold():
        pass


def test_cancellation_fault_is_retained_without_replacing_the_original_error(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    original = state._control_lock
    failure = ValueError('dispatch failed')

    def control(_fd):
        raise denied()

    try:
        with pytest.raises(ValueError) as caught, gate.dispatch():
            monkeypatch.setattr(state, '_control_lock', control)
            raise failure
        assert caught.value is failure
    finally:
        monkeypatch.setattr(state, '_control_lock', original)
        settled(gate)


@pytest.mark.parametrize('mode', ['hold', 'dispatch'])
def test_an_unlock_timeout_is_not_retried_as_completion_contention(monkeypatch, mode):
    gate = ModelScheduler()
    state = gate._state()
    unlock = state._control_unlock
    calls = []

    def failed_once(fd):
        unlock(fd)
        calls.append(fd)
        if len(calls) == 1:
            raise TimeoutError('unlock failed')

    with pytest.raises(TimeoutError, match='unlock failed'), getattr(gate, mode)():
        monkeypatch.setattr(state, '_control_unlock', failed_once)
    assert gate.snapshot()['active'] is None


def test_native_unlock_failure_never_certifies_a_complete_hold(monkeypatch):
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'BACKGROUND_MODEL_HOLDS', rolling.RollingWindow())
    gate = ModelScheduler()
    state = gate._state()
    unlock = state._native_unlock
    held = []

    def failed_unlock(fd):
        held.append(fd)
        raise TimeoutError('native unlock failed')

    try:
        with pytest.raises(TimeoutError, match='native unlock failed'), gate.hold():
            monkeypatch.setattr(state, '_native_unlock', failed_unlock)
        (entry,) = rolling.BACKGROUND_MODEL_HOLDS.entries()
        assert entry['duration_ms'] is None and entry['outcome'] == 'error'
    finally:
        if held:
            unlock(held[0])
        monkeypatch.setattr(state, '_native_unlock', unlock)
        settled(gate)


def test_a_child_retains_native_ownership_until_its_completion_is_repaired():
    from daecore._exclusive_lock import lock_contended, lock_operations
    from daecore.lifecycle_gate import lifecycle_control_dir
    from daecore.subprocesses import no_window_kwargs

    code = '''
import errno, sys, threading, time
from daecore.inference.execution import ModelScheduler
gate = ModelScheduler()
state = gate._state()
faulting = threading.Event()
lock = state._control_lock
def control(fd):
    if faulting.is_set():
        error = OSError(errno.EACCES, 'denied')
        error.winerror = 5
        raise error
    lock(fd)
state._control_lock = control
with gate.execute(sys.argv[1], quiet=True):
    faulting.set()
print('body returned', flush=True)
input()
faulting.clear()
until = time.monotonic() + 5
while (row := gate.snapshot()['active']) is not None and row['phase'] != 'finished':
    assert time.monotonic() < until
    time.sleep(.01)
print('finished', flush=True)
input()
'''
    gate = ModelScheduler()
    child = None
    try:
        with gate.dispatch() as ticket:
            child = subprocess.Popen([sys.executable, '-B', '-u', '-c', code, ticket.identity],
                                     env=dict(os.environ), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, **no_window_kwargs())
            assert child.stdout.readline().strip() == 'body returned'
        lock, unlock = lock_operations(exclusive=True)
        with (lifecycle_control_dir() / 'model-execution.lock').open('r+b') as stream:
            with pytest.raises(OSError) as held:
                lock(stream.fileno())
            assert lock_contended(held.value)
        child.stdin.write('\n')
        child.stdin.flush()
        assert child.stdout.readline().strip() == 'finished'
        settled(gate)
        assert child.poll() is None, 'process death must not hide lost completion'
        with gate.hold():
            pass
        child.stdin.write('\n')
        child.stdin.flush()
        assert child.wait(timeout=5) == 0
        assert child.stderr.read() == ''
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=5)


def test_a_broken_diagnostic_cannot_lose_faulted_cancellation(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    control = state._control_lock

    def denied_control(_fd):
        raise denied()

    def broken_log(*_args, **_kwargs):
        raise RuntimeError('logging failed')

    monkeypatch.setattr(logging.getLogger('daecore.inference.execution'), 'error', broken_log)
    try:
        with gate.dispatch():
            monkeypatch.setattr(state, '_control_lock', denied_control)
    finally:
        monkeypatch.setattr(state, '_control_lock', control)
        settled(gate)


def test_duplicate_cancellation_survives_thread_start_failure_and_settles_once(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    control, unlock = state._control_lock, state._control_unlock
    writes = []

    def deny_control(_fd):
        raise denied()

    def cannot_start(_thread):
        raise RuntimeError('no cleanup thread')

    def unlocked(fd):
        writes.append(fd)
        unlock(fd)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, 'start', cannot_start)
        with gate.dispatch() as ticket:
            patch.setattr(state, '_control_lock', deny_control)
        gate._complete(state, ticket.identity)
        patch.setattr(state, '_control_lock', control)
        patch.setattr(state, '_control_unlock', unlocked)
        gate._finish_completions()
    assert len(writes) == 1
    assert gate.snapshot()['active'] is None


def test_an_arrival_while_the_cleanup_runner_releases_cannot_lose_its_worker(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    runner = gate._completion_runner
    exiting, resume = threading.Event(), threading.Event()

    class PausedRelease:
        acquire = runner.acquire
        locked = runner.locked

        def release(self):
            if not exiting.is_set():
                exiting.set()
                assert resume.wait(5)
            runner.release()

    monkeypatch.setattr(gate, '_completion_runner', PausedRelease())

    def cancel():
        try:
            with gate.dispatch():
                state._threads.acquire()
        finally:
            state._threads.release()

    try:
        cancel()
        assert exiting.wait(3)
        cancel()
    finally:
        resume.set()
    settled(gate)
