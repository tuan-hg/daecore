"""Queue failures cross the worker boundary without becoming provider faults."""
from __future__ import annotations

import errno
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference import execution
from daecore.inference.execution import ModelScheduler
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process


@contextmanager
def dispatcher(client):
    try:
        yield client
    finally:
        if (thread := client._io_thread) is not None:
            client._calls.put(None)
            thread.join(timeout=3)
            assert not thread.is_alive()


def test_worker_and_parent_preserve_the_queue_fault(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    error = OSError(errno.EACCES, 'denied')
    error.winerror = 5

    def deny(_fd):
        raise error

    monkeypatch.setattr(execution, 'MODEL_SCHEDULER', gate)
    monkeypatch.setattr(state, '_native_lock', deny)
    connection = Mock()
    with gate.dispatch() as ticket:
        connection.recv.side_effect = [
            {'request_id': 1, 'operation': 'unused',
             'admission': None, 'ticket': ticket.identity, 'quiet': True},
            EOFError(),
        ]
        worker_process.serve(connection)
    response = connection.send.call_args_list[1].args[0]
    assert response['fault_kind'] == 'queue'
    assert response['code'] == 'execution_queue_lock_failed'
    assert response['queue_fault'] == {'lock': 'native', 'errno': 13, 'winerror': 5}

    client = worker._WorkerClient(worker_main=worker_process.serve)
    client._process = SimpleNamespace(is_alive=lambda: True)
    client._connection = Mock()
    client._connection.poll.return_value = True
    client._connection.recv.return_value = response
    with dispatcher(client), pytest.raises(ExecutionQueueLockError) as caught:
        client.request('unused', {}, timeout_sec=2, start=False, provider='CUDAExecutionProvider', quiet=True)
    assert (caught.value.lock, caught.value.errno, caught.value.winerror) == ('native', 13, 5)
    assert client._connection.send.call_args.args[0]['quiet'] is True
    assert client._process.is_alive()


@pytest.mark.parametrize('facts', [
    {'lock': 'control', 'errno': True, 'winerror': None},
    {'lock': 'unknown', 'errno': 13, 'winerror': 5},
    {'lock': 'control', 'errno': 13},
    {'lock': 'control', 'errno': 13, 'winerror': 5, 'extra': 0},
])
def test_queue_fault_facts_are_validated(facts):
    with pytest.raises(ValueError):
        ExecutionQueueLockError.from_payload(facts)


def test_worker_refuses_invalid_admission_before_dispatch():
    connection = Mock()
    connection.recv.side_effect = [
        {'request_id': 1, 'operation': 'unused', 'ticket': 'ticket',
         'admission': {'deadline': None, 'wait_remaining': -1, 'wait_policy': 'allowance'}},
        EOFError(),
    ]
    worker_process.serve(connection)
    assert connection.send.call_args_list[0].args[0] == {'kind': 'ready'}
    assert connection.send.call_args_list[1].args[0]['detail'] == 'Model worker request has invalid admission limits'


@pytest.mark.parametrize('fields', [
    {'ok': True, 'fault_kind': 'queue', 'queue_fault': {'lock': 'control', 'errno': 13, 'winerror': 5}},
    {'ok': False, 'fault_kind': 'retryable'},
])
def test_parent_rejects_inconsistent_queue_fault_fields(monkeypatch, fields):
    client = worker._WorkerClient(worker_main=worker_process.serve)
    client._process = SimpleNamespace(is_alive=lambda: True)
    client._connection = Mock()
    client._connection.poll.return_value = True
    client._connection.recv.return_value = {
        'request_id': 1, 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.,
        'code': 'execution_queue_lock_failed', **fields,
    }
    discard = Mock()
    monkeypatch.setattr(client, '_discard_locked', discard)
    with dispatcher(client), pytest.raises(worker.ModelWorkerError, match='invalid queue fault'):
        client.request('unused', {}, timeout_sec=2, start=False, provider='CUDAExecutionProvider')
    discard.assert_called_once_with(terminate=True)


@pytest.mark.parametrize('quiet', [False, True])
def test_session_release_retains_allocation_and_reports_the_queue_fault(monkeypatch, caplog, quiet):
    client = worker._WorkerClient(worker_main=worker_process.serve)
    request = client.request
    repair = threading.Event()
    failed = threading.Event()
    attempts = []
    allocation = {'old'}
    fault = ExecutionQueueLockError('control', errno.EACCES, 5)

    def release_or_request(operation, *args, **kwargs):
        if operation != 'release_session':
            return request(operation, *args, **kwargs)
        attempts.append(time.monotonic())
        if not repair.is_set():
            failed.set()
            raise fault
        allocation.remove('old')
        return None, 7

    monkeypatch.setattr(client, 'request', release_or_request)
    retired = Mock()
    monkeypatch.setattr(client, '_dispatch_failure', retired)
    from daecore import read_posture

    try:
        with read_posture.bind(object() if quiet else None):
            client.release('release_session', {'session_id': 'old'}, generation=7)
        assert failed.wait(2)
        assert not client._released.wait(.05)
        assert allocation == {'old'}
        with pytest.raises(ExecutionQueueLockError) as caught:
            client.request('create_session', {}, start=True, timeout_sec=2)
        assert (caught.value.errno, caught.value.winerror) == (13, 5)
    finally:
        repair.set()
        assert client._released.wait(4)
    assert not allocation and len(attempts) >= 2
    assert attempts[1] - attempts[0] >= 1.0
    retired.assert_not_called()
    assert sum('Deferred model queue cleanup failed' in row.message for row in caplog.records) == int(not quiet)


@pytest.mark.parametrize('start_failure', [False, True])
def test_abandoned_allocation_moves_to_retained_release_after_a_queue_fault(monkeypatch, start_failure):
    client = worker._WorkerClient(worker_main=worker_process.serve)
    allocation = {'new'}
    fault = ExecutionQueueLockError('control', errno.EACCES, 5)
    calls = []
    policies = []

    def execute(call):
        calls.append(call.operation)
        policies.append(call.quiet)
        if call.operation == 'create_session':
            return {}, 7
        raise fault

    def release(operation, payload, **kwargs):
        assert operation == 'release_session' and kwargs['generation'] == 7
        allocation.remove(payload['session_id'])
        return None, 7

    monkeypatch.setattr(client, '_execute_locked', execute)
    request = client.request
    monkeypatch.setattr(client, 'request', release)
    retired = Mock()
    monkeypatch.setattr(client, '_dispatch_failure', retired)
    start = threading.Thread.start

    def no_cleanup_thread(thread):
        if thread.name == 'daecore-model-release':
            raise RuntimeError('no cleanup thread')
        start(thread)

    if start_failure:
        monkeypatch.setattr(threading.Thread, 'start', no_cleanup_thread)
    call = SimpleNamespace(operation='create_session', payload={'session_id': 'new'},
                           provider='CUDAExecutionProvider', ticket='ticket', quiet=True,
                           abandoned=True, lock=threading.Lock(), done=threading.Event())
    lease = Mock()
    client._calls.put((call, lease))
    client._calls.put(None)
    client._drain_calls()
    assert not client._released.is_set(), 'an undelivered allocation lost its release obligation'
    retired.assert_not_called()
    if start_failure:
        with pytest.raises(ExecutionQueueLockError):
            request('create_session', {}, timeout_sec=2, start=True)
        monkeypatch.setattr(threading.Thread, 'start', start)
        client._drain_releases()
    assert client._released.wait(4)
    assert allocation == set()
    assert calls == ['create_session', 'release_session']
    assert policies == [True, True]
    lease.release.assert_called_once()


def test_interrupted_delivery_keeps_the_release_diagnostic_policy(monkeypatch):
    client = worker._WorkerClient(worker_main=worker_process.serve)
    client._io_thread = SimpleNamespace(is_alive=lambda: True)

    def complete(entry):
        call, lease = entry
        call.result = ({}, 7)
        call.done.set()
        call.done.wait = Mock(side_effect=KeyboardInterrupt)
        lease.release()

    client._calls = SimpleNamespace(put=complete)
    release = Mock()
    monkeypatch.setattr(client, 'release', release)
    with pytest.raises(KeyboardInterrupt):
        client.request('create_session', {'session_id': 'new'}, timeout_sec=2, start=True, quiet=True)
    release.assert_called_once_with('release_session', {'session_id': 'new'}, generation=7, quiet=True)


@pytest.mark.parametrize('quiet', [False, True])
@pytest.mark.parametrize('outcome', ['result', 'error'])
def test_worker_preserves_body_outcome_and_its_cleanup_diagnostic_policy(monkeypatch, caplog, quiet, outcome):
    gate = ModelScheduler()
    state = gate._state()
    original = state._control_lock

    def deny(_fd):
        error = OSError(errno.EACCES, 'denied')
        error.winerror = 5
        raise error

    def body(*_args, **_kwargs):
        monkeypatch.setattr(state, '_control_lock', deny)
        if outcome == 'error':
            raise ValueError('body failure')
        return 42

    monkeypatch.setattr(execution, 'MODEL_SCHEDULER', gate)
    monkeypatch.setattr(worker_process, 'handle_request', body)
    connection = Mock()
    try:
        with gate.dispatch() as ticket:
            connection.recv.side_effect = [
                {'request_id': 1, 'operation': 'echo', 'admission': None,
                 'ticket': ticket.identity, 'quiet': quiet}, EOFError(),
            ]
            worker_process.serve(connection)
        reply = connection.send.call_args_list[1].args[0]
        if outcome == 'result':
            assert reply['ok'] is True and reply['result'] == 42
        else:
            assert reply['ok'] is False and reply['error_type'] == 'ValueError'
            assert reply['detail'] == 'body failure'
        assert sum('Deferred model queue cleanup failed' in row.message for row in caplog.records) == int(not quiet)
    finally:
        monkeypatch.setattr(state, '_control_lock', original)
        deadline = time.monotonic() + 5
        while gate.snapshot()['active'] is not None:
            assert time.monotonic() < deadline
            time.sleep(.01)
