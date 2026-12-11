"""Caller expiry stays control flow through local and isolated model owners."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from daecore.inference import execution
from daecore.inference.failures import AcceleratorError
from daecore.inference.sessions import model_worker as worker
from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline


def test_required_model_wait_uses_time_after_the_old_early_cutoff(monkeypatch):
    now = [time.perf_counter()]
    monkeypatch.setattr(execution, 'time', SimpleNamespace(perf_counter=lambda: now[0]))
    waited = []

    def available(*, timeout):
        if timeout == 0:
            return False
        waited.append(timeout)
        now[0] += min(timeout, 21.)
        return timeout >= 21.

    with execution.inference_request(deadline=now[0] + 30) as budget, execution.inference_wait('required'):
        execution.wait_for_availability(available, provider='CPUExecutionProvider', operation='embedding')
        assert budget.wait_remaining == 0
        assert waited == [pytest.approx(29.5)]


@pytest.mark.parametrize('owner', ['dependency', 'lock', 'scheduler'])
def test_bound_request_expiry_cannot_become_an_ordinary_model_failure(owner):
    deadline = RequestDeadline(time.perf_counter() - 1, .5)
    entered = []
    with bind_deadline(deadline), execution.inference_request(deadline=deadline.deadline), \
            execution.inference_wait('required'), pytest.raises(RequestDeadlineExceeded):
        if owner == 'dependency':
            execution.wait_for_availability(lambda **_kw: True, provider='CPUExecutionProvider', operation='embedding')
        else:
            context = (execution.request_lock(threading.RLock(), provider='CPUExecutionProvider') if owner == 'lock'
                       else execution.ModelScheduler().hold(provider='CPUExecutionProvider'))
            with context:
                entered.append(True)
    assert entered == []


def _deadline_worker(connection):
    connection.send({'kind': 'ready'})
    try:
        while True:
            message = connection.recv()
            if message.get('operation') == 'shutdown':
                return
            if message['operation'] == 'slow':
                time.sleep(.5)
            connection.send({'request_id': message['request_id'], 'ok': False,
                             **AcceleratorError('gpu_request_deadline',
                                                detail='original execution budget exhausted').to_payload(),
                             'error_type': 'AcceleratorError',
                             'admission_wait': 0., 'admission_seconds': 0., 'hold_seconds': None})
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


@pytest.mark.parametrize('operation', ['expired', 'slow'])
def test_worker_report_and_waiter_expiry_are_translated_in_the_caller(operation):
    client = worker._WorkerClient(worker_main=_deadline_worker)
    try:
        # Warm process creation separately; a loaded runner must not turn the
        # intended response-body test into an unrelated bootstrap timeout.
        with pytest.raises(AcceleratorError):
            client.request('warm', {}, timeout_sec=5, start=True)
        deadline = RequestDeadline(time.perf_counter(), .65 if operation == 'slow' else 5.)
        with bind_deadline(deadline), execution.inference_request(deadline=deadline.deadline), \
                execution.inference_wait('required'), pytest.raises(RequestDeadlineExceeded):
            client.request(operation, {}, timeout_sec=5, start=False)
    finally:
        client.shutdown()


@pytest.mark.parametrize('operation', ['expired', 'slow'])
def test_a_declining_caller_gets_its_own_limit_back_from_the_worker_while_the_call_has_time(operation):
    """The same worker report and waiter expiry inside a declining scope, with the call's own deadline still
    ahead: the caller receives its caller-limit error, keeping the time to reply, and the worker carries on."""
    client = worker._WorkerClient(worker_main=_deadline_worker)
    try:
        with pytest.raises(AcceleratorError):
            client.request('warm', {}, timeout_sec=5, start=True)
        now = time.perf_counter()
        model_deadline = now + (.65 if operation == 'slow' else 5.)
        with bind_deadline(RequestDeadline(now, 30.)), execution.inference_request(deadline=model_deadline), \
                execution.inference_wait('required'), execution.declining(), \
                pytest.raises(AcceleratorError) as declined:
            client.request(operation, {}, timeout_sec=5, start=False)
        assert declined.value.code == 'gpu_request_deadline' and declined.value.caller_limit
    finally:
        client.shutdown()


def test_a_declining_scope_keeps_a_run_out_wait_the_callers_limit_until_the_call_itself_expires():
    """Optional work, such as reranking, gives up when its model wait runs out and the call keeps what it has.
    The call's own expiry still ends the call, inside the scope as outside it."""
    error = AcceleratorError('gpu_request_deadline', provider='CPUExecutionProvider', operation='run_session')
    now = time.perf_counter()
    with bind_deadline(RequestDeadline(now, 30.0)):
        assert isinstance(execution.request_failure(error), RequestDeadlineExceeded)
        with execution.declining():
            assert execution.request_failure(error) is error and error.caller_limit
    with bind_deadline(RequestDeadline(now - 1.0, 0.5)), execution.declining():
        assert isinstance(execution.request_failure(error), RequestDeadlineExceeded)
