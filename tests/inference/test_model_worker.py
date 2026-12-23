"""The service side of a model process: its start, its deadlines, its failures and its queued releases."""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from daecore.inference import execution
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from tests._helpers.model_workers import delayed_after_ready, echo_after_ready, hang_after_ready


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker creation flags')
def test_worker_start_uses_windowless_spawn_policy(monkeypatch):
    import _winapi
    import subprocess

    events = []
    def start(*args):
        events.append(args[5])
        raise OSError('mocked worker start')

    monkeypatch.setattr(_winapi, 'CreateProcess', start)
    client = worker._WorkerClient(worker_main=worker_process.serve)
    with pytest.raises(worker.ModelWorkerError, match='mocked worker start'):
        client._start_locked(deadline=time.perf_counter() + 1)
    assert events == [subprocess.CREATE_NO_WINDOW]


def _crash_after_ready(connection) -> None:
    connection.send({"kind": "ready"})
    connection.recv()
    os._exit(37)


def test_native_child_crash_becomes_a_parent_exception() -> None:
    client = worker._WorkerClient(
        worker_main=_crash_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        with pytest.raises(worker.ModelWorkerCrashed) as exc_info:
            client.request(
                "run_session",
                {},
                timeout_sec=5.0,
                start=True,
            )
    finally:
        client.shutdown()

    assert exc_info.value.operation == "run_session"
    assert exc_info.value.exit_code == 37


def test_unresponsive_child_is_terminated_at_an_explicit_boundary() -> None:
    client = worker._WorkerClient(
        worker_main=hang_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        # Start first so the operation deadline tests a hung native call,
        # independently of Windows process startup time.
        client._start_locked(deadline=time.perf_counter() + 5.)
        with pytest.raises(worker.ModelWorkerError) as caught:
            client.request(
                "embed",
                {},
                timeout_sec=0.05,
                start=True,
            )
        assert caught.value.code == 'gpu_execution_timeout'
    finally:
        client.shutdown()


def test_stale_proxy_does_not_discard_the_restarted_worker() -> None:
    client = worker._WorkerClient(
        worker_main=echo_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        _result, generation = client.request(
            "first",
            {},
            timeout_sec=5.0,
            start=True,
        )
        process = client._process
        client._generation += 1

        with pytest.raises(worker.ModelWorkerCrashed):
            client.request(
                "stale",
                {},
                timeout_sec=5.0,
                start=False,
                generation=generation,
            )

        assert client._process is process
        assert process is not None and process.is_alive()
    finally:
        client.shutdown()


def _invalid_admission_wait_after_ready(connection):
    connection.send({'kind': 'ready'})
    message = connection.recv()
    connection.send({'request_id': message['request_id'],
                     'ok': True, 'result': None, 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.,
                     message['bad_field']: message['bad_value']})
    connection.recv()  # stay alive until the parent retires the invalid owner


@pytest.mark.parametrize('field, spent', [
    *(('admission_wait', value) for value in [None, -1, True, float('nan'), float('inf'), 10 ** 400, .2]),
    # Elapsed admission may exceed the allowance, but never be malformed.
    *(('admission_seconds', value) for value in [None, -1, True, float('nan'), float('inf'), 10 ** 400]),
])
def test_parent_rejects_invalid_worker_wait_accounting(field, spent):
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_invalid_admission_wait_after_ready)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        child = client._process
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .1
            with pytest.raises(worker.ModelWorkerError, match='invalid admission wait'):
                client.request('run', {'bad_field': field, 'bad_value': spent}, timeout_sec=5, start=False)
        child.join(2)
        assert not child.is_alive()
        assert execution.MODEL_SCHEDULER.snapshot()['active'] is None
    finally:
        client.shutdown()


def _stuck_before_read(connection):
    connection.send({'kind': 'ready'})
    time.sleep(60)


def test_deadline_also_interrupts_a_pipe_send_and_allows_a_fresh_worker():
    import gc

    client = worker._WorkerClient(worker_main=_stuck_before_read, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        child = client._process
        with pytest.raises(worker.ModelWorkerError) as caught:
            client.request('run_session', {'large_feed': bytes(2 << 20)}, timeout_sec=.05, start=False)
        assert caught.value.code == 'gpu_execution_timeout'
        child.join(timeout=2)
        assert not child.is_alive()
        client._worker_main = echo_after_ready
        result, _ = client.request('recovered', {}, timeout_sec=5., start=True)
        assert result == 'recovered' and client._process.pid != child.pid
    finally:
        client.shutdown()
    # Collect the failed send and its retained traceback. Merely observing
    # the timeout missed a later native crash in interrupted Windows pipe I/O.
    del client, caught
    gc.collect()


def _release_order_after_ready(connection):
    connection.send({'kind': 'ready'})
    operations = []
    while True:
        message = connection.recv()
        if message['operation'] == 'shutdown':
            return
        operations.append(message['operation'])
        connection.send({'request_id': message['request_id'],
                         'ok': True, 'result': list(operations), 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.})


def test_session_release_survives_an_expired_request_and_precedes_replacement(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_release_order_after_ready, start_timeout_sec=5.)
    started, allow = threading.Event(), threading.Event()
    drain = client._drain_releases

    def delayed_release():
        started.set()
        assert allow.wait(30)
        drain()

    monkeypatch.setattr(client, '_drain_releases', delayed_release)
    try:
        _, generation = client.request('ready', {}, timeout_sec=5., start=True)
        with inference_request(deadline=time.perf_counter() - 1):
            client.release('release_session', {'session_id': 'released'}, generation=generation)
        assert started.wait(30)
        with ThreadPoolExecutor(max_workers=1) as pool:
            replacement = pool.submit(client.request, 'create_session', {}, timeout_sec=5., start=True)
            time.sleep(.02)
            assert not replacement.done(), 'new allocation must wait for the old allocation to be released'
            allow.set()
            assert replacement.result(timeout=30)[0] == ['ready', 'release_session', 'create_session']
        assert not client._releases
    finally:
        allow.set()
        client.shutdown()


def test_caller_expiry_preserves_started_work_and_other_resident_sessions():
    from daecore.inference.execution import inference_request

    finish = get_context('spawn').Event()
    client = worker._WorkerClient(worker_main=partial(delayed_after_ready, hold=finish), start_timeout_sec=5.)
    try:
        _, generation = client.request('resident', {}, timeout_sec=30., start=True)
        process = client._process
        with inference_request(deadline=time.perf_counter() + execution.RESPONSE_RESERVE_SECONDS + 2):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('run_session', {}, timeout_sec=30., start=False, provider='CUDAExecutionProvider')
        # The worker holds this operation until `finish`, so the caller came back without it.
        assert caught.value.code == 'gpu_request_deadline' and caught.value.temporary
        assert process.is_alive() and client.generation == generation
        # The same thread's next call cannot reenter the unfinished operation.
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = 0
            with pytest.raises(worker.AcceleratorError, match='availability-wait'):
                client.request('must-not-run', {}, timeout_sec=2., start=False)
        finish.set()
        result, current = client.request('next', {}, timeout_sec=30., start=False)
        assert result == ['resident', 'run_session', 'next']
        assert current == generation and client._process is process
    finally:
        finish.set()
        client.shutdown()


@contextmanager
def _expire_caller_after(monkeypatch, started):
    """Control caller wait expiry without racing queue or process scheduling."""
    requester, wait = threading.current_thread(), threading.Event.wait

    def expire_started_wait(event, timeout=None):
        if threading.current_thread() is requester and timeout is not None and event is not started:
            assert started.wait(5), 'operation never reached the expiry boundary'
            return False
        return wait(event, timeout)

    with monkeypatch.context() as clock:
        clock.setattr(threading.Event, 'wait', expire_started_wait)
        yield


@pytest.mark.parametrize('frozen', [False, True])
def test_detached_native_stall_still_retires_worker_and_allows_recovery(caplog, monkeypatch, frozen):
    from daecore import read_posture
    from daecore.inference.execution import inference_request

    started = get_context('spawn').Event()
    deadlines = []

    def native_timer(seconds, expire):
        deadlines.append(expire)
        return SimpleNamespace(start=lambda: None, cancel=lambda: None)

    client = worker._WorkerClient(worker_main=partial(hang_after_ready, started=started), start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        process, generation = client._process, client.generation
        with _expire_caller_after(monkeypatch, started), monkeypatch.context() as clock, \
                read_posture.bind(object() if frozen else None), \
                inference_request(deadline=time.perf_counter() + 5):
            # Fire the native deadline only after the caller has detached.
            # Elapsed watchdog timing has its own native-hang test above.
            clock.setattr(threading, 'Timer', native_timer)
            with pytest.raises(worker.AcceleratorError, match='request deadline'):
                client.request('run_session', {}, timeout_sec=30., start=False)
        assert process.is_alive()
        assert len(deadlines) == 1
        client._worker_main = echo_after_ready
        deadlines[0]()
        result, current = client.request('recovered', {}, timeout_sec=2., start=True)
        assert result == 'recovered' and current > generation
        assert not process.is_alive() and client._process.pid != process.pid
        assert ('Detached model work run_session failed' in caplog.text) is not frozen
    finally:
        client.shutdown()


def test_startup_exhaustion_does_not_send_work_or_kill_a_ready_worker(monkeypatch):
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=echo_after_ready, start_timeout_sec=5.)
    start = client._start_locked
    ready, resume = threading.Event(), threading.Event()

    def late_ready(**kwargs):
        start(deadline=time.perf_counter() + 5)
        ready.set()
        assert resume.wait(5), 'caller did not release completed startup'

    monkeypatch.setattr(client, '_start_locked', late_ready)
    try:
        with _expire_caller_after(monkeypatch, ready), inference_request(deadline=time.perf_counter() + 5):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('not-sent', {}, timeout_sec=2., start=True)
        assert caught.value.code == 'gpu_request_deadline'
        assert ready.is_set()
        assert client._request_id == 0 and client._process.is_alive()
        process = client._process
        resume.set()
        assert client.request('next', {}, timeout_sec=5., start=False)[0] == 'next'
        assert client._request_id == 1, 'the abandoned operation must never be sent'
        assert client._process is process
    finally:
        resume.set()
        client.shutdown()


def test_abandoned_session_creation_releases_only_its_own_allocation():
    from daecore.inference.execution import inference_request

    finish = get_context('spawn').Event()
    client = worker._WorkerClient(worker_main=partial(delayed_after_ready, hold=finish), start_timeout_sec=5.)
    try:
        _, generation = client.request('resident', {}, timeout_sec=30., start=True)
        process = client._process
        with inference_request(deadline=time.perf_counter() + execution.RESPONSE_RESERVE_SECONDS + 2):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('create_session', {'session_id': 'orphan'}, timeout_sec=30., start=True)
        assert caught.value.code == 'gpu_request_deadline'
        finish.set()
        result, current = client.request('next', {}, timeout_sec=30., start=False)
        assert result == ['resident', 'create_session', 'release_session', 'next']
        assert current == generation and client._process is process
    finally:
        finish.set()
        client.shutdown()


@pytest.mark.parametrize('frozen', [False, True])
def test_dispatcher_thread_failure_answers_queued_callers_and_restarts(monkeypatch, caplog, frozen):
    from daecore import read_posture
    client = worker._WorkerClient(worker_main=echo_after_ready, start_timeout_sec=5.)
    drain = client._drain_calls
    attempts = []

    def fail_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError('unexpected dispatch failure')
        drain()

    monkeypatch.setattr(client, '_drain_calls', fail_once)
    try:
        with read_posture.bind(object() if frozen else None), pytest.raises(
                worker.ModelWorkerError, match='dispatcher stopped'):
            client.request('first', {}, timeout_sec=2., start=True)
        assert client.request('next', {}, timeout_sec=2., start=True)[0] == 'next'
        assert len(attempts) == 2
        assert ('Model worker dispatcher recovered from an unexpected failure' in caplog.text) is not frozen
    finally:
        client.shutdown()


def test_shutdown_terminates_native_work_without_waiting_for_its_full_deadline():
    from concurrent.futures import ThreadPoolExecutor

    client = worker._WorkerClient(worker_main=hang_after_ready, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        process = client._process
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.request, 'run_session', {}, timeout_sec=30., start=False)
            deadline = time.perf_counter() + 2
            while client._request_id == 0:
                assert time.perf_counter() < deadline
                time.sleep(.001)
            started = time.perf_counter()
            client.shutdown()
            assert time.perf_counter() - started < 3
            with pytest.raises(worker.ModelWorkerError):
                pending.result(timeout=1)
        assert not process.is_alive()
        client._worker_main = echo_after_ready
        assert client.request('next', {}, timeout_sec=2., start=True)[0] == 'next'
    finally:
        client.shutdown()


def test_cleanup_thread_start_failure_keeps_the_obligation_and_next_allocation_resumes_it(monkeypatch):
    client = worker._WorkerClient(worker_main=_release_order_after_ready, start_timeout_sec=5.)
    start_thread = threading.Thread.start
    refused = []

    def fail_cleanup_once(thread):
        if thread.name == 'daecore-model-release' and not refused:
            refused.append(True)
            raise RuntimeError('thread resources temporarily unavailable')
        return start_thread(thread)

    try:
        _, generation = client.request('ready', {}, timeout_sec=2., start=True)
        monkeypatch.setattr(threading.Thread, 'start', fail_cleanup_once)
        with pytest.raises(worker.ModelWorkerError, match='obligation remains queued'):
            client.release('release_session', {'session_id': 'old'}, generation=generation)
        assert not client._released.is_set()
        result, _ = client.request('create_session', {}, timeout_sec=2., start=True)
        assert result == ['ready', 'release_session', 'create_session']
        assert client._released.is_set()
    finally:
        client.shutdown()


@pytest.mark.parametrize('frozen', [False, True])
def test_unexpected_release_failure_retires_its_owner_without_stranding_replacements(monkeypatch, caplog, frozen):
    from daecore import read_posture
    client = worker._WorkerClient(worker_main=echo_after_ready, start_timeout_sec=5.)
    request = client.request

    def fail_release(operation, *args, **kwargs):
        if operation == 'release_session':
            raise RuntimeError('cleanup controller failed')
        return request(operation, *args, **kwargs)

    try:
        _, generation = client.request('ready', {}, timeout_sec=2., start=True)
        old = client._process
        monkeypatch.setattr(client, 'request', fail_release)
        with read_posture.bind(object() if frozen else None):
            client.release('release_session', {'session_id': 'old'}, generation=generation)
        assert client._released.wait(2)
        result, current = client.request('create_session', {}, timeout_sec=2., start=True)
        assert result == 'create_session' and current > generation
        assert not old.is_alive()
        assert ('Model worker dispatcher recovered from an unexpected failure' in caplog.text) is not frozen
    finally:
        client.shutdown()
