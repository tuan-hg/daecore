"""Request limits include queue bookkeeping, with real process contention."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty

import pytest

from daecore.inference.execution import ModelScheduler, inference_request, inference_wait
from daecore.inference.failures import AcceleratorError
from daecore.lifecycle_gate import lifecycle_control_dir
from daecore.subprocesses import no_window_kwargs
from tests._helpers.model_queue import busy_model_queue

_HOLDER = """
import sys
from daecore._exclusive_lock import lock_operations
lock, unlock = lock_operations(exclusive=True)
with open(sys.argv[1], 'a+b') as stream:
    print('ready', flush=True)
    input()
    lock(stream.fileno())
    try:
        print('locked', flush=True)
        input()
    finally:
        unlock(stream.fileno())
"""


def _request(gate, done, failures=None, *, request_seconds=30, wait_seconds=.1):
    try:
        with inference_request(deadline=time.perf_counter() + request_seconds) as budget:
            budget.wait_remaining = wait_seconds
            try:
                with gate.hold(provider='CPUExecutionProvider'):
                    code = 'ran'
            except AcceleratorError as exc:
                code = exc.code
                if failures is not None:
                    failures.append(exc)
            return code, budget.wait_remaining
    finally:
        done.set()


@pytest.mark.parametrize('phase', ['initialization', 'registration', 'selection', 'adoption'])
@pytest.mark.parametrize('limit', ['availability', 'request'])
def test_control_contention_times_out_and_cancels_without_ending_the_owner(monkeypatch, phase, limit):
    gate = ModelScheduler()
    if phase != 'initialization':
        gate.snapshot()
    path = lifecycle_control_dir() / 'model-execution-state.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [sys.executable, '-u', '-c', _HOLDER, str(path)], env=dict(os.environ),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, **no_window_kwargs(),
    )
    locked = False

    def take_control():
        nonlocal locked
        holder.stdin.write('\n')
        holder.stdin.flush()
        assert holder.stdout.readline().strip() == 'locked'
        locked = True

    done = threading.Event()
    descriptors, failures = [], []
    try:
        assert holder.stdout.readline().strip() == 'ready'
        if phase == 'initialization':
            original_open = os.open

            def observe_open(path, *args, **kwargs):
                descriptor = original_open(path, *args, **kwargs)
                if str(path).endswith(('model-execution-state.lock', 'model-execution.lock')):
                    descriptors.append(descriptor)
                return descriptor

            monkeypatch.setattr(os, 'open', observe_open)
        if phase in {'selection', 'adoption'}:
            # Pause immediately before the real selection or adoption. No
            # queue operation or returned value is replaced.
            state = gate._state()
            method = 'select' if phase == 'selection' else 'claim'
            original = getattr(state, method)

            def after_contention(*args, **kwargs):
                take_control()
                return original(*args, **kwargs)

            monkeypatch.setattr(state, method, after_contention)
        else:
            take_control()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_request, gate, done, failures,
                                 request_seconds=.7 if limit == 'request' else 30,
                                 wait_seconds=30 if limit == 'request' else .1)
            try:
                returned_while_held = done.wait(5)
            finally:
                if locked:
                    holder.stdin.write('\n')
                    holder.stdin.flush()
            result = future.result(timeout=30)
        assert holder.wait(timeout=30) == 0
        assert returned_while_held, 'queue bookkeeping ignored the request wait allowance'
        if limit == 'request':
            assert result[0] == 'gpu_request_deadline' and 0 < result[1] < 30
        else:
            assert result == ('gpu_queue_timeout', 0.)
        if phase == 'initialization':
            assert failures and descriptors
            # Keeping the error for reporting must not keep a failed
            # scheduler's partially opened files alive through its traceback.
            for descriptor in descriptors:
                with pytest.raises(OSError):
                    os.fstat(descriptor)
        # Keep the requester alive. Process-death pruning cannot hide a lost
        # cancellation after a ticket was registered but never dispatched.
        deadline = time.monotonic() + 30
        while True:
            state = gate.snapshot()
            if state['active'] is None and state['waiting'] == []:
                break
            assert time.monotonic() < deadline, 'the canceled request still blocks the queue'
            time.sleep(.005)
    finally:
        if holder.poll() is None:
            holder.kill()
        holder.communicate(timeout=30)


@pytest.mark.parametrize('lock_name', ['_state_lock', '_completion_lock'])
def test_local_scheduler_locks_cannot_extend_the_request_wait(lock_name):
    gate = ModelScheduler()
    gate.snapshot()
    done = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with getattr(gate, lock_name):
            future = pool.submit(_request, gate, done)
            returned_while_held = done.wait(5)
        result = future.result(timeout=30)
    assert returned_while_held, 'local scheduler initialization ignored the wait allowance'
    assert result == (('ran', .1) if lock_name == '_completion_lock' else ('gpu_queue_timeout', 0.))


@pytest.mark.parametrize('policy, request_seconds, expected, remaining', [
    ('allowance', 15, 'gpu_queue_timeout', 0.),
    # Required work outlasts the allowance, including late in a request.
    ('required', 15, 'ran', 0.),
    ('required', 10.4, 'ran', 0.),
    # A best-effort turn is free or none, and it spends nothing waiting.
    ('never', 15, 'gpu_queue_timeout', .3),
])
def test_a_wait_policy_bounds_the_wait_for_a_busy_queue(policy, request_seconds, expected, remaining):
    gate = ModelScheduler()
    with busy_model_queue(gate, release_after_queued=.8 if expected == 'ran' else None) as release, \
            inference_request(deadline=time.perf_counter() + request_seconds) as budget, inference_wait(policy):
        budget.wait_remaining = .3
        try:
            with gate.hold(provider='CPUExecutionProvider'):
                code = 'ran' if release.is_set() else 'overlapped'
        except AcceleratorError as exc:
            code = exc.code
            assert not release.is_set(), 'the refusal waited for the other model to finish'
        assert code == expected
        assert budget.wait_remaining == pytest.approx(remaining, abs=.05)


def test_a_turn_later_than_the_priced_work_allows_declines_as_the_callers_own_limit():
    from daecore.inference.execution import start_within

    gate = ModelScheduler()
    with busy_model_queue(gate) as release, inference_request(deadline=time.perf_counter() + 5), \
            inference_wait('required'):
        started = time.perf_counter()
        with start_within(.3), pytest.raises(AcceleratorError) as declined, \
                gate.hold(provider='CPUExecutionProvider'):
            pass
        waited = time.perf_counter() - started
        assert not release.is_set()
    # Required work would otherwise wait out the request; this pass stops at its bound.
    assert declined.value.code == 'gpu_request_deadline' and declined.value.caller_limit
    assert .25 <= waited < 2


class _ClosedStream:
    def write(self, _text):
        raise BrokenPipeError('stderr reader disappeared')

    def flush(self):
        raise BrokenPipeError('stderr reader disappeared')


@pytest.mark.parametrize('stderr', ['open', 'closed'])
@pytest.mark.parametrize('outcome', ['returns', 'raises'])
def test_cancellation_recovers_when_its_cleanup_thread_could_not_start(monkeypatch, capsys, outcome, stderr):
    """The dispatch keeps its own result, even when its note cannot be written;
    the queued cleanup finishes at the next admission."""
    gate = ModelScheduler()
    state = gate._state()
    start = threading.Thread.start

    def cannot_start_cleanup(thread):
        if thread.name == 'daecore-model-queue-cleanup':
            raise RuntimeError("can't start new thread")
        return start(thread)

    tickets = []

    def dispatch():
        with gate.dispatch() as ticket:
            tickets.append(ticket)
            state._threads.acquire()
            if outcome == 'raises':
                raise ValueError('the body failed')
            return 42

    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, 'start', cannot_start_cleanup)
            if stderr == 'closed':
                patch.setattr('sys.stderr', _ClosedStream())
            if outcome == 'raises':
                with pytest.raises(ValueError, match='the body failed'):
                    dispatch()
            else:
                assert dispatch() == 42
            state._threads.release()
        assert ("can't start new thread" in capsys.readouterr().err) is (stderr == 'open')
        (ticket,) = tickets
        assert gate.snapshot()['active']['id'] == ticket.identity
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .1
            with gate.hold(provider='CPUExecutionProvider'):
                assert gate.snapshot()['active']['id'] != ticket.identity
        assert gate.snapshot()['active'] is None
    finally:
        if state._threads.locked():
            state._threads.release()
        gate._finish_completions()


@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize('fault', ['start', 'completion'])
def test_deferred_cleanup_retains_its_calls_diagnostic_policy(monkeypatch, caplog, capsys, frozen, fault):
    from daecore import read_posture

    gate = ModelScheduler()
    state = gate._state()
    complete = state.complete
    start = threading.Thread.start

    def failed(identity, **kwargs):
        if 'deadline' in kwargs:
            return False  # Completion could not acquire control before this deadline.
        complete(identity)
        if fault == 'completion':
            raise OSError('completion observer failed')

    def cannot_start(thread):
        if thread.name == 'daecore-model-queue-cleanup':
            raise RuntimeError('no cleanup thread')
        return start(thread)

    with read_posture.bind(object() if frozen else None), gate.dispatch() as ticket:
        ticket.retain()
    monkeypatch.setattr(state, 'complete', failed)
    if fault == 'start':
        monkeypatch.setattr(threading.Thread, 'start', cannot_start)
    else:
        gate._completion_lock.acquire()
    try:
        # The final owner releases outside the original caller's context.
        ticket.release()
    finally:
        if fault == 'completion':
            gate._completion_lock.release()
    gate._finish_completions()
    assert gate.snapshot()['active'] is None
    if fault == 'start':
        assert ('no cleanup thread' in capsys.readouterr().err) is not frozen
    else:
        assert ('Deferred model queue cleanup failed' in caplog.text) is not frozen


def test_background_frozen_work_retries_cleanup_without_a_start_failure_note(monkeypatch, capsys):
    gate = ModelScheduler()
    state = gate._state()

    def cannot_start(_thread):
        raise RuntimeError('no cleanup thread')

    monkeypatch.setattr(threading.Thread, 'start', cannot_start)
    try:
        with gate.dispatch():
            state._threads.acquire()
        state._threads.release()
        assert 'no cleanup thread' in capsys.readouterr().err

        def stop(**_kwargs):
            raise ValueError('registration failure')

        monkeypatch.setattr(state, 'register', stop)
        with pytest.raises(ValueError, match='registration failure'), gate.dispatch(quiet=True):
            pytest.fail('the failed registration ran work')
        assert capsys.readouterr() == ('', '')
    finally:
        if state._threads.locked():
            state._threads.release()
        gate._finish_completions()


def test_cancellation_does_not_wait_for_the_cleanup_coordinator():
    gate = ModelScheduler()
    state = gate._state()
    held, done = threading.Event(), threading.Event()

    def request():
        try:
            with inference_request(deadline=time.perf_counter() + 30) as budget:
                budget.wait_remaining = .1
                with gate.dispatch() as ticket:
                    state._threads.acquire()
                    gate._completion_lock.acquire()
                    held.set()
                return ticket.identity, budget.wait_remaining
        finally:
            done.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(request)
        try:
            assert held.wait(30)
            returned_while_held = done.wait(5)
        finally:
            state._threads.release()
            gate._completion_lock.release()
        identity, remaining = future.result(timeout=30)
    assert returned_while_held, 'cancellation blocked on the cleanup coordinator'
    assert remaining == .1
    with inference_request(deadline=time.perf_counter() + 5):
        with gate.hold():
            assert gate.snapshot()['active']['id'] != identity
    assert gate.snapshot()['active'] is None


def test_cancellation_racing_the_cleanup_workers_exit_keeps_an_owner(monkeypatch):
    gate = ModelScheduler()
    state = gate._state()
    pending = gate._completions
    exiting, resume = threading.Event(), threading.Event()

    class PausedQueue:
        put = pending.put
        empty = pending.empty

        def get_nowait(self):
            try:
                return pending.get_nowait()
            except Empty:
                if not exiting.is_set():
                    # Pause after a real empty read while the cleanup worker
                    # still owns its coordinator mutex.
                    exiting.set()
                    assert resume.wait(30)
                raise

    monkeypatch.setattr(gate, '_completions', PausedQueue())

    def cancel():
        try:
            with gate.dispatch() as ticket:
                state._threads.acquire()
            return ticket.identity
        finally:
            state._threads.release()

    try:
        cancel()
        assert exiting.wait(30)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(cancel)
            try:
                future.result(timeout=5)
            finally:
                resume.set()
        deadline = time.monotonic() + 30
        while True:
            snapshot = gate.snapshot()
            if snapshot['active'] is None and not snapshot['waiting']:
                break
            assert time.monotonic() < deadline, 'the departing worker lost a concurrent cancellation'
            time.sleep(.005)
    finally:
        resume.set()


def _echo_worker(connection):
    from daecore.inference.sessions import model_worker as worker

    # Exercise the real process, protocol and admission. Native model work is
    # an echo so this queue regression needs no installed accelerator or model.
    worker._handle_worker_request = lambda message, **kwargs: message['operation']
    worker._worker_main(connection)


@pytest.mark.parametrize('policy', ['allowance', 'required', 'never'])
def test_worker_adoption_uses_and_returns_the_callers_remaining_allowance(monkeypatch, policy):
    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.inference.sessions import model_worker as worker

    client = worker._WorkerClient(worker_main=_echo_worker, start_timeout_sec=5)
    holder = None
    try:
        client.request('warm', {}, timeout_sec=5, start=True)
        path = lifecycle_control_dir() / 'model-execution-state.lock'
        holder = subprocess.Popen(
            [sys.executable, '-u', '-c', _HOLDER, str(path)], env=dict(os.environ),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, **no_window_kwargs(),
        )
        assert holder.stdout.readline().strip() == 'ready'
        execute = client._execute_locked

        def contend_after_selection(call):
            holder.stdin.write('\n')
            holder.stdin.flush()
            assert holder.stdout.readline().strip() == 'locked'
            return execute(call)

        monkeypatch.setattr(client, '_execute_locked', contend_after_selection)
        done = threading.Event()
        queued_ms = []

        def request():
            try:
                with inference_request(deadline=time.perf_counter() + 15) as budget, inference_wait(policy):
                    budget.wait_remaining = .1
                    try:
                        result, _ = client.request('run', {}, timeout_sec=5, start=False)
                    except AcceleratorError as exc:
                        result = exc.code
                    queued_ms.append(budget.batch_waits[-1]['wait_ms'])
                    return result, budget.wait_remaining
            finally:
                done.set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(request)
            try:
                # Required work must still wait after a second; a call that gives
                # up returns at once, however slowly its worker answers.
                returned_while_held = done.wait(1 if policy == 'required' else 5)
            finally:
                holder.stdin.write('\n')
                holder.stdin.flush()
            result = future.result(timeout=30)
        assert holder.wait(timeout=30) == 0
        if policy == 'required':
            # Required work keeps waiting in the worker too: the allowance is charged, and
            # the queue time it reports is the whole wait, not just the part it charged.
            assert not returned_while_held and result == ('run', 0.)
            assert queued_ms[0] >= 500
        else:
            assert returned_while_held, 'the worker ignored its caller\'s admission allowance'
            # A best-effort call takes a free turn in the worker or none, spending nothing.
            assert result[0] == 'gpu_queue_timeout'
            assert result[1] == (pytest.approx(.1, abs=.05) if policy == 'never' else 0.)
        assert client._process.is_alive(), 'queue contention must not retire the worker'
        deadline = time.monotonic() + 30
        while MODEL_SCHEDULER.snapshot()['active'] is not None:
            assert time.monotonic() < deadline
            time.sleep(.005)
        monkeypatch.setattr(client, '_execute_locked', execute)
        assert client.request('recovered', {}, timeout_sec=5, start=False)[0] == 'recovered'
    finally:
        if holder is not None:
            if holder.poll() is None:
                holder.kill()
            holder.communicate(timeout=30)
        client.shutdown()
