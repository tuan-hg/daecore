"""Admission bounds real waits, discards expired tickets, and preserves background progress."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.inference.execution import (
    AcceleratorError,
    AcceleratorGate,
    inference_request,
    request_lock,
)

GPU = 'CUDAExecutionProvider'


def test_model_waits_share_one_request_allowance():
    first, second = threading.Lock(), threading.Lock()
    first.acquire()
    second.acquire()
    release = threading.Timer(.03, first.release)
    release.start()
    try:
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .08
            with request_lock(first, provider=GPU):
                pass
            assert 0 < budget.wait_remaining < .08
            with pytest.raises(AcceleratorError) as caught:
                with request_lock(second, provider=GPU):
                    pytest.fail('a blocked batch was admitted')
            assert caught.value.code == 'gpu_queue_timeout'
            assert budget.wait_remaining == 0
    finally:
        second.release()
        release.join()


def test_nested_inference_does_not_restart_the_budget():
    with inference_request(deadline=time.perf_counter() + 5) as original:
        original.wait_remaining = .1
        with inference_request(deadline=time.perf_counter() + 50) as nested:
            assert nested is original and nested.wait_remaining == .1


@pytest.mark.parametrize('boundary', ['lock', 'gate'])
def test_caller_expiry_while_queued_is_not_capacity_pressure(boundary):
    lock, gate = threading.Lock(), AcceleratorGate()
    entered, finish = threading.Event(), threading.Event()

    def occupy():
        with lock, gate.hold():
            entered.set()
            assert finish.wait(2)

    thread = threading.Thread(target=occupy)
    thread.start()
    try:
        assert entered.wait(1)
        with inference_request(deadline=time.perf_counter() + .52):
            with pytest.raises(AcceleratorError) as caught:
                with request_lock(lock, provider=GPU) if boundary == 'lock' else gate.hold():
                    pytest.fail('expired caller was admitted')
        assert caught.value.code == 'gpu_request_deadline'
    finally:
        finish.set()
        thread.join(2)


def test_model_initialization_uses_the_request_deadline_without_spending_gpu_availability():
    lock = threading.Lock()
    lock.acquire()
    release = threading.Timer(.06, lock.release)
    release.start()
    try:
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .01
            with request_lock(lock, provider=GPU, availability_wait=False):
                assert budget.wait_remaining == .01
        lock.acquire()
        with inference_request(deadline=time.perf_counter() + .52):
            with pytest.raises(AcceleratorError) as caught:
                with request_lock(lock, provider=GPU, availability_wait=False):
                    pytest.fail('initialization outlived its caller deadline')
            assert caught.value.code == 'gpu_request_deadline'
    finally:
        release.join()
        if lock.locked():
            lock.release()


def test_priority_is_bounded_and_background_progresses():
    gate = AcceleratorGate()
    order = []

    def background():
        with gate.hold():
            order.append('background')

    def interactive(i):
        with inference_request(deadline=time.perf_counter() + 5):
            with gate.hold():
                order.append(i)

    with ThreadPoolExecutor(max_workers=7) as pool:
        with gate.hold():
            futures = [pool.submit(background)]
            futures.extend(pool.submit(interactive, i) for i in range(6))
            deadline = time.monotonic() + 2
            # Observe registration without sleeps deciding which class wins.
            while True:
                with gate._condition:
                    queued = len(gate._interactive) + len(gate._background)
                if queued == 7:
                    break
                assert time.monotonic() < deadline
                time.sleep(.001)
        for future in futures:
            future.result(timeout=2)
    assert order.index('background') == 4
    assert sorted(item for item in order if isinstance(item, int)) == list(range(6))


def test_expired_ticket_never_executes_or_blocks_its_successor():
    gate = AcceleratorGate()
    ran = []

    def expired():
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .03
            with gate.hold(provider=GPU):
                ran.append('expired')

    with ThreadPoolExecutor(max_workers=1) as pool:
        with gate.hold():
            failed = pool.submit(expired)
            with pytest.raises(AcceleratorError, match='availability-wait'):
                failed.result(timeout=1)
        with gate.hold():
            ran.append('next')
    assert ran == ['next']


def test_a_late_notification_does_not_admit_an_expired_waiter(monkeypatch):
    gate = AcceleratorGate()
    clock = [100.]
    monkeypatch.setattr('daecore.inference.execution.time.perf_counter', lambda: clock[0])
    gate._owner = -1

    def late_notification(timeout):
        clock[0] += timeout + .01
        gate._owner = None

    monkeypatch.setattr(gate._condition, 'wait', late_notification)
    with inference_request(deadline=110.):
        with pytest.raises(AcceleratorError) as caught:
            with gate.hold(provider=GPU):
                pytest.fail('late availability admitted expired work')
    assert caught.value.code == 'gpu_queue_timeout'
    with gate.hold():
        pass  # the expired ticket did not block the next operation


def test_uncontended_admission_does_not_spend_availability_time():
    gate = AcceleratorGate()
    lock = threading.RLock()
    with inference_request(deadline=time.perf_counter() + 5) as budget:
        for _ in range(100):
            with request_lock(lock, provider=GPU), gate.hold(provider=GPU):
                pass
        assert budget.wait_remaining == 2.


def test_retained_native_lease_cannot_be_reentered_or_inherited_by_the_next_scope():
    gate = AcceleratorGate()
    with gate.hold() as lease:
        with gate.hold():
            pass  # ordinary nested provider proofs remain supported
        lease.retain()
        with pytest.raises(AcceleratorError, match='availability-wait'):
            with gate.hold():
                pytest.fail('a nested proof overlapped detached native work')
    with inference_request(deadline=time.perf_counter() + 5) as budget:
        budget.wait_remaining = 0
        with pytest.raises(AcceleratorError, match='availability-wait'):
            with gate.hold():
                pytest.fail('a new scope inherited the old thread admission')
    lease.release_native()
    with gate.hold():
        pass


def test_cleanup_keeps_its_queue_position_past_an_ordinary_background_timeout(monkeypatch):
    gate = AcceleratorGate()
    clock = [100.]
    monkeypatch.setattr('daecore.inference.execution.time.perf_counter', lambda: clock[0])
    gate._owner = object()
    waits = []

    def long_busy_period(timeout):
        waits.append(timeout)
        ticket = gate._background[0]
        clock[0] += 120
        assert gate._background[0] is ticket
        gate._owner = None

    monkeypatch.setattr(gate._condition, 'wait', long_busy_period)
    with gate.hold(operation='session release', background_timeout=None):
        pass
    assert waits == [None]

    # The cleanup allowance cannot be used to bypass an interactive budget.
    gate._owner = object()
    with inference_request(deadline=clock[0] + 5) as budget:
        budget.wait_remaining = 0
        with pytest.raises(AcceleratorError, match='availability-wait'):
            with gate.hold(background_timeout=None):
                pytest.fail('interactive cleanup bypassed admission')


def test_accelerator_errors_preserve_diagnosis_when_copied_or_serialized():
    import copy
    import pickle

    from daecore.inference.sessions.accelerator_worker import AcceleratorWorkerCrashed

    errors = [AcceleratorError('gpu_allocation_failed', provider=GPU, operation='embed', fault_kind='capacity'),
              AcceleratorWorkerCrashed(exit_code=37, operation='run_session')]
    for error in errors:
        for restored in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
            assert type(restored) is type(error)
            assert restored.__dict__ == error.__dict__ and restored.args == error.args
