"""Admission bounds real waits, discards expired tickets, and preserves background progress."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.inference.execution import (
    ModelScheduler,
    inference_request,
    request_lock,
    wait_for_availability,
)
from daecore.inference.failures import AcceleratorError
from daecore.inference.hardware import CPU_PROVIDER

GPU = 'CUDAExecutionProvider'


class _EarlyLock:
    """A busy lock whose timed acquire gives up at once, as a timer that wakes early does."""

    def acquire(self, blocking=True, timeout=-1):
        return False

    def release(self):
        raise AssertionError('the lock was never acquired')


@pytest.mark.parametrize('boundary', ['lock', 'availability', 'scheduler'])
def test_a_wait_that_ends_early_still_spends_its_allowance(boundary):
    """Python 3.14 on Windows can end a timed wait slightly early; a wait that ran
    out leaves no allowance for a later wait in the same request."""
    with inference_request(deadline=time.perf_counter() + 5) as budget:
        budget.wait_remaining = .1
        with pytest.raises(AcceleratorError) as caught:
            if boundary == 'lock':
                with request_lock(_EarlyLock(), provider=GPU):
                    pytest.fail('a busy lock was acquired')
            elif boundary == 'availability':
                wait_for_availability(lambda timeout: False, provider=GPU, operation='session release')
            else:
                gate = ModelScheduler()
                gate._state_lock = _EarlyLock()
                with gate.hold(provider=GPU):
                    pytest.fail('a busy scheduler admitted work')
        assert caught.value.code == 'gpu_queue_timeout'
        assert budget.wait_remaining == 0


def test_model_waits_share_one_request_allowance():
    first, second = threading.Lock(), threading.Lock()
    first.acquire()
    second.acquire()
    release = threading.Timer(.03, first.release)
    release.start()
    try:
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            # Ample slack over the 30 ms release, so a slow timer cannot spend it all.
            budget.wait_remaining = .5
            with request_lock(first, provider=GPU):
                pass
            assert 0 < budget.wait_remaining < .5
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
    lock, gate = threading.Lock(), ModelScheduler()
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


def test_all_queued_interactive_work_precedes_background():
    gate = ModelScheduler()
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
                queued = len(gate.snapshot()['waiting'])
                if queued == 7:
                    break
                assert time.monotonic() < deadline
                time.sleep(.001)
        for future in futures:
            future.result(timeout=2)
    assert order.index('background') == 6
    assert sorted(item for item in order if isinstance(item, int)) == list(range(6))


def test_background_tickets_preserve_registration_order():
    scheduler = ModelScheduler()
    order = []

    def run(index):
        with scheduler.hold():
            order.append(index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        with scheduler.hold():
            futures = []
            for index in range(4):
                futures.append(pool.submit(run, index))
                deadline = time.monotonic() + 2
                while len(scheduler.snapshot()['waiting']) != index + 1:
                    assert time.monotonic() < deadline
                    time.sleep(.001)
        for future in futures:
            future.result(timeout=2)
    assert order == list(range(4))


def test_expired_ticket_never_executes_or_blocks_its_successor():
    gate = ModelScheduler()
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
    gate = ModelScheduler()
    blocker = gate.dispatch()
    blocker.__enter__()
    clock = [100.]
    monkeypatch.setattr('daecore.inference.execution.time.perf_counter', lambda: clock[0])

    def late_notification(_timeout):
        clock[0] += 3
        blocker.__exit__(None, None, None)

    monkeypatch.setattr('daecore.inference.execution.time.sleep', late_notification)
    with inference_request(deadline=110.):
        with pytest.raises(AcceleratorError) as caught:
            with gate.hold(provider=GPU):
                pytest.fail('late availability admitted expired work')
    assert caught.value.code == 'gpu_queue_timeout'
    with gate.hold():
        pass


def test_uncontended_admission_does_not_spend_availability_time():
    gate = ModelScheduler()
    lock = threading.RLock()
    with inference_request(deadline=time.perf_counter() + 5) as budget:
        for _ in range(100):
            with request_lock(lock, provider=GPU), gate.hold(provider=GPU):
                pass
        assert budget.wait_remaining == 2.


def test_retained_dispatch_cannot_be_inherited_by_the_next_scope():
    gate = ModelScheduler()
    with gate.hold():
        with gate.hold():
            pass
    with gate.dispatch() as ticket:
        ticket.retain()
    with inference_request(deadline=time.perf_counter() + 5) as budget:
        budget.wait_remaining = 0
        with pytest.raises(AcceleratorError, match='availability-wait'):
            with gate.hold():
                pytest.fail('a new scope inherited detached admission')
    ticket.release()
    with gate.hold():
        pass


@pytest.mark.parametrize('operation', ['inference', 'session release'])
def test_background_keeps_its_queue_position_through_long_agent_traffic(monkeypatch, operation):
    gate = ModelScheduler()
    blocker = gate.dispatch()
    blocker.__enter__()
    clock = [100.]
    monkeypatch.setattr('daecore.inference.execution.time.perf_counter', lambda: clock[0])
    seen = []

    def long_busy_period(_timeout):
        seen.append(gate.snapshot()['waiting'][0]['id'])
        clock[0] += 120
        assert gate.snapshot()['waiting'][0]['id'] == seen[-1]
        blocker.__exit__(None, None, None)

    monkeypatch.setattr('daecore.inference.execution.time.sleep', long_busy_period)
    with gate.hold(operation=operation):
        pass
    assert len(seen) == 1
    with gate.dispatch():
        with inference_request(deadline=clock[0] + 5) as budget:
            budget.wait_remaining = 0
            with pytest.raises(AcceleratorError, match='availability-wait'):
                with gate.hold(background_timeout=None):
                    pytest.fail('interactive cleanup bypassed admission')


def test_request_telemetry_records_each_batch_queue_wait(monkeypatch):
    from daecore.observability import profile_io

    rows = []
    monkeypatch.setattr(profile_io, 'profile_write', rows.append)
    gate = ModelScheduler()
    with inference_request(deadline=None) as budget:
        with gate.hold(provider='CPUExecutionProvider', operation='embedding'):
            pass
        assert len(budget.batch_waits) == 1
        row = budget.batch_waits[0]
        assert row['provider'] == 'CPUExecutionProvider' and row['operation'] == 'embedding'
        assert row['admitted'] and row['wait_ms'] >= 0
    import json

    assert len(rows) == 1
    telemetry = json.loads(rows[0].split('model_queue ', 1)[1])
    assert telemetry == {'batches': budget.batch_waits, 'queue_ms': row['wait_ms']}


def test_copied_native_context_cannot_reenter_after_its_scope_has_finished():
    from contextvars import copy_context

    gate = ModelScheduler()
    with gate.hold():
        old_identity = gate.snapshot()['active']['id']
        copied = copy_context()

    def next_batch():
        with gate.hold():
            assert gate.snapshot()['active']['id'] != old_identity

    copied.run(next_batch)


def test_completed_dispatch_can_only_be_readopted_for_cleanup():
    scheduler = ModelScheduler()
    with scheduler.dispatch() as ticket:
        with scheduler.execute(ticket.identity):
            pass
        with pytest.raises(RuntimeError, match='not available'):
            with scheduler.execute(ticket.identity):
                pytest.fail('a second batch reused its predecessor\'s queue position')
        with scheduler.execute(ticket.identity, cleanup=True):
            pass
    assert scheduler.snapshot()['active'] is None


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


@pytest.mark.parametrize('code', ['gpu_memory_insufficient', 'gpu_allocation_failed'])
def test_a_gpu_memory_refusal_tells_the_agent_to_retry_and_leaves_freeing_memory_to_the_operator(code):
    recovery = AcceleratorError(code, provider=GPU, operation='embed').recovery
    assert recovery.startswith('Retry shortly') and 'the operator frees GPU memory' in recovery


@pytest.mark.parametrize('code', ['gpu_capacity_unknown', 'gpu_memory_insufficient', 'gpu_allocation_failed',
                                  'gpu_queue_timeout', 'gpu_request_deadline', 'gpu_provider_failed'])
def test_a_cpu_session_refusal_never_sends_the_operator_to_a_gpu(code):
    error = AcceleratorError(code, provider=CPU_PROVIDER, operation='session construction')
    assert 'GPU' not in str(error) and 'GPU' not in error.user_message
    assert error.code == code
