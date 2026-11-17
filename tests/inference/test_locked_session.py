"""Accelerator batches share a memory boundary; CPU calls share native exclusion."""
from __future__ import annotations

import threading
import time

import pytest

from daecore.inference.sessions.locked_session import LockedSession


class _FakeSession:
    """Records peak concurrency observed inside run() so a test can prove
    whether calls were serialized or overlapped."""

    def __init__(self, providers):
        self._providers = list(providers)
        self.custom_attr = 'delegated'
        self._active = 0
        self._peak = 0
        self._meter = threading.Lock()

    def get_providers(self):
        return list(self._providers)

    def get_inputs(self):
        return ['an-input']

    def run(self, *args, **kwargs):
        with self._meter:
            self._active += 1
            self._peak = max(self._peak, self._active)
        time.sleep(0.03)  # widen the overlap window
        with self._meter:
            self._active -= 1
        return ['ok']


def _hammer(wrapped, n=8):
    barrier = threading.Barrier(n)

    def worker():
        barrier.wait()
        wrapped.run(None, {})

    ts = [threading.Thread(target=worker) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def test_vulkan_session_is_serialized():
    sess = _FakeSession(['WebGpuExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    _hammer(wrapped)
    assert sess._peak == 1, f"VULKAN run() must serialize, saw peak={sess._peak}"


def test_cpu_session_is_serialized():
    sess = _FakeSession(['CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    _hammer(wrapped)
    assert sess._peak == 1, f"CPU run() must serialize, saw peak={sess._peak}"


def test_cpu_call_waits_on_the_same_scheduler_as_gpu_work():
    from daecore.inference.execution import MODEL_SCHEDULER, inference_request
    from daecore.inference.failures import AcceleratorError

    entered, finish = threading.Event(), threading.Event()

    def gpu():
        with MODEL_SCHEDULER.hold():
            entered.set()
            assert finish.wait(2)

    thread = threading.Thread(target=gpu)
    thread.start()
    try:
        assert entered.wait(1)
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = 0
            with pytest.raises(AcceleratorError, match='availability-wait'):
                LockedSession(_FakeSession(['CPUExecutionProvider'])).run(None, {})
            assert budget.wait_remaining == 0
    finally:
        finish.set()
        thread.join(2)


@pytest.mark.parametrize('managed', [False, True], ids=['plain', 'managed-memory'])
def test_a_memory_reading_on_a_busy_scheduler_neither_waits_nor_spends_the_allowance(managed):
    from daecore.inference.execution import (
        AVAILABILITY_WAIT_SECONDS,
        MODEL_SCHEDULER,
        inference_request,
    )
    from daecore.inference.memory_budget import ModelMemory
    from tests._helpers.model_queue import busy_model_queue

    # In-process CPU sessions carry their own memory owner; both readings take a scheduler turn.
    memory = ModelMemory('CPUExecutionProvider', None) if managed else None
    session = LockedSession(_FakeSession(['CPUExecutionProvider']), memory=memory)
    with busy_model_queue(MODEL_SCHEDULER), inference_request(deadline=time.perf_counter() + 5) as budget:
        # The reading only sizes a batch; without it the batch is planned conservatively.
        assert session.device_memory() is None
        assert budget.wait_remaining == pytest.approx(AVAILABILITY_WAIT_SECONDS, abs=.05)


def test_unknown_provider_is_serialized_conservatively():
    sess = _FakeSession(['SomeFutureNpuExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    _hammer(wrapped)
    assert sess._peak == 1


class _SharedMeterSession:
    """Like _FakeSession but reports concurrency into a SHARED meter, so a test
    can observe overlap ACROSS two distinct sessions."""

    def __init__(self, providers, meter):
        self._providers = list(providers)
        self._meter = meter  # shared {'active','peak','lock'}

    def get_providers(self):
        return list(self._providers)

    def run(self, *args, **kwargs):
        m = self._meter
        with m['lock']:
            m['active'] += 1
            m['peak'] = max(m['peak'], m['active'])
        time.sleep(0.03)
        with m['lock']:
            m['active'] -= 1
        return ['ok']


@pytest.mark.parametrize('provider', ['WebGpuExecutionProvider', 'CUDAExecutionProvider'])
def test_two_accelerator_sessions_are_serialized_cross_session(provider):
    # Separate sessions share the device admission gate so their memory peaks
    # cannot overlap. Per-session locks would violate this resource policy.
    meter = {'active': 0, 'peak': 0, 'lock': threading.Lock()}
    a = LockedSession(_SharedMeterSession([provider, 'CPUExecutionProvider'], meter))
    b = LockedSession(_SharedMeterSession([provider, 'CPUExecutionProvider'], meter))

    barrier = threading.Barrier(8)

    def worker(w):
        barrier.wait()
        w.run(None, {})

    ts = [threading.Thread(target=worker, args=(a if i % 2 == 0 else b,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert meter['peak'] == 1, f"cross-session VULKAN must serialize, saw peak={meter['peak']}"


def test_native_timing_excludes_waiting_for_the_shared_gate(monkeypatch):
    from daecore.inference.sessions import locked_session as module

    waiting = threading.Event()
    mutex = threading.Lock()
    clock = [0.0]

    class Gate:
        def hold(self, **_kwargs):
            return self

        def __enter__(self):
            waiting.set()
            mutex.acquire()

        def __exit__(self, *_args):
            mutex.release()

    class Session(_FakeSession):
        def run(self, *_args, **_kwargs):
            clock[0] += 1
            return ['ok']

    monkeypatch.setattr(module, 'MODEL_SCHEDULER', Gate())
    monkeypatch.setattr(module.time, 'perf_counter', lambda: clock[0])
    wrapped = LockedSession(Session(['CUDAExecutionProvider']))
    elapsed = []

    def run():
        wrapped.run(None, {})
        elapsed.append(wrapped.last_run_seconds)

    with mutex:
        thread = threading.Thread(target=run)
        thread.start()
        assert waiting.wait(2)
        clock[0] += 100  # Time in the queue is not time executing the model.
    thread.join(2)
    assert not thread.is_alive()
    assert elapsed == [1.0]
    assert wrapped.last_run_seconds is None  # Timing belongs to the calling thread.


def test_non_run_attributes_delegate():
    sess = _FakeSession(['CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped.get_inputs() == ['an-input']
    assert wrapped.get_providers() == ['CPUExecutionProvider']
    assert wrapped.custom_attr == 'delegated'


def test_run_returns_underlying_result():
    sess = _FakeSession(['WebGpuExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped.run(None, {}) == ['ok']


def test_missing_attribute_raises_not_recurses():
    wrapped = LockedSession(_FakeSession(['CPUExecutionProvider']))
    with pytest.raises(AttributeError):
        _ = wrapped.does_not_exist
    # internal-name guard: a missing underscore attr must raise, never recurse.
    with pytest.raises(AttributeError):
        _ = wrapped._not_a_real_internal


def test_live_admission_preserves_inputs_outputs_shrink_options_and_native_duration(tmp_path):
    import numpy as np
    from test_memory_budget import reading

    from daecore.inference.execution import MODEL_SCHEDULER, inference_request
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'graph')
    owner = MemoryBudget(probe=lambda p: reading(provider=p))
    tracker = ModelMemory(CUDA_PROVIDER, artifact, owner=owner)
    feeds = {'input_ids': np.arange(64, dtype=np.int64).reshape(2, 32)}
    output = [np.array([[1, 2]], dtype=np.float32)]
    seen = []
    class Native:
        def get_providers(self): return [CUDA_PROVIDER]
        def run(self, names, inputs, **kwargs):
            seen.append((names, inputs, inputs['input_ids'].tobytes(), kwargs['run_options']))
            return output
    with MODEL_SCHEDULER.hold(), tracker.construction():
        session = LockedSession(Native(), memory=tracker)
    with inference_request(deadline=None) as request:
        assert session.run(None, feeds) is output
    assert seen[0][1] is feeds and seen[0][2] == feeds['input_ids'].tobytes()
    assert seen[0][3].get_run_config_entry('memory.enable_memory_arena_shrinkage') == 'gpu:0'
    assert session.last_run_seconds >= 0
    assert len(request.memory_decisions) == 2
    assert all(row['attribution'] == 'reported-processes' for row in request.memory_decisions)
    session.close()


@pytest.mark.parametrize('refusal', ['admission', 'allocation', 'unrelated'])
def test_a_memory_retry_releases_unused_arena_on_its_next_real_batch(refusal):
    import numpy as np
    from test_memory_budget import reading

    from daecore.inference.execution import inference_batch, inference_request
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    owner = MemoryBudget(probe=lambda p: reading(provider=p))
    tracker = ModelMemory(CUDA_PROVIDER, None, owner=owner)
    class Plan:
        # Supply a fixed cost to the real admission owner; this test does not
        # plan batch sizes or learn geometry from execution timings.
        @property
        def geometry(self): return self
        def batch_bytes(self, rows, tokens): return rows * tokens * 16
        def observe_budget(self, capacity): pass
        def require_capacity(self, rows, tokens, capacity):
            capacity.admit(self.batch_bytes(rows, tokens), rows=rows)

    plan = Plan()
    seen = []
    output = [np.array([1.0], dtype=np.float32)]

    class Native:
        def get_providers(self):
            return [CUDA_PROVIDER]

        def run(self, names, feeds, **kwargs):
            options = kwargs.get('run_options')
            shrink = options is not None and options.get_run_config_entry(
                'memory.enable_memory_arena_shrinkage',
            ) == 'gpu:0'
            seen.append((feeds, shrink))
            if len(seen) == 1 and refusal != 'admission':
                raise RuntimeError('CUDA out of memory' if refusal == 'allocation' else 'invalid input')
            return output

    session = LockedSession(Native(), memory=tracker, plan=plan)
    large = {'input_ids': np.zeros((16 if refusal == 'admission' else 4, 32), dtype=np.int64)}
    small = {'input_ids': large['input_ids'][:2]}
    try:
        with inference_request(deadline=None), inference_batch(final=False):
            with pytest.raises(AcceleratorError if refusal == 'admission' else RuntimeError):
                session.run(None, large)
            if refusal == 'admission':
                assert not seen, 'a refused batch must not run to release memory'
            assert session.run(None, small) is output
            assert seen[-1][0] is small and seen[-1][1] is (refusal != 'unrelated')
            assert session.run(None, small) is output
            assert seen[-1][0] is small and not seen[-1][1], 'a completed retry must not keep forcing releases'
    finally:
        session.close()


@pytest.mark.parametrize('capacity_state', ['known', 'unknown', 'full'])
def test_arena_release_uses_the_current_admission_and_final_real_batch(tmp_path, capacity_state):
    import numpy as np
    from test_memory_budget import reading

    from daecore.inference.execution import (
        final_inference_batch,
        inference_batch,
        inference_request,
    )
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    def probe(provider):
        if capacity_state == 'unknown':
            return None
        return reading(provider=provider, used=10000 if capacity_state == 'full' else 4000)

    tracker = ModelMemory(CUDA_PROVIDER, None, owner=MemoryBudget(probe=probe))
    feeds = {'input_ids': np.ones((1, 32), dtype=np.int64)}
    output = [np.ones((1, 2))]
    releases = []

    class Native:
        def get_providers(self): return [CUDA_PROVIDER]
        def run(self, names, inputs, **kwargs):
            assert names is None and inputs is feeds
            options = kwargs.get('run_options')
            releases.append(options is not None)
            if options is not None:
                assert options.get_run_config_entry('memory.enable_memory_arena_shrinkage') == 'gpu:0'
            return output

    session = LockedSession(Native(), memory=tracker)
    try:
        # An agent's request keeps its arena between batches while memory allows.
        with inference_request(deadline=None):
            with inference_batch(final=False):
                assert session.run(None, feeds) is output
            # A caller stopping before its last batch must not launch a trim run.
            with pytest.raises(RuntimeError, match='cancelled'), inference_batch(final=False):
                raise RuntimeError('cancelled')
            assert final_inference_batch() is True and len(releases) == 1
            with inference_batch(final=True):
                assert session.run(None, feeds) is output
        assert releases == ([False, True] if capacity_state == 'known' else [True, True])
    finally:
        session.close()


def test_background_batches_release_their_arena_so_requests_find_memory():
    import numpy as np
    from test_memory_budget import reading

    from daecore.inference.execution import inference_batch, inference_request
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    tracker = ModelMemory(CUDA_PROVIDER, None, owner=MemoryBudget(probe=lambda provider: reading(provider=provider)))
    feeds = {'input_ids': np.ones((1, 32), dtype=np.int64)}
    releases = []

    class Native:
        def get_providers(self): return [CUDA_PROVIDER]
        def run(self, names, inputs, **kwargs):
            releases.append(kwargs.get('run_options') is not None)
            return [np.ones((1, 2))]

    session = LockedSession(Native(), memory=tracker)
    try:
        with inference_batch(final=False):
            session.run(None, feeds)
        with inference_request(deadline=None), inference_batch(final=False):
            session.run(None, feeds)
        assert releases == [True, False]
    finally:
        session.close()


def test_a_dispatched_request_budget_reaches_its_executor():
    from daecore.inference.execution import RequestBudget, request_budget, request_scope

    budget = RequestBudget(deadline=None)
    with request_scope(budget):
        assert request_budget() is budget
    with request_scope(None):
        assert request_budget() is None
    assert request_budget() is None


def test_pressure_discovered_after_native_execution_does_not_launch_another_run():
    import numpy as np
    from test_memory_budget import reading

    from daecore.inference.execution import inference_batch, inference_request
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    known = [True]
    calls = []
    tracker = ModelMemory(CUDA_PROVIDER, None, owner=MemoryBudget(
        probe=lambda provider: reading(provider=provider) if known[0] else None))

    class Native:
        def get_providers(self): return [CUDA_PROVIDER]
        def run(self, *_args, **kwargs):
            calls.append(kwargs.get('run_options'))
            known[0] = False
            return ['result']

    session = LockedSession(Native(), memory=tracker)
    try:
        with inference_request(deadline=None), inference_batch(final=False):
            assert session.run(None, {'input_ids': np.zeros((1, 32))}) == ['result']
        assert calls == [None]
    finally:
        session.close()


def test_finalizer_during_scheduler_initialization_defers_native_release(monkeypatch):
    import gc

    import daecore.lifecycle_gate as lifecycle
    from daecore.inference.execution import MODEL_SCHEDULER
    released = []
    class Native:
        def get_providers(self): return ['CPUExecutionProvider']
        def __del__(self): released.append('native')
    class Memory:
        def released(self): released.append('footprint')
    pending = [LockedSession(Native(), memory=Memory())]
    original = lifecycle.lifecycle_control_dir
    def directory():
        pending.clear()  # exactly the finalizer reentry that used to take the state lock twice
        gc.collect()
        assert released == []
        return original()
    monkeypatch.setattr(lifecycle, 'lifecycle_control_dir', directory)
    with MODEL_SCHEDULER.hold():
        assert released == ['native', 'footprint']
    assert released == ['native', 'footprint']
