"""Accelerator batches share a memory boundary; CPU calls remain concurrent."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference._locked_session import LockedSession  # noqa: E402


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


def test_dml_session_is_serialized():
    sess = _FakeSession(['DmlExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    _hammer(wrapped)
    assert sess._peak == 1, f"DML run() must serialize, saw peak={sess._peak}"


def test_cpu_session_runs_concurrently():
    sess = _FakeSession(['CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    _hammer(wrapped)
    # CPU is concurrency-safe: calls must be allowed to overlap (no lock).
    assert sess._peak > 1, f"CPU run() must not serialize, saw peak={sess._peak}"


def test_cpu_call_does_not_wait_on_a_busy_gpu_gate():
    from daecore.inference.execution import ACCELERATOR_GATE, inference_request

    entered, finish = threading.Event(), threading.Event()

    def gpu():
        with ACCELERATOR_GATE.hold():
            entered.set()
            assert finish.wait(2)

    thread = threading.Thread(target=gpu)
    thread.start()
    try:
        assert entered.wait(1)
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = 0
            assert LockedSession(_FakeSession(['CPUExecutionProvider'])).run(None, {}) == ['ok']
            assert budget.wait_remaining == 0
    finally:
        finish.set()
        thread.join(2)


def test_cuda_session_returns_unused_working_memory_after_the_run():
    sess = _FakeSession(['CUDAExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped._run_options.get_run_config_entry('memory.enable_memory_arena_shrinkage') == 'gpu:0'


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


@pytest.mark.parametrize('provider', ['DmlExecutionProvider', 'CUDAExecutionProvider'])
def test_two_accelerator_sessions_are_serialized_cross_session(provider):
    # DML is unsafe across DIFFERENT sessions on one device, so two distinct
    # DML LockedSessions must share ONE lock and never overlap. A per-session
    # lock would let them run concurrently (combined peak 2) and crash the GPU.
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
    assert meter['peak'] == 1, f"cross-session DML must serialize, saw peak={meter['peak']}"


def test_native_timing_excludes_waiting_for_the_shared_gate(monkeypatch):
    from daecore.inference import _locked_session as module

    waiting = threading.Event()
    mutex = threading.Lock()
    clock = [0.0]

    class Gate:
        def hold(self):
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

    monkeypatch.setattr(module, 'ACCELERATOR_GATE', Gate())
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
    sess = _FakeSession(['DmlExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped.run(None, {}) == ['ok']


def test_missing_attribute_raises_not_recurses():
    wrapped = LockedSession(_FakeSession(['CPUExecutionProvider']))
    with pytest.raises(AttributeError):
        _ = wrapped.does_not_exist
    # internal-name guard: a missing underscore attr must raise, never recurse.
    with pytest.raises(AttributeError):
        _ = wrapped._not_a_real_internal
