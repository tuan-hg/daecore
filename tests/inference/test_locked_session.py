"""LockedSession serializes ONNX run() only for non-concurrent-safe providers.

DirectML drives one D3D12 command queue per InferenceSession and is not safe
for concurrent Run() (corrupts the native heap). CPU/CUDA are concurrency-safe,
so those sessions must NOT be serialized (the interactive query embedder is CPU
and is hit by every concurrent recall). Unknown providers serialize
conservatively. All non-run attributes delegate to the wrapped session.
"""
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
    assert wrapped._run_lock is not None
    _hammer(wrapped)
    assert sess._peak == 1, f"DML run() must serialize, saw peak={sess._peak}"


def test_cpu_session_runs_concurrently():
    sess = _FakeSession(['CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped._run_lock is None
    _hammer(wrapped)
    # CPU is concurrency-safe: calls must be allowed to overlap (no lock).
    assert sess._peak > 1, f"CPU run() must not serialize, saw peak={sess._peak}"


def test_cuda_session_runs_concurrently():
    sess = _FakeSession(['CUDAExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped._run_lock is None


def test_unknown_provider_is_serialized_conservatively():
    sess = _FakeSession(['SomeFutureNpuExecutionProvider', 'CPUExecutionProvider'])
    wrapped = LockedSession(sess)
    assert wrapped._run_lock is not None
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


def test_two_dml_sessions_are_serialized_cross_session():
    # DML is unsafe across DIFFERENT sessions on one device, so two distinct
    # DML LockedSessions must share ONE lock and never overlap. A per-session
    # lock would let them run concurrently (combined peak 2) and crash the GPU.
    meter = {'active': 0, 'peak': 0, 'lock': threading.Lock()}
    a = LockedSession(_SharedMeterSession(['DmlExecutionProvider', 'CPUExecutionProvider'], meter))
    b = LockedSession(_SharedMeterSession(['DmlExecutionProvider', 'CPUExecutionProvider'], meter))
    assert a._run_lock is b._run_lock is not None  # same shared device lock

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


def test_cpu_sessions_do_not_share_the_device_lock():
    # CPU is concurrency-safe and must stay lock-free (no shared lock), so two
    # CPU sessions can overlap.
    a = LockedSession(_FakeSession(['CPUExecutionProvider']))
    b = LockedSession(_FakeSession(['CPUExecutionProvider']))
    assert a._run_lock is None and b._run_lock is None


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
