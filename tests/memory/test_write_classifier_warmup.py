"""Write-classifier construction is serialized and built at most once.

Regression pin for the native heap-corruption (0xc0000374) that hit when the
WAL drainer lazily first-built the classifier's ONNX session
concurrently with a recall's embedder session on another thread. The fix
serializes construction under a lock and builds the session eagerly under it
(``engine._get_write_classifier``), warmed at daemon startup like the embedder.

These tests prove the construct-once / reuse / fail-soft invariants. They
cannot reproduce the native crash itself (no real ONNX in unit scope) -- the
lock-serialized single construction is the mechanism that removes the race.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory import engine as _engine  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_classifier_singleton():
    """Each test starts with an unbuilt classifier and leaves it unbuilt."""
    _engine._write_classifier = None
    _engine._write_classifier_loaded = False
    yield
    _engine._write_classifier = None
    _engine._write_classifier_loaded = False


class _FakeClassifier:
    """Stands in for FacetClassifier. ``classify`` simulates the lazy
    ONNX session build that the real class performs on first call: it records
    the build and optionally stalls so concurrent callers would overlap in the
    critical section if construction were NOT serialized."""

    def __init__(self, build_calls, *, fail=False, delay=0.0):
        self._build_calls = build_calls
        self._fail = fail
        self._delay = delay

    def classify(self, text):
        self._build_calls.append((threading.get_ident(), text))
        if self._delay:
            time.sleep(self._delay)
        if self._fail:
            raise RuntimeError('onnx session build blew up')
        return mock.Mock(name='FacetStamps')


def test_concurrent_callers_build_session_exactly_once():
    build_calls: list = []
    instances: list = []

    def _load_default(providers=None, role=None):
        clf = _FakeClassifier(build_calls, delay=0.05)
        instances.append(clf)
        return clf

    n = 12
    barrier = threading.Barrier(n)
    results: list = [None] * n

    def _worker(i):
        barrier.wait()  # release all at once to maximize construction pressure
        results[i] = _engine._get_write_classifier()

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=_load_default,
    ) as load_default:
        ts = [threading.Thread(target=_worker, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    # Exactly one construction + one session build despite N racing callers.
    # The lockless lazy path this replaced would build one InferenceSession per
    # thread (n constructions) -- the concurrent native construction race.
    assert load_default.call_count == 1
    assert len(instances) == 1
    assert len(build_calls) == 1
    assert build_calls[0][1] == 'warmup'
    assert all(r is instances[0] for r in results)


def test_build_failure_degrades_to_none_without_rebuild_storm():
    build_calls: list = []
    instances: list = []

    def _load_default(providers=None, role=None):
        clf = _FakeClassifier(build_calls, fail=True)
        instances.append(clf)
        return clf

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=_load_default,
    ) as load_default:
        first = _engine._get_write_classifier()
        second = _engine._get_write_classifier()
        third = _engine._get_write_classifier()

    assert first is None and second is None and third is None
    # A failed build is cached: load_default + the warmup classify each fire
    # once, never re-attempting the doomed native build on every later write.
    assert load_default.call_count == 1
    assert len(build_calls) == 1


def test_load_default_raising_degrades_to_none_without_rebuild_storm():
    """A raise from load_default ITSELF (model-dir resolve / backend detect /
    __init__) — not just the warmup classify — must degrade to None and be
    cached. Else the exception propagates through remember() and every later
    write re-attempts the doomed build (the rebuild storm the invariant forbids).
    """
    calls: list = []

    def _load_default(providers=None, role=None):
        calls.append(providers)
        raise RuntimeError('model dir resolution blew up')

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=_load_default,
    ):
        first = _engine._get_write_classifier()   # must NOT raise
        second = _engine._get_write_classifier()
        third = _engine._get_write_classifier()

    assert first is None and second is None and third is None
    # The doomed build is attempted exactly once, then cached as None.
    assert len(calls) == 1


def test_staging_in_progress_is_a_wait_not_a_cached_failure():
    """Another process staging the bundle says nothing about this build."""
    from daecore.inference.model.registry import ModelStagingInProgress

    calls: list = []

    def _load_default(providers=None, role=None):
        calls.append(providers)
        if len(calls) == 1:
            raise ModelStagingInProgress('another stager holds the bundle lock')
        return None

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=_load_default,
    ):
        with pytest.raises(ModelStagingInProgress):
            _engine._get_write_classifier()
        assert _engine.write_classifier_resident() is False
        assert _engine._get_write_classifier() is None
        assert _engine._get_write_classifier() is None
    # The staging wait is retried; the later unconfigured answer is cached.
    assert len(calls) == 2


def test_unconfigured_classifier_is_none_and_cached():
    with mock.patch(
        'daecore.inference.classifier.load_default',
        return_value=None,
    ) as load_default:
        assert _engine._get_write_classifier() is None
        assert _engine._get_write_classifier() is None
    assert load_default.call_count == 1


def test_write_classifier_is_cpu_routed():
    """The shared write classifier MUST pin CPU providers, not the GPU/DML
    default: it is a process-wide singleton built on the warmup thread and run
    from the drainer / public store.remember() on other threads, and DML
    sessions are thread-affine (cross-thread run crashes the GPU). CPU is
    thread-safe; the async write path makes its latency invisible."""
    from daecore.inference.providers import write_classifier_providers

    captured: dict = {}

    def _load_default(providers=None, role=None):
        captured['providers'] = providers
        captured['role'] = role
        return None  # availability is irrelevant; we assert the routing arg

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=_load_default,
    ):
        _engine._get_write_classifier()

    assert captured['providers'] == write_classifier_providers()
    assert captured['providers'] == ['CPUExecutionProvider']
    # The write path names its own role so its incident circuits and
    # fallback tiers never borrow the bulk role's.
    from daecore.inference.profile import ModelRole

    assert captured['role'] is ModelRole.WRITE_CLASSIFICATION


def test_warm_write_classifier_builds_once_and_swallows():
    build_calls: list = []

    with mock.patch(
        'daecore.inference.classifier.load_default',
        side_effect=lambda providers=None, role=None: _FakeClassifier(build_calls),
    ):
        _engine.warm_write_classifier()  # must not raise
    assert len(build_calls) == 1  # warmup built the session on this thread

    # Idempotent: a second warm reuses the cached instance, no rebuild.
    with mock.patch(
        'daecore.inference.classifier.load_default',
    ) as load_default2:
        _engine.warm_write_classifier()
    load_default2.assert_not_called()
