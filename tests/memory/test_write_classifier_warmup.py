"""Write-classifier construction is serialized and built at most once.

Regression pin for the native heap-corruption (0xc0000374) that hit when the
WAL drainer lazily first-built the classifier's ONNX session
concurrently with a recall's embedder session on another thread. The fix
serializes construction under a lock and builds the session eagerly under it
(``write_classifier.get_write_classifier``), warmed at daemon startup like the embedder.

These tests prove the construct-once / reuse / fail-soft invariants. They
cannot reproduce the native crash itself (no real ONNX in unit scope) -- the
lock-serialized single construction is the mechanism that removes the race.
"""
from __future__ import annotations

import importlib
import threading
import time
from unittest import mock

import pytest

from daecore.memory import write_classifier


@pytest.fixture(autouse=True)
def _reset_classifier_singleton():
    """Each test starts with an unbuilt classifier and leaves it unbuilt."""
    importlib.reload(write_classifier)
    yield
    importlib.reload(write_classifier)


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

    def _load_default(providers=None, role=None, resident=False):
        clf = _FakeClassifier(build_calls, delay=0.05)
        instances.append(clf)
        return clf

    n = 12
    barrier = threading.Barrier(n)
    results: list = [None] * n

    def _worker(i):
        barrier.wait()  # release all at once to maximize construction pressure
        results[i] = write_classifier.get_write_classifier()

    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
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


@pytest.mark.parametrize('stage', ['load', 'warmup'])
def test_failure_degrades_to_none_without_rebuilding(stage):
    build_calls: list = []

    def _load_default(providers=None, role=None, resident=False):
        if stage == 'load':
            raise RuntimeError('model dir resolution blew up')
        return _FakeClassifier(build_calls, fail=True)

    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
        side_effect=_load_default,
    ) as load_default:
        first = write_classifier.get_write_classifier()
        second = write_classifier.get_write_classifier()

    assert first is None and second is None
    assert load_default.call_count == 1
    assert len(build_calls) == (stage == 'warmup')
    assert write_classifier.write_classifier_resident() is False


@pytest.mark.parametrize('entry', ['get', 'warm'])
def test_staging_in_progress_is_retried_until_a_classifier_is_ready(entry):
    """Another process staging the bundle says nothing about this build."""
    from daecore.inference.model.registry import ModelStagingInProgress

    calls: list = []
    build_calls: list = []
    recovered = _FakeClassifier(build_calls)

    def _load_default(providers=None, role=None, resident=False):
        calls.append(providers)
        if len(calls) == 1:
            raise ModelStagingInProgress('another stager holds the bundle lock')
        return recovered

    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
        side_effect=_load_default,
    ):
        if entry == 'get':
            with pytest.raises(ModelStagingInProgress):
                write_classifier.get_write_classifier()
        else:
            write_classifier.warm_write_classifier()
        assert write_classifier.write_classifier_resident() is False
        assert write_classifier.get_write_classifier() is recovered
        assert write_classifier.write_classifier_resident() is True
        assert write_classifier.get_write_classifier() is recovered
    assert len(calls) == 2
    assert len(build_calls) == 1


def test_unconfigured_classifier_is_none_and_cached():
    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
        return_value=None,
    ) as load_default:
        assert write_classifier.get_write_classifier() is None
        assert write_classifier.get_write_classifier() is None
    assert load_default.call_count == 1


def test_write_classifier_is_cpu_routed():
    """Without a configured accelerated profile, writes use CPU and their own
    placement role. Bulk classification must not determine this routing."""
    from daecore.inference.providers import write_classifier_providers

    captured: dict = {}

    def _load_default(providers=None, role=None, resident=False):
        captured['providers'] = providers
        captured['role'] = role
        captured['resident'] = resident
        return None  # availability is irrelevant; we assert the routing arg

    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
        side_effect=_load_default,
    ):
        write_classifier.get_write_classifier()

    assert captured['providers'] == write_classifier_providers()
    assert captured['providers'] == ['CPUExecutionProvider']
    # The write path names its own role so its incident circuits and
    # fallback tiers never borrow the bulk role's.
    from daecore.inference.profile import ModelRole

    assert captured['role'] is ModelRole.WRITE_CLASSIFICATION
    assert captured['resident'] is True


def test_warmup_builds_once_and_reuses_the_ready_classifier():
    build_calls: list = []

    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
        side_effect=lambda providers=None, role=None, resident=False: _FakeClassifier(build_calls),
    ):
        write_classifier.warm_write_classifier()  # must not raise
    assert len(build_calls) == 1  # warmup built the session on this thread

    # Idempotent: a second warm reuses the cached instance, no rebuild.
    with mock.patch(
        'daecore.inference.roles.classifier.load_default',
    ) as load_default2:
        write_classifier.warm_write_classifier()
    load_default2.assert_not_called()
