"""Warm-up honors the configured rebuild policy and proves model execution."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from daecore.inference import profile, providers
from daecore.inference.model import registry
from daecore.inference.roles import lora_reranker
from daecore.server import lifecycle, model_residency, warmup
from tests._helpers.serving_index import config_for_index, create_index


@pytest.fixture
def warm_context(tmp_path, monkeypatch):
    path = tmp_path / 'index.db'
    create_index(path)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    with lifecycle.ServingContext(config_for_index(path)) as serving:
        yield serving


@pytest.mark.parametrize('skip', ['0', '1'])
def test_warmup_serves_pending_documents_without_dispatching_a_build(warm_context, monkeypatch, skip):
    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', skip)
    # Staleness and native model work are independent cost boundaries here.
    monkeypatch.setattr(warmup, 'index_is_stale', lambda _c: True)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    built = threading.Event()
    monkeypatch.setattr(warm_context.index_rebuilds, 'rebuild', lambda: built.set())
    warm_context.warm()
    assert warm_context.cold_component() is None
    assert not built.is_set()


def test_reranker_executes_after_embedder_execution_finishes(warm_context, monkeypatch):
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    embed_started, embed_finished = threading.Event(), threading.Event()
    reranker_opened = threading.Event()
    prime_observations = []

    def embed(texts, **_kwargs):
        embed_started.set()
        assert reranker_opened.wait(5)
        embed_finished.set()
        return [[0.0] * 768 for _ in texts]

    def construct(**_kwargs):
        assert embed_started.wait(5)
        reranker_opened.set()
        return SimpleNamespace(provider='CPUExecutionProvider', realization=None, weights_path=None,
                               rerank=lambda _q, passages, **_kw: (
            prime_observations.append(embed_finished.is_set()) or [0.5] * len(passages)
        ))

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(
        detail='test profile', realization='fixture', provider='CPUExecutionProvider'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    warm_context.warm()
    assert prime_observations == [True]
    assert warm_context.cold_component() is None


def test_failed_embedder_execution_cannot_become_ready(warm_context, monkeypatch):
    def embed(*_a, **_kw):
        raise RuntimeError('provider execution failed')
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    with pytest.raises(RuntimeError, match='critical embedder warm-up failed'):
        warm_context.warm()
    assert not warm_context.is_warm()


_WAITING = ('not enough free memory: needs 1,186 MiB, 325 MiB free; '
            'waiting for it to free, or close other programs that use memory')


def _memory_refusal():
    from daecore.inference.failures import AcceleratorError, FailureEvidence

    return AcceleratorError(
        'gpu_memory_insufficient', provider='CPUExecutionProvider', operation='session construction',
        detail='Available budget: 340787200 bytes; required: 1243611136 bytes.',
        evidence=FailureEvidence(stage='admission', scope='request', available_bytes=325 << 20,
                                 required_bytes=1186 << 20))


def test_a_model_refused_for_memory_waits_and_warms_once_memory_frees(warm_context, monkeypatch):
    """Other programs' memory use is temporary; a service that gave up would stay failed until restarted."""
    monkeypatch.setattr(warmup, '_MEMORY_RETRY_FIRST_SECONDS', 0.0)
    seen = []

    def construct(**_kw):
        seen.append(warm_context.readiness.snapshot().detail)
        if len(seen) <= 2:
            raise _memory_refusal()
        return SimpleNamespace(embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts])

    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    warm_context.warm()

    assert seen == [None, _WAITING, _WAITING]
    assert warm_context.cold_component() is None
    assert warm_context.readiness.snapshot().detail is None


def test_a_service_stopping_ends_the_wait_for_memory(warm_context, monkeypatch):
    monkeypatch.setattr(warmup, '_MEMORY_RETRY_FIRST_SECONDS', 600.0)
    refused, outcome = threading.Event(), []

    def construct(**_kw):
        refused.set()
        raise _memory_refusal()

    def warm():
        try:
            warm_context.warm()
        except RuntimeError as exc:
            outcome.append(str(exc))

    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    waiting = threading.Thread(target=warm)
    waiting.start()
    assert refused.wait(30)
    warm_context.close()
    waiting.join(30)

    assert not waiting.is_alive(), 'the wait for memory outlived the service'
    assert outcome == ['critical embedder warm-up failed: serving resources have closed']


def test_warmup_waits_for_cache_ownership_before_running_inference(warm_context, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout

    from daecore.inference.model import cache

    claiming, executed = threading.Event(), threading.Event()
    held, release = threading.Event(), threading.Event()
    other_runtime = tmp_path / 'other-runtime'
    publish = cache.atomic_write_bytes
    leases = []

    def publish_other_lease(path, payload):
        if json.loads(payload)['runtime_path'] == str(other_runtime.resolve()):
            held.set()
            assert release.wait(5), 'test did not release the other ownership writer'
        return publish(path, payload)

    def register(_model, *, wait):
        claiming.set()
        leases.append(cache.record_runtime_lease(
            (), runtime_path=tmp_path / 'runtime', lock_timeout=None if wait else 0.0,
        ))

    def embed(texts, **_kwargs):
        executed.set()
        return [[0.0] * 768 for _ in texts]

    monkeypatch.setattr(registry, 'register_embed_model', register)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setattr(cache, 'atomic_write_bytes', publish_other_lease)
    with ThreadPoolExecutor(max_workers=2) as pool:
        other = pool.submit(cache.record_runtime_lease, (), runtime_path=other_runtime)
        try:
            assert held.wait(5), 'the other ownership writer did not acquire its guard'
            query = pool.submit(warm_context.embed, 'blocked foreground query')
            with pytest.raises(TimeoutError, match='model cache lock timed out'):
                query.result(timeout=0.5)
            claiming.clear()
            warmup = pool.submit(warm_context.warm)
            assert claiming.wait(5), 'warmup did not reach the ownership writer'
            with pytest.raises(FutureTimeout):
                warmup.result(timeout=0.2)
            assert not executed.is_set()
        finally:
            release.set()
            other.result(timeout=5)
        warmup.result(timeout=5)
    assert len(leases) == 1 and leases[0].is_file()
    assert executed.is_set()
    assert warm_context.cold_component() is None


@pytest.mark.parametrize('mode', ['request', 'startup', 'startup_timeout'])
def test_reranker_cache_contention_respects_its_caller(warm_context, monkeypatch, tmp_path, mode):
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout

    from daecore.inference.model import cache
    from daecore.inference.profile import reset_breakers_for_tests

    reset_breakers_for_tests()
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    claiming, executed = threading.Event(), threading.Event()
    held, release = threading.Event(), threading.Event()
    other_runtime = tmp_path / 'other-runtime'
    publish = cache.atomic_write_bytes

    def publish_other_lease(path, payload):
        if json.loads(payload)['runtime_path'] == str(other_runtime.resolve()):
            held.set()
            assert release.wait(5), 'test did not release the other cache writer'
        return publish(path, payload)

    monkeypatch.setattr(cache, 'atomic_write_bytes', publish_other_lease)

    def construct(*, wait, cache_wait, **_kwargs):
        assert wait is False, 'startup must not queue behind a bundle download'
        claiming.set()
        # A startup claim waits for the cache, briefly when its wait is to run out.
        cache.record_runtime_lease(
            (), runtime_path=tmp_path / 'runtime',
            lock_timeout=(0.2 if mode == 'startup_timeout' else 5.0) if cache_wait else 0.0,
        )
        return SimpleNamespace(provider='CPUExecutionProvider', realization=None, weights_path=None,
                               rerank=lambda _q, passages, **_kw: (
            executed.set() or [0.5] * len(passages)
        ))

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(
        detail='test profile', realization='fixture', provider='CPUExecutionProvider'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    searcher = warm_context.searcher(allow_build=False)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            other = pool.submit(cache.record_runtime_lease, (), runtime_path=other_runtime)
            try:
                assert held.wait(5), 'the other cache writer did not acquire its guard'
                work = pool.submit(searcher.reranker.prepare if mode == 'request' else warm_context.warm)
                assert claiming.wait(5), 'reranker did not attempt its cache claim'
                if mode == 'startup':
                    with pytest.raises(FutureTimeout):
                        work.result(timeout=0.2)
                    assert not executed.is_set()
                else:
                    work.result(timeout=2)
                    assert searcher.reranker.status == 'fallback'
                    assert 'model cache lock timed out' in searcher.reranker.degradation.reason
            finally:
                release.set()
                other.result(timeout=5)
            work.result(timeout=5)
        if mode == 'startup':
            assert executed.is_set()
            assert searcher.reranker.degradation is None
            assert warm_context.cold_component() is None
        else:
            assert not executed.is_set()
    finally:
        reset_breakers_for_tests()
