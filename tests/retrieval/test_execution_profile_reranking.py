"""Reranking distinguishes designed absence from runtime degradation."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from daecore.inference.directml_worker import DirectMLWorkerCrashed
from daecore.inference.lora_reranker import RerankerProviderUnavailable
from daecore.inference.profile import circuit
from daecore.inference.profile.registry import CUDA_V1, DML_V1
from tests.retrieval.test_searcher import searcher


@pytest.fixture(autouse=True)
def _reset_circuit():
    circuit.reset_all_for_tests()
    yield
    circuit.reset_all_for_tests()


def _empty_searcher():
    instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
    instance._reranker_lock = threading.RLock()
    instance._reranker_active = 0
    instance._reranker = None
    instance._reranker_warmed = False
    instance._reranker_init_attempted = False
    instance._reranker_failed_at = None
    instance._reranker_unserved = False
    instance._effective_reranker_model = lambda: 'daecore/gte-reranker-modernbert'
    return instance


def test_provider_failure_warns_and_keeps_fusion_order():
    instance = _empty_searcher()
    with mock.patch(
        'daecore.inference.profile.placement', CUDA_V1.placement,
    ), mock.patch(
        'daecore.inference.lora_reranker.make_reranker',
        side_effect=RerankerProviderUnavailable(
            'CUDAExecutionProvider is unavailable',
        ),
    ), mock.patch(
        'daecore.inference.providers.rerank_providers',
        return_value=['CPUExecutionProvider'],
    ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    assert instance._reranker_unserved is False
    assert 'reranker skipped' in stderr.getvalue()
    assert 'fusion-only' in stderr.getvalue()
    assert instance.rerank_degradation.code == 'rerank-failed'


def test_fusion_only_profile_is_designed_posture_not_degradation():
    instance = _empty_searcher()
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    # The warm-admission gate reads this: an unserved role is warm, not a
    # session that never primes.
    assert instance._reranker_unserved is True
    assert 'not served by the active execution profile' in stderr.getvalue()
    assert instance.rerank_degradation is None
    assert circuit.snapshot_all() == {}


def test_directml_worker_crash_keeps_recall_on_fusion_order():
    instance = _empty_searcher()
    with mock.patch(
        'daecore.inference.profile.placement', DML_V1.placement,
    ), mock.patch(
        'daecore.inference.lora_reranker.make_reranker',
        side_effect=DirectMLWorkerCrashed(
            exit_code=-1073741819,
            operation='create_session',
        ),
    ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    assert 'fusion-only' in stderr.getvalue()
    assert instance.rerank_degradation.code == 'rerank-failed'


def test_mid_rerank_worker_crash_returns_the_existing_fusion_order(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'first.md', 'query first')
    _put(instance, 'second.md', 'query second')
    instance._reranker = mock.Mock()
    instance._reranker_warmed = True
    instance._reranker.rerank.side_effect = DirectMLWorkerCrashed(
        exit_code=-1073741819, operation='run_session',
    )
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        result = instance.hybrid_search('query', [1.0, 0.0, 0.0])
    assert len(result) == 2
    assert all('fused_rank' not in row for row in result)
    assert instance._reranker is None
    assert instance.rerank_degradation.code == 'rerank-failed'
    assert 'returning fusion-order candidates' in stderr.getvalue()


def test_a_new_searcher_reads_the_rerank_placement_from_the_profile():
    """A searcher republished after an index swap has not run
    `_init_reranker`; it must still answer the warm-admission gate."""
    assert searcher._reranking_unserved() is True
    with mock.patch('daecore.inference.profile.placement', CUDA_V1.placement):
        assert searcher._reranking_unserved() is False


def test_an_unreadable_profile_reads_as_served():
    """The gate then refuses once and the background warm's `_init_reranker`
    reports the profile fault on its own path."""
    with mock.patch(
        'daecore.inference.profile.placement',
        side_effect=RuntimeError('profile record unreadable'),
    ):
        assert searcher._reranking_unserved() is False


def test_concurrent_warmers_construct_and_probe_one_session(monkeypatch):
    instance = _empty_searcher()
    competing = threading.Event()
    first = threading.Event()
    real_lock = threading.RLock()

    class ObservedLock:
        def __enter__(self):
            if first.is_set() and threading.current_thread().name.endswith('_1'):
                competing.set()
            real_lock.acquire()

        def __exit__(self, *_args):
            real_lock.release()

    instance._reranker_lock = ObservedLock()
    session = mock.Mock(batch_size=1, warmup_inputs=None)
    session.rerank.return_value = [0.5]

    def construct(**_kwargs):
        first.set()
        assert competing.wait(5), 'the second warmer did not reach the transition'
        return session

    factory = mock.Mock(side_effect=construct)
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_V1.placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.lora_reranker.make_reranker', factory)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='warm') as pool:
        one = pool.submit(instance._warm_reranker)
        assert first.wait(5)
        two = pool.submit(instance._warm_reranker)
        assert one.result(5) is True
        assert two.result(5) is True
    assert factory.call_count == session.rerank.call_count == 1


def test_failure_does_not_replace_an_active_session_or_relabel_another_call(native_text_searcher, monkeypatch):
    from daecore.inference.profile import ModelRole
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'first.md', 'query passage')
    running = threading.Event()
    finish = threading.Event()

    class Session:
        model_manifest_sha256 = 'a' * 64
        serving_realization_sha256 = 'b' * 64
        ranking_contract_sha256 = 'c' * 64

        def rerank(self, query, passages):
            if query == 'failing query':
                assert running.wait(5)
                raise RuntimeError('device reset')
            running.set()
            assert finish.wait(5)
            return [0.9] * len(passages)

    instance._reranker = Session()
    instance._reranker_unserved = False
    instance._reranker_init_attempted = True
    instance._reranker_failed_at = None
    instance._embedder_model = None
    instance._reranker_model = None
    instance._init_reranker = searcher.SemanticSearcher._init_reranker.__get__(instance)
    factory = mock.Mock(return_value=object())
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_V1.placement)
    monkeypatch.setattr('daecore.inference.profile.circuit.should_attempt', lambda _role: True)
    monkeypatch.setattr('daecore.inference.lora_reranker.make_reranker', factory)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        success = pool.submit(instance.hybrid_search, 'query', [1., 0., 0.])
        try:
            failed = pool.submit(instance.hybrid_search, 'failing query', [1., 0., 0.]).result(5)
            assert failed.rerank_degradation.code == 'rerank-failed'
            assert failed.calibration_binding is None
            assert instance._reranker_active == 1
            instance._init_reranker()
            factory.assert_not_called()
            failure_state = circuit.snapshot(ModelRole.RERANKING)
        finally:
            finish.set()
        succeeded = success.result(5)
    assert succeeded[0]['rerank_score'] == 0.9
    assert succeeded.calibration_binding.model_sha256 == 'a' * 64
    assert succeeded.rerank_degradation is None
    assert circuit.snapshot(ModelRole.RERANKING) == failure_state
    assert instance._reranker is None
    instance._init_reranker()
    factory.assert_called_once()
