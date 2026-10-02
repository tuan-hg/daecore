"""Reranking distinguishes designed absence from runtime degradation."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.execution import TEMPORARY_ACCELERATOR_CODES
from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable
from tests.retrieval.test_searcher import searcher

CPU_PROFILE, CUDA_PROFILE, VULKAN_PROFILE = (
    execution_profile.profile_for_mode(mode) for mode in ('cpu', 'cuda', 'vulkan')
)


def _empty_searcher():
    instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
    instance._reranker_lock = threading.RLock()
    instance._reranker_warm_lock = threading.Lock()
    instance._reranker_active = 0
    instance._reranker = None
    instance._reranker_warmed = False
    instance._reranker_init_attempted = False
    instance._reranker_failed_at = None
    instance._reranker_unserved = False
    instance._effective_reranker_model = lambda: 'daecore/ettin-150m-memory-reranker-ft-v1'
    return instance


@pytest.mark.parametrize('profile', [CUDA_PROFILE, VULKAN_PROFILE], ids=lambda profile: profile.mode)
def test_provider_failure_warns_and_keeps_fusion_order(profile):
    instance = _empty_searcher()
    with mock.patch(
        'daecore.inference.profile.placement', profile.placement,
    ), mock.patch(
        'daecore.inference.roles.lora_reranker.make_reranker',
        side_effect=RerankerProviderUnavailable(
            'CUDAExecutionProvider is unavailable',
        ),
    ), mock.patch(
        'daecore.inference.providers.rerank_providers',
        return_value=['CPUExecutionProvider'],
    ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance.prepare_reranker()

    assert instance._reranker is None
    assert instance._reranker_unserved is False
    assert 'reranker skipped' in stderr.getvalue()
    assert 'fusion-only' in stderr.getvalue()
    assert instance.rerank_degradation.code == 'rerank-failed'


def test_cpu_fusion_only_profile_is_designed_posture_not_degradation():
    instance = _empty_searcher()
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr, mock.patch(
        'daecore.inference.profile.placement', CPU_PROFILE.placement,
    ), mock.patch('daecore.inference.roles.lora_reranker.make_reranker') as factory:
        instance.prepare_reranker()

    assert instance._reranker is None
    # The warm-admission gate reads this: an unserved role is warm, not a
    # session that never primes.
    assert instance._reranker_unserved is True
    assert 'not served by the active execution profile' in stderr.getvalue()
    assert instance.rerank_degradation is None
    assert execution_profile.breaker_snapshots() == {}
    factory.assert_not_called()


@pytest.mark.parametrize('code', sorted(TEMPORARY_ACCELERATOR_CODES))
def test_temporary_pressure_keeps_the_session_but_reports_fallback_until_success(code, capsys):
    from daecore.inference.execution import AcceleratorError

    instance = _empty_searcher()
    instance._reranker = session = object()
    instance._reranker_warmed = True
    error = AcceleratorError(code, provider='CUDAExecutionProvider')
    instance._reranker_failed(session, error, context='warmup probe failed')
    assert instance._reranker is session
    assert instance.reranker_status == 'fallback'
    assert 'warmup probe failed: AcceleratorError:' in capsys.readouterr().err
    instance._reranker_succeeded(session)
    assert instance.reranker_status == 'warm'
    assert instance.rerank_degradation is None


def test_warmup_rechecks_a_retained_session_after_pressure_cools(monkeypatch):
    from daecore.inference.execution import AcceleratorError

    instance = _empty_searcher()
    instance._reranker = session = mock.Mock(batch_size=1, warmup_inputs=None)
    instance._reranker_init_attempted = True
    instance._reranker_warmed = True
    session.rerank.return_value = [.9]
    instance._reranker_failed(session, AcceleratorError('gpu_queue_timeout'))
    allowed = [False]
    monkeypatch.setattr(execution_profile, 'should_attempt', lambda role: allowed[0])
    assert instance.warm_reranker() is False
    session.rerank.assert_not_called()
    allowed[0] = True
    assert instance.warm_reranker() is True
    session.rerank.assert_called_once()
    assert instance.reranker_status == 'warm' and instance.rerank_degradation is None


def test_served_session_does_not_reread_profile_placement(monkeypatch):
    instance = _empty_searcher()
    instance._reranker = session = mock.Mock(_provider='CUDAExecutionProvider')
    instance._reranker_init_attempted = True

    def unexpected(*args):
        raise AssertionError('a warm session reread profile state')

    monkeypatch.setattr('daecore.inference.profile.placement', unexpected)
    with instance._reranker_session() as (actual, degradation):
        assert actual is session and degradation is None


def test_shared_cooldown_cannot_silently_disable_an_existing_session():
    from daecore.inference.execution import AcceleratorError
    from daecore.inference.profile import ModelRole

    instance = _empty_searcher()
    instance._reranker = mock.Mock()
    instance._reranker_init_attempted = True
    instance._rerank_degradation = None
    execution_profile.note_failure(ModelRole.RERANKING, AcceleratorError('gpu_queue_timeout'))
    with instance._reranker_session() as (session, degradation):
        assert session is None and degradation.code == 'gpu_cooling'


def test_warmup_cannot_block_request_completion_or_revive_a_retired_session():
    instance = _empty_searcher()
    instance._reranker_init_attempted = True
    running, finish = threading.Event(), threading.Event()

    def warm(*args, **kwargs):
        running.set()
        assert finish.wait(2)
        return [.9]

    instance._reranker = session = mock.Mock(batch_size=1, warmup_inputs=None, rerank=warm)
    with ThreadPoolExecutor(max_workers=2) as pool:
        warming = pool.submit(instance.warm_reranker)
        try:
            assert running.wait(1)
            failure = pool.submit(instance._reranker_failed, session, RuntimeError('device lost'))
            assert failure.result(timeout=.5).code == 'rerank-failed'
            assert instance._reranker is None and instance._reranker_active == 1
        finally:
            finish.set()
        assert warming.result(timeout=1) is False
    assert instance._reranker_active == 0 and instance.reranker_status == 'fallback'


def test_vulkan_allocation_failure_retires_a_poisoned_session_without_a_provider_incident():
    from daecore.inference.execution import AcceleratorError
    from daecore.inference.profile import ModelRole

    instance = _empty_searcher()
    instance._reranker = session = mock.Mock(_provider='WebGpuExecutionProvider')
    instance._reranker_failed(session, AcceleratorError('gpu_allocation_failed', fault_kind='capacity'))
    assert instance._reranker is None
    snapshot = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    assert snapshot.temporary and snapshot.consecutive_failures == 0


def test_pressure_is_visible_in_attempts_without_recording_a_provider_fault(native_text_searcher, monkeypatch):
    from daecore.inference.execution import AcceleratorError
    from daecore.observability import rolling
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'pressure.md', 'query passage')
    instance._reranker = mock.Mock()
    instance._reranker.rerank.side_effect = AcceleratorError('gpu_queue_timeout')
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    result = instance.hybrid_search('query', [1., 0., 0.])
    assert result.rerank_degradation.code == 'gpu_queue_timeout'
    assert rolling.rerank_degraded_count(rolling.RERANK_ATTEMPTS.snapshot()) == 1
    assert rolling.FAULTS.snapshot()['count'] == 0


def test_new_searcher_preserves_the_temporary_nature_of_a_shared_cooldown(monkeypatch):
    from daecore.inference.execution import AcceleratorError
    from daecore.inference.profile import ModelRole

    execution_profile.note_failure(ModelRole.RERANKING, AcceleratorError('gpu_queue_timeout'))
    instance = _empty_searcher()
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    instance.prepare_reranker()
    assert instance.rerank_degradation.code == 'gpu_cooling'


def test_mid_rerank_execution_failure_returns_the_existing_fusion_order(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'first.md', 'query first')
    _put(instance, 'second.md', 'query second')
    instance._reranker = mock.Mock()
    instance._reranker_warmed = True
    instance._reranker.rerank.side_effect = RuntimeError('CUDA execution failed')
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        result = instance.hybrid_search('query', [1.0, 0.0, 0.0])
    assert len(result) == 2
    assert all('fused_rank' not in row for row in result)
    assert instance._reranker is None
    assert instance.rerank_degradation.code == 'rerank-failed'
    assert 'returning fusion-order candidates' in stderr.getvalue()


@pytest.mark.parametrize('profile', [CUDA_PROFILE, VULKAN_PROFILE], ids=lambda profile: profile.mode)
def test_a_new_searcher_reads_the_rerank_placement_from_the_profile(profile):
    """A searcher republished after an index swap has not run
    `prepare_reranker`; it must still answer the warm-admission gate."""
    assert searcher._reranking_unserved() is True
    with mock.patch('daecore.inference.profile.placement', profile.placement):
        assert searcher._reranking_unserved() is False


def test_an_unreadable_profile_reads_as_served():
    """The gate then refuses once and the background warm's `prepare_reranker`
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

    instance._reranker_warm_lock = ObservedLock()
    session = mock.Mock(batch_size=1, warmup_inputs=None)
    session.rerank.return_value = [0.5]

    def construct(**_kwargs):
        first.set()
        assert competing.wait(5), 'the second warmer did not reach the transition'
        return session

    factory = mock.Mock(side_effect=construct)
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='warm') as pool:
        one = pool.submit(instance.warm_reranker)
        assert first.wait(5)
        two = pool.submit(instance.warm_reranker)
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
    instance.prepare_reranker = searcher.SemanticSearcher.prepare_reranker.__get__(instance)
    factory = mock.Mock(return_value=object())
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.profile.should_attempt', lambda _role: True)
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        success = pool.submit(instance.hybrid_search, 'query', [1., 0., 0.])
        try:
            failed = pool.submit(instance.hybrid_search, 'failing query', [1., 0., 0.]).result(5)
            assert failed.rerank_degradation.code == 'rerank-failed'
            assert failed.calibration_binding is None
            assert instance._reranker_active == 1
            instance.prepare_reranker()
            factory.assert_not_called()
            failure_state = execution_profile.breaker_snapshot(ModelRole.RERANKING)
        finally:
            finish.set()
        succeeded = success.result(5)
    assert succeeded[0]['rerank_score'] == 0.9
    assert succeeded.calibration_binding.model_sha256 == 'a' * 64
    assert succeeded.rerank_degradation is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == failure_state
    assert instance._reranker is None
    instance.prepare_reranker()
    factory.assert_called_once()
