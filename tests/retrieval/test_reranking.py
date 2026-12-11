"""Reranking distinguishes designed absence from runtime degradation, and one lifetime owns each session."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from daecore.inference import execution
from daecore.inference import profile as execution_profile
from daecore.inference.failures import (
    CALLER_LIMIT_CODES,
    TEMPORARY_ACCELERATOR_CODES,
    AcceleratorError,
)
from daecore.inference.profile import ModelRole
from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable
from daecore.retrieval.reranking import RerankerLifetime, resolve_rerank_mode
from tests._helpers.reranking import RerankerSession, serving_reranker

CPU_PROFILE, CUDA_PROFILE, VULKAN_PROFILE = (
    execution_profile.profile_for_mode(mode) for mode in ('cpu', 'cuda', 'vulkan')
)
MODEL_ID = 'daecore/ettin-150m-memory-reranker-ft-v1'


@pytest.mark.parametrize('phase', ['prepare', 'score'])
def test_queue_fault_neither_retires_a_reranker_nor_changes_its_breaker(monkeypatch, phase):
    from daecore._exclusive_lock import ExecutionQueueLockError

    monkeypatch.setattr(execution_profile, 'placement', CUDA_PROFILE.placement)
    fault = ExecutionQueueLockError('native', 13, 5)
    factory = mock.Mock(side_effect=fault if phase == 'prepare' else None)
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    lifetime = RerankerLifetime(MODEL_ID)
    before = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    if phase == 'prepare':
        run = lifetime.prepare
    else:
        lifetime.prepare()
        session = factory.return_value

        def run():
            lifetime.failed(session, fault)
    with pytest.raises(ExecutionQueueLockError) as caught:
        run()
    assert caught.value is fault
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == before
    if phase == 'score':
        with lifetime.session() as (retained, degradation):
            assert retained is session and degradation is None
        assert factory.call_count == 1


def test_frozen_borrow_never_constructs_a_cold_reranker(monkeypatch):
    from daecore import read_posture
    from daecore.inference.roles import lora_reranker

    monkeypatch.setattr(execution_profile, 'placement', CUDA_PROFILE.placement)
    factory = mock.Mock()
    monkeypatch.setattr(lora_reranker, 'make_reranker', factory)
    lifetime = RerankerLifetime()
    with read_posture.bind(object()), lifetime.session() as (session, _degradation):
        assert session is None
    factory.assert_not_called()
    # Ordinary calls retain their existing lazy construction after thaw.
    with lifetime.session() as (session, _degradation):
        assert session is factory.return_value
    factory.assert_called_once()


@pytest.mark.parametrize('mode,expected', [(None, 'replace'), ('off', 'off'), ('replace', 'replace'),
                                           ('REPLACE', 'replace')])
def test_rerank_mode_uses_the_shared_public_rule(monkeypatch, mode, expected):
    if mode is None:
        monkeypatch.delenv('DAECORE_RERANK_MODE', raising=False)
    else:
        monkeypatch.setenv('DAECORE_RERANK_MODE', mode)
    assert resolve_rerank_mode() == expected


def test_an_unknown_rerank_mode_is_refused_not_served(monkeypatch):
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'merge')
    with pytest.raises(ValueError, match='must be `replace` or `off`'):
        resolve_rerank_mode()


@pytest.mark.parametrize('profile', [CUDA_PROFILE, VULKAN_PROFILE], ids=lambda profile: profile.mode)
def test_provider_failure_warns_and_keeps_fusion_order(profile, monkeypatch):
    monkeypatch.setattr('daecore.inference.profile.placement', profile.placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker',
                        mock.Mock(side_effect=RerankerProviderUnavailable('CUDAExecutionProvider is unavailable')))
    lifetime = RerankerLifetime(MODEL_ID)
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        lifetime.prepare()

    # A served role that failed to load: fallback, not the designed fusion-only posture.
    assert lifetime.status == 'fallback'
    assert 'reranker skipped' in stderr.getvalue()
    assert 'fusion-only' in stderr.getvalue()
    assert lifetime.degradation.code == 'rerank-failed'


# A call whose own time ran out is told as a reranker too slow for the call, as a stopped pass is.
_CALLER_OUTCOME = {'gpu_request_deadline': 'rerank_time_limited'}


@pytest.mark.parametrize('code', sorted(CALLER_LIMIT_CODES))
def test_a_build_that_ran_out_of_its_callers_time_degrades_only_that_caller(monkeypatch, code):
    built = mock.Mock(provider='CUDAExecutionProvider', weights_path=None)
    factory = mock.Mock(side_effect=[AcceleratorError(code, provider='CUDAExecutionProvider'), built])
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    lifetime = RerankerLifetime(MODEL_ID)
    before = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    with lifetime.session() as (session, degradation):
        assert session is None and degradation.code == _CALLER_OUTCOME.get(code, code)
    # Nothing failed for anyone else: no published degradation, cooling or failed state.
    assert lifetime.degradation is None and lifetime.status == 'cold'
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == before
    with lifetime.session() as (session, degradation):
        assert session is built and degradation is None


def test_a_late_success_from_an_older_generation_neither_warms_nor_clears_the_reranker(monkeypatch):
    from daecore.inference.failures import FailureEvidence
    from daecore.inference.role_health import ROLE_HEALTH

    session = RerankerSession()
    session.provider = 'CUDAExecutionProvider'
    session.execution_identity = ('first', 1)
    lifetime = serving_reranker(monkeypatch, session, MODEL_ID)
    ROLE_HEALTH.failed(ModelRole.RERANKING, AcceleratorError(
        'gpu_worker_failed', provider='CUDAExecutionProvider', operation='run_session',
        evidence=FailureEvidence(scope='worker', worker_generation=2, attempt_id='a-2')),
        provider='CUDAExecutionProvider')
    assert not lifetime.succeeded(session)
    assert lifetime.status == 'cold'
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on('CUDAExecutionProvider') is not None
    session.execution_identity = ('replacement', 2)
    assert lifetime.succeeded(session) and lifetime.status == 'warm'


def test_a_cpu_reranker_failure_and_its_cooling_are_worded_for_cpu_work(monkeypatch):
    session = RerankerSession()
    lifetime = serving_reranker(monkeypatch, session, MODEL_ID)
    refusal = AcceleratorError('gpu_memory_insufficient', provider='CPUExecutionProvider', operation='batch admission')
    assert 'GPU' not in lifetime.failed(session, refusal).message
    with lifetime.session() as (retained, cooling):
        assert retained is None and cooling.code == 'gpu_cooling' and 'GPU' not in cooling.message


def test_the_cpu_profile_builds_its_cpu_reranker(monkeypatch):
    factory = mock.Mock(return_value=mock.Mock(provider='CPUExecutionProvider', weights_path=None))
    monkeypatch.setattr('daecore.inference.profile.placement', CPU_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    lifetime = RerankerLifetime(MODEL_ID)
    lifetime.prepare()

    assert factory.call_args.kwargs['providers'] == ['CPUExecutionProvider']
    with lifetime.session() as (session, degradation):
        assert session is factory.return_value and degradation is None


@pytest.mark.parametrize('profile', [CPU_PROFILE, CUDA_PROFILE, VULKAN_PROFILE], ids=lambda profile: profile.mode)
def test_a_new_lifetime_is_cold_until_it_ranks_and_off_only_by_the_operator(profile, monkeypatch):
    """An unprepared serving owner must still answer the warm-admission gate."""
    monkeypatch.setattr('daecore.inference.profile.placement', profile.placement)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    assert RerankerLifetime().status == 'cold'
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    assert RerankerLifetime().status == 'off'


def test_recall_loads_the_reranker_without_waiting_for_a_download(monkeypatch):
    """Recall never queues behind another process's model download."""
    calls = []
    sentinel = object()
    # The active profile must SERVE reranking for construction to happen at
    # all; CUDA is the release's qualified reranker placement.
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers',
                        lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker',
                        lambda **kwargs: calls.append(kwargs) or sentinel)

    with RerankerLifetime(MODEL_ID).session() as (session, degradation):
        assert session is sentinel and degradation is None
    assert calls[0]['wait'] is False
    assert calls[0]['cache_wait'] is False
    assert calls[0]['model_id'] == MODEL_ID
    assert calls[0]['providers'] == ['CUDAExecutionProvider', 'CPUExecutionProvider']


def test_warm_executes_one_representative_batch(monkeypatch):
    calls = []

    class Session(RerankerSession):
        def rerank(self, query, passages, batch_size=16):
            passages = list(passages)
            calls.append((query, passages, batch_size))
            return [0.0] * len(passages)

    lifetime = serving_reranker(monkeypatch, Session())
    assert lifetime.status == 'cold'
    assert lifetime.warm()
    assert lifetime.status == 'warm'
    assert len(calls) == 1
    query, passages, batch_size = calls[0]
    assert (query, len(passages), batch_size) == ('warmup retrieval query', 16, 16)


@pytest.mark.parametrize('probe', [
    pytest.param(lambda passages: (_ for _ in ()).throw(RuntimeError('probe failed')), id='raises'),
    pytest.param(lambda passages: [0.0], id='wrong-shape'),
])
def test_a_failed_warmup_probe_tears_the_session_down_into_backoff(monkeypatch, probe):
    """A session whose probe failed must not stay installed: recall invokes
    any installed session, so the next recall would pay the deferred
    first-inference work inline. The failed/backoff state also reads as
    serve-fusion-only to the warm-admission gate."""
    session = mock.Mock(batch_size=16, warmup_inputs=None, provider='CPUExecutionProvider', weights_path=None)
    session.rerank.side_effect = lambda _query, passages, batch_size: probe(passages)
    lifetime = serving_reranker(monkeypatch, session)

    assert lifetime.warm() is False
    assert lifetime.status == 'fallback'
    assert lifetime.degradation.reason.startswith('warmup probe failed: ')
    assert lifetime.succeeded(session) is False, 'the failed session was retired'


@pytest.mark.parametrize('code', sorted(CALLER_LIMIT_CODES))
def test_one_callers_spent_time_leaves_the_reranker_to_the_next_caller(code, monkeypatch):
    """A request that ran out of its own time is degraded alone; the next
    request, with time to spare, is ranked by the same session at once."""
    session = RerankerSession()
    lifetime = serving_reranker(monkeypatch, session)
    assert lifetime.succeeded(session)
    degradation = lifetime.failed(session, AcceleratorError(code, provider='CUDAExecutionProvider'))
    assert degradation.code == _CALLER_OUTCOME.get(code, code)
    with lifetime.session() as (retained, next_degradation):
        assert retained is session and next_degradation is None
    assert lifetime.status == 'warm' and lifetime.degradation is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING).state == 'closed'


@pytest.mark.parametrize('code', sorted(TEMPORARY_ACCELERATOR_CODES - CALLER_LIMIT_CODES))
def test_temporary_pressure_keeps_the_session_but_reports_fallback_until_success(code, monkeypatch, capsys):
    session = RerankerSession()
    lifetime = serving_reranker(monkeypatch, session)
    assert lifetime.succeeded(session)
    error = AcceleratorError(code, provider='CUDAExecutionProvider')
    lifetime.failed(session, error, context='warmup probe failed')
    assert lifetime.status == 'fallback'
    assert f'(warmup probe failed: {error});' in capsys.readouterr().err
    assert lifetime.succeeded(session), 'temporary pressure retains the session'
    assert lifetime.status == 'warm'
    assert lifetime.degradation is None


def test_warmup_rechecks_a_retained_session_after_pressure_cools(monkeypatch):
    session = mock.Mock(batch_size=1, warmup_inputs=None, provider='CPUExecutionProvider', weights_path=None)
    session.rerank.return_value = [.9]
    lifetime = serving_reranker(monkeypatch, session)
    assert lifetime.succeeded(session)
    lifetime.failed(session, AcceleratorError('gpu_memory_insufficient'))
    allowed = [False]
    monkeypatch.setattr(execution_profile, 'should_attempt', lambda role: allowed[0])
    assert lifetime.warm() is False
    session.rerank.assert_not_called()
    allowed[0] = True
    assert lifetime.warm() is True
    session.rerank.assert_called_once()
    assert lifetime.status == 'warm' and lifetime.degradation is None


def test_served_session_does_not_reread_profile_placement(monkeypatch):
    session = mock.Mock(provider='CUDAExecutionProvider', weights_path=None)
    lifetime = serving_reranker(monkeypatch, session)
    monkeypatch.setattr('daecore.inference.profile.placement',
                        mock.Mock(side_effect=AssertionError('a warm session reread profile state')))
    with lifetime.session() as (actual, degradation):
        assert actual is session and degradation is None


def test_shared_cooldown_cannot_silently_disable_an_existing_session(monkeypatch):
    lifetime = serving_reranker(monkeypatch, mock.Mock(provider='CPUExecutionProvider', weights_path=None))
    execution_profile.note_failure(ModelRole.RERANKING, AcceleratorError('gpu_memory_insufficient'))
    with lifetime.session() as (session, degradation):
        assert session is None and degradation.code == 'gpu_cooling'


def test_new_lifetime_preserves_the_temporary_nature_of_a_shared_cooldown(monkeypatch):
    execution_profile.note_failure(ModelRole.RERANKING, AcceleratorError('gpu_memory_insufficient'))
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    lifetime = RerankerLifetime(MODEL_ID)
    lifetime.prepare()
    assert lifetime.degradation.code == 'gpu_cooling'


def test_warmup_cannot_block_request_completion_or_revive_a_retired_session(monkeypatch):
    running, finish = threading.Event(), threading.Event()

    def warm(*args, **kwargs):
        running.set()
        assert finish.wait(2)
        return [.9]

    session = mock.Mock(batch_size=1, warmup_inputs=None, rerank=warm, provider='CPUExecutionProvider', weights_path=None)
    lifetime = serving_reranker(monkeypatch, session)
    with ThreadPoolExecutor(max_workers=2) as pool:
        warming = pool.submit(lifetime.warm)
        try:
            assert running.wait(1)
            failure = pool.submit(lifetime.failed, session, RuntimeError('device lost'))
            assert failure.result(timeout=.5).code == 'rerank-failed'
        finally:
            finish.set()
        assert warming.result(timeout=1) is False
    assert lifetime.status == 'fallback'
    assert lifetime.succeeded(session) is False, 'a retired session cannot be revived'


def test_vulkan_allocation_failure_keeps_the_reranker_without_a_provider_incident(monkeypatch):
    # The model worker retires the refused native session and builds another
    # on next use; replacing the reranker itself would only reload it.
    session = mock.Mock(_provider='WebGpuExecutionProvider')
    lifetime = serving_reranker(monkeypatch, session)
    lifetime.failed(session, AcceleratorError('gpu_allocation_failed', fault_kind='capacity'))
    snapshot = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    assert snapshot.temporary and snapshot.consecutive_failures == 0
    assert lifetime.succeeded(session), 'the reranker was kept'


@pytest.mark.parametrize('code', ['gpu_context_failed', 'gpu_worker_suspect'])
def test_a_fault_the_worker_recovers_keeps_the_session_without_a_cooldown(monkeypatch, code):
    from daecore.inference.failures import FailureEvidence

    session = mock.Mock(provider='CUDAExecutionProvider', weights_path=None)
    lifetime = serving_reranker(monkeypatch, session)
    assert lifetime.succeeded(session)
    fault = AcceleratorError(code, provider='CUDAExecutionProvider',
                             evidence=FailureEvidence(scope='worker', worker_generation=2, recovery='unresolved'))
    assert lifetime.failed(session, fault).code == code
    assert lifetime.status == 'fallback'
    # The next recall reuses the session, whose worker recovers it on use.
    with lifetime.session() as (retained, degradation):
        assert retained is session and degradation is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING).state == 'closed'
    assert lifetime.succeeded(session) and lifetime.status == 'warm'


def test_concurrent_warmers_construct_and_probe_one_session(monkeypatch):
    competing = threading.Event()
    first = threading.Event()
    real_request_lock = execution.request_lock

    def observed_request_lock(lock, **kwargs):
        if first.is_set() and threading.current_thread().name.endswith('_1'):
            competing.set()
        return real_request_lock(lock, **kwargs)

    session = mock.Mock(batch_size=1, warmup_inputs=None, provider='CPUExecutionProvider', weights_path=None)
    session.rerank.return_value = [0.5]

    def construct(**_kwargs):
        first.set()
        assert competing.wait(5), 'the second warmer did not reach the transition'
        return session

    factory = mock.Mock(side_effect=construct)
    monkeypatch.setattr(execution, 'request_lock', observed_request_lock)
    monkeypatch.setattr('daecore.inference.profile.placement', CUDA_PROFILE.placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    lifetime = RerankerLifetime(MODEL_ID)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='warm') as pool:
        one = pool.submit(lifetime.warm)
        assert first.wait(5)
        two = pool.submit(lifetime.warm)
        assert one.result(5) is True
        assert two.result(5) is True
    assert factory.call_count == session.rerank.call_count == 1


def test_pressure_is_visible_in_attempts_without_recording_a_provider_fault(native_text_searcher, monkeypatch):
    from daecore.observability import rolling
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'pressure.md', 'query passage')
    session = mock.Mock(provider='CPUExecutionProvider', weights_path=None)
    session.rerank.side_effect = AcceleratorError('gpu_queue_timeout')
    instance.reranker = serving_reranker(monkeypatch, session)
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    result = instance.hybrid_search('query', [1., 0., 0.])
    assert result.rerank_degradation.code == 'gpu_queue_timeout'
    assert rolling.rerank_degraded_count(rolling.RERANK_ATTEMPTS.snapshot()) == 1
    assert rolling.FAULTS.snapshot()['count'] == 0


def test_mid_rerank_execution_failure_returns_the_existing_fusion_order(native_text_searcher, monkeypatch):
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'first.md', 'query first')
    _put(instance, 'second.md', 'query second')
    session = mock.Mock(provider='CPUExecutionProvider', weights_path=None)
    session.rerank.side_effect = RuntimeError('CUDA execution failed')
    instance.reranker = serving_reranker(monkeypatch, session)
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        result = instance.hybrid_search('query', [1.0, 0.0, 0.0])
    assert len(result) == 2
    assert all('fused_rank' not in row for row in result)
    assert instance.reranker.degradation.code == 'rerank-failed'
    assert instance.reranker.succeeded(session) is False, 'the failed session was retired'
    assert 'returning fusion-order candidates' in stderr.getvalue()


def test_failure_does_not_replace_an_active_session_or_relabel_another_call(native_text_searcher, monkeypatch):
    from tests.retrieval.test_unique_text_ranking import _put

    instance = native_text_searcher
    _put(instance, 'first.md', 'query passage')
    running = threading.Event()
    finish = threading.Event()

    class Session(RerankerSession):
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

    instance.reranker = serving_reranker(monkeypatch, Session())
    instance._embedder_model = None
    factory = mock.Mock(return_value=RerankerSession())
    monkeypatch.setattr('daecore.inference.profile.should_attempt', lambda _role: True)
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', factory)
    with ThreadPoolExecutor(max_workers=2) as pool:
        success = pool.submit(instance.hybrid_search, 'query', [1., 0., 0.])
        try:
            failed = pool.submit(instance.hybrid_search, 'failing query', [1., 0., 0.]).result(5)
            assert failed.rerank_degradation.code == 'rerank-failed'
            assert failed.calibration_binding is None
            # The retired session is still in use: a replacement would double device memory.
            instance.reranker.prepare()
            factory.assert_not_called()
            failure_state = execution_profile.breaker_snapshot(ModelRole.RERANKING)
        finally:
            finish.set()
        succeeded = success.result(5)
    assert succeeded[0]['rerank_score'] == 0.9
    assert succeeded.calibration_binding.model_sha256 == 'a' * 64
    assert succeeded.rerank_degradation is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == failure_state
    instance.reranker.prepare()
    factory.assert_called_once()


def test_retirement_preserves_a_borrower_without_allowing_revival(monkeypatch):
    import weakref

    class Session(RerankerSession):
        def rerank(self, *_args):
            return [.9]

    session = Session()
    reference = weakref.ref(session)
    with monkeypatch.context() as construction:
        lifetime = serving_reranker(construction, session)
    # Only the lifetime and its borrower own the model after construction.
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker',
                        mock.Mock(side_effect=AssertionError('retired owner rebuilt a model')))
    del session
    with lifetime.session() as (borrowed, _degradation):
        lifetime.close()
        lifetime.close()
        assert borrowed.rerank('query', ['passage']) == [.9]
        assert reference() is borrowed
        assert lifetime.succeeded(borrowed) is False
        with pytest.raises(RuntimeError, match='closed'):
            lifetime.prepare()
    del borrowed
    assert reference() is None


@pytest.mark.parametrize('borrowed', [False, True])
def test_reader_reload_keeps_residency_and_close_retires_only_its_owner(
    tmp_path, monkeypatch, borrowed,
):
    from daecore.retrieval.searcher import SemanticSearcher

    session = RerankerSession()
    shared = serving_reranker(monkeypatch, session)
    reader = SemanticSearcher(tmp_path / 'absent.db', reranker=shared if borrowed else None)
    lifetime = reader.reranker
    lifetime.prepare()
    assert lifetime.succeeded(session)
    reader.reload()
    assert reader.reranker is lifetime and lifetime.status == 'warm'
    reader.close()
    if borrowed:
        assert lifetime.status == 'warm'
        assert lifetime.succeeded(session)
        shared.close()
    with pytest.raises(RuntimeError, match='closed'):
        lifetime.prepare()
