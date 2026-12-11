"""A configured reranker that cannot serve hands the complete head to the approved CPU fallback.

A real searcher, reranker lifetime and fallback owner run with fake sessions:
the route decision, the time check, health and release are under test, not
inference.
"""
from __future__ import annotations

import threading
import time

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.failures import AcceleratorError, FailureEvidence
from daecore.inference.model_fallback import ModelFallback
from daecore.inference.profile import ModelRole
from daecore.inference.role_health import ROLE_HEALTH
from daecore.inference.sequence_budget import QueryWindowExceeded
from daecore.retrieval.reranking import (
    RerankerLifetime,
    construct_rerank_fallback,
    rerank_fallback_route,
)
from tests.retrieval.test_unique_text_ranking import _put

CPU, CUDA = 'CPUExecutionProvider', 'CUDAExecutionProvider'
MODEL_ID = 'daecore/ettin-150m-memory-reranker-ft-v1'
TEXTS = ('query alpha', 'query beta', 'query gamma')
# A ranking that differs from fusion order.
SCORES = {'query alpha': 1.0, 'query beta': 3.0, 'query gamma': 2.0}


def _worker_fault():
    return AcceleratorError('gpu_worker_suspect', provider=CUDA, operation='run_session',
                            evidence=FailureEvidence(scope='worker', worker_generation=1, attempt_id='a-1'))


class _Session:
    """A reranker session with the identity a lifetime, the score cache and calibration read."""

    model_manifest_sha256 = 'a' * 64
    ranking_contract_sha256 = 'c' * 64
    weights_path = None

    def __init__(self, provider, realization, serving_sha):
        self.provider, self.realization = provider, realization
        self.serving_realization_sha256 = serving_sha
        self.fault = None
        self.ranked = []
        self.stop_scopes = []
        self.closed = False

    def rerank(self, query, passages):
        from daecore.inference.roles import lora_reranker

        self.ranked.append(list(passages))
        scope = lora_reranker._STOP_UNLESS_FINISHING.get()
        self.stop_scopes.append('outside' if scope is None else scope.pace)
        if self.fault is not None:
            raise self.fault
        return [SCORES[_text(passage)] for passage in passages]

    def query_window(self, query):
        return len(query.split()), 4

    def close(self):
        self.closed = True


class _Served:
    """A CUDA profile serving a GPU session, with its real CPU fallback owner."""

    def __init__(self, monkeypatch, searcher):
        monkeypatch.setattr(execution_profile, 'placement', execution_profile.profile_for_mode('cuda').placement)
        self.gpu = _Session(CUDA, 'cuda-fp16', 'b' * 64)
        self.cpu = _Session(CPU, 'cpu-fp32', 'd' * 64)
        self.built = []
        self.kept = []

        def make_reranker(*, providers, **_kwargs):
            if providers[0] == CPU:
                self.built.append(self.cpu)
                return self.cpu
            return self.gpu

        monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: [CUDA, CPU])
        monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', make_reranker)
        self.fallback = ModelFallback(
            name='rerank', route=rerank_fallback_route,
            construct=lambda route: construct_rerank_fallback(route, model_id=MODEL_ID),
            run_background=self._run_background, keep_failed_close=self.kept.append,
        )
        self.lifetime = RerankerLifetime(MODEL_ID, fallback=self.fallback)
        self.lifetime.prepare()
        searcher.reranker = self.lifetime
        for number, text in enumerate(TEXTS):
            _put(searcher, f'{number}.md', text)
        self.searcher = searcher

    @staticmethod
    def _run_background(name, operation):
        threading.Thread(target=operation, name=name, daemon=True).start()
        return True

    def search(self, query='query'):
        return self.searcher.hybrid_search(query, [1.0, 0.0, 0.0])


@pytest.fixture
def served(native_text_searcher, monkeypatch):
    return _Served(monkeypatch, native_text_searcher)


def _text(passage):
    return next(text for text in TEXTS if text in passage)


def _ranked(result):
    return [_text(row['text']) for row in result]


def test_a_route_the_gpu_cannot_serve_ranks_the_same_complete_head_on_the_cpu(served):
    served.gpu.fault = _worker_fault()
    result = served.search()
    assert result.rerank_degradation is None
    assert all(row['score_kind'] == 'rerank' for row in result)
    assert _ranked(result) == ['query beta', 'query gamma', 'query alpha']
    # The whole head the GPU was given, scored on the CPU session and bound to it.
    assert served.cpu.ranked == served.gpu.ranked and sorted(map(_text, served.cpu.ranked[0])) == sorted(TEXTS)
    assert result.calibration_binding.runtime_sha256 == served.cpu.serving_realization_sha256
    # Serving in its place proves nothing about the GPU route.
    assert served.lifetime.degradation.code == 'gpu_worker_suspect'
    evidence = ROLE_HEALTH.evidence(ModelRole.RERANKING)
    assert (evidence.success.provider, evidence.success.realization) == (CPU, 'cpu-fp32')
    assert evidence.failure_on(CUDA).code == 'gpu_worker_suspect'
    assert served.fallback.serving_route() == ('cpu-fp32', CPU)


@pytest.mark.parametrize('fault', [
    RuntimeError('graph rejected the input'),
    AcceleratorError('gpu_queue_timeout', provider=CUDA),
    AcceleratorError('gpu_provider_failed', provider=CUDA, fault_kind='non_retryable'),
], ids=['untyped', 'queue-wait', 'non-retryable'])
def test_a_fault_no_alternative_can_help_keeps_fusion_order_without_a_fallback(served, fault):
    served.gpu.fault = fault
    result = served.search()
    assert result.rerank_degradation is not None
    assert all(row['score_kind'] == 'rrf' for row in result)
    assert served.built == [] and served.cpu.ranked == []


@pytest.mark.parametrize(('fault', 'refusal', 'ranked'), [
    # A retired session keeps its failure while the breaker refuses a new one.
    (AcceleratorError('gpu_provider_failed', provider=CUDA), 'gpu_provider_failed', True),
    # A kept session meets the breaker's own refusal, which inherits the judgement.
    (AcceleratorError('gpu_allocation_failed', provider=CUDA), 'gpu_cooling', True),
    (RuntimeError('graph rejected the input'), 'rerank-failed', False),
], ids=['retired', 'kept', 'no-alternative'])
def test_a_breaker_refusal_keeps_the_route_judgement_of_the_failure_behind_it(served, fault, refusal, ranked):
    served.gpu.fault = fault
    served.search()
    assert not execution_profile.should_attempt(ModelRole.RERANKING), 'the failure paused the GPU route'
    served.gpu.ranked.clear()
    result = served.search('query alpha')
    assert served.gpu.ranked == [], 'the breaker refused the GPU route'
    assert served.lifetime.degradation.code == refusal
    assert all(row['score_kind'] == ('rerank' if ranked else 'rrf') for row in result)
    assert (result.rerank_degradation is None) is ranked


def test_a_cpu_pass_that_stops_short_keeps_the_gpu_failure_and_blames_no_model(served):
    """Every pass runs under the rule that stops it before a batch it cannot finish, the GPU route's as well
    as the CPU's. A stop is the request's time running out: fusion order with the GPU cause, and nothing
    counted against the CPU."""
    served.gpu.fault = _worker_fault()
    served.cpu.fault = AcceleratorError('gpu_request_deadline', provider=CPU, operation='reranking')
    before = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    result = served.search()
    assert served.cpu.stop_scopes == [None] and served.gpu.stop_scopes == [None]
    assert result.rerank_degradation.code == 'gpu_worker_suspect'
    assert all(row['score_kind'] == 'rrf' for row in result)
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CPU) is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == before
    # The CPU session stays for the next recall.
    served.cpu.fault = None
    assert served.search().rerank_degradation is None and served.built == [served.cpu]


def test_a_query_the_cpu_would_read_in_part_is_refused_not_ranked_in_fusion_order(served):
    served.gpu.fault = _worker_fault()
    with pytest.raises(QueryWindowExceeded):
        served.search('query with far too many words')
    assert served.cpu.ranked == []


def test_a_failing_fallback_reports_its_own_failure_and_keeps_the_gpu_cause(served):
    served.gpu.fault = _worker_fault()
    served.cpu.fault = RuntimeError('cpu session failed')
    before = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    result = served.search()
    assert result.rerank_degradation.code == 'gpu_worker_suspect'
    assert all(row['score_kind'] == 'rrf' for row in result)
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CPU) is not None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == before


def test_a_fallback_still_building_when_the_call_runs_out_keeps_fusion_order_and_blames_no_model(
        served, monkeypatch):
    """The CPU fallback takes longer to build than the call has left. The call keeps fusion order and the
    GPU's failure, instead of ending, records nothing against the CPU, and the build carries on."""
    from daecore.inference.execution import inference_request
    from daecore.inference.roles import lora_reranker
    from daecore.request_deadline import RequestDeadline, bind_deadline

    served.gpu.fault = _worker_fault()
    building, release = threading.Event(), threading.Event()
    build = lora_reranker.make_reranker

    def slow_build(*, providers, **kwargs):
        if providers[0] == CPU:
            building.set()
            release.wait(timeout=60)
        return build(providers=providers, **kwargs)

    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', slow_build)
    now = time.perf_counter()
    try:
        with bind_deadline(RequestDeadline(now, 30.0)), inference_request(deadline=now + 0.5 + 1.0):
            result = served.search()
    finally:
        release.set()
    assert building.is_set()
    assert result.rerank_degradation.code == 'gpu_worker_suspect'
    assert all(row['score_kind'] == 'rrf' for row in result)
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CPU) is None


def test_a_fallback_that_did_not_build_as_approved_is_closed_and_never_ranks(served):
    served.gpu.fault = _worker_fault()
    served.cpu.realization = 'cpu-int8'
    result = served.search()
    assert result.rerank_degradation.code == 'gpu_worker_suspect'
    assert served.cpu.closed and served.cpu.ranked == []
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CPU).code == 'gpu_provider_failed'


def test_a_release_asked_while_the_fallback_ranks_happens_as_that_ranking_ends(served):
    served.gpu.fault = _worker_fault()
    rerank = served.cpu.rerank

    def gpu_ranks_meanwhile(query, passages):
        # Another recall ranks on the recovered GPU while this one ranks on the CPU.
        served.fallback.release_if_idle()
        assert not served.cpu.closed
        return rerank(query, passages)

    served.cpu.rerank = gpu_ranks_meanwhile
    result = served.search()
    assert all(row['score_kind'] == 'rerank' for row in result)
    assert served.cpu.closed and not served.fallback.built


def test_the_fallback_is_released_once_the_gpu_ranks_again(served):
    served.gpu.fault = _worker_fault()
    served.search()
    assert served.fallback.built
    served.gpu.fault = None
    result = served.search()
    assert result.calibration_binding.runtime_sha256 == served.gpu.serving_realization_sha256
    assert served.cpu.closed and not served.fallback.built
    assert served.fallback.serving_route() is None
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CUDA) is None
