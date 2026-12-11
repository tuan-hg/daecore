"""A device too slow to rerank the whole head within a call reranks its first-pass top 25, or none.

A real searcher and reranker lifetime run with a fake session that stops, as the reranker's own time
check would, whenever it is handed more than it can finish: the depth decision is under test, not
inference.
"""
from __future__ import annotations

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.profile import ModelRole
from daecore.inference.role_health import ROLE_HEALTH
from daecore.inference.roles import lora_reranker
from daecore.retrieval.reranking import PARTIAL_RERANK_CANDIDATES, RerankerLifetime
from tests.retrieval.test_unique_text_ranking import _put

CPU = 'CPUExecutionProvider'
MODEL_ID = 'daecore/ettin-150m-memory-reranker-ft-v1'
CANDIDATES = 40


def _score(passage: str) -> float:
    # Reversed from the insertion order, so a reranked order differs from fusion order.
    return float(int(passage.split('number ')[1].split()[0]))


class _SlowSession:
    """A CPU session that finishes at most ``fits`` rows a pass, having scored ``done`` of them before it stops."""

    provider, realization = CPU, 'cpu-fp32'
    model_manifest_sha256 = 'a' * 64
    ranking_contract_sha256 = 'c' * 64
    serving_realization_sha256 = 'd' * 64
    weights_path = None

    def __init__(self, fits: int, done: tuple[int, ...] = ()):
        self.fits, self.done = fits, done
        self.passes = []

    def rerank(self, query, passages):
        passages = list(passages)
        scope = lora_reranker._STOP_UNLESS_FINISHING.get()
        # The pace the pass was handed; None prices with the session's own measured pace.
        self.passes.append((passages, 'outside' if scope is None else scope.pace))
        if len(passages) > self.fits:
            scores = [_score(passage) if index in self.done else None for index, passage in enumerate(passages)]
            raise lora_reranker.RerankStopped(CPU, 'too slow for this call', scores=scores, pace=2.5)
        return [_score(passage) for passage in passages]

    def query_window(self, query):
        return len(query.split()), 64

    def close(self):
        pass


@pytest.fixture
def slow(native_text_searcher, monkeypatch):
    def serve(session):
        monkeypatch.setattr(execution_profile, 'placement', execution_profile.profile_for_mode('cpu').placement)
        monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: [CPU])
        monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', lambda **_kw: session)
        lifetime = RerankerLifetime(MODEL_ID)
        lifetime.prepare()
        native_text_searcher.reranker = lifetime
        for number in range(CANDIDATES):
            _put(native_text_searcher, f'{number}.md', f'anchor passage number {number} of the set')
        return native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0])

    return serve


def _numbers(rows) -> list[int]:
    return [int(_score(row['text'])) for row in rows]


def test_a_device_that_finishes_every_candidate_reranks_the_whole_head_in_one_pass(slow):
    session = _SlowSession(fits=CANDIDATES)
    result = slow(session)
    [(head, pace)] = session.passes
    assert len(head) == CANDIDATES and pace is None
    assert result.ranking_read is None and result.rerank_degradation is None
    assert _numbers(result) == sorted(_numbers(result), reverse=True) and len(result) == CANDIDATES


def test_a_device_too_slow_for_the_whole_head_reranks_its_first_pass_top_25(slow):
    session = _SlowSession(fits=PARTIAL_RERANK_CANDIDATES)
    result = slow(session)
    (head, first_pace), (top, top_pace) = session.passes
    # The top of the first-pass order, priced at the pace the stopped pass showed. The documented limit is
    # written out here: the constant alone cannot prove what the public pages promise.
    assert top == head[:PARTIAL_RERANK_CANDIDATES] and len(top) == 25 and (first_pace, top_pace) == (None, 2.5)
    assert result.ranking_read == (PARTIAL_RERANK_CANDIDATES, CANDIDATES) and result.rerank_degradation is None
    # Only the scored candidates are ranked; first-pass candidates 26 to 40 never appear.
    assert sorted(_numbers(result)) == sorted(_score(passage) for passage in top)
    assert _numbers(result) == sorted(_numbers(result), reverse=True)
    assert all(row['score_kind'] == 'rerank' for row in result)


def test_a_pass_that_stopped_partway_scores_only_the_rest_of_the_top_25(slow):
    """Rows the stopped pass already scored are kept; one beyond the top is never used."""
    session = _SlowSession(fits=PARTIAL_RERANK_CANDIDATES - 3, done=(0, 1, 2, CANDIDATES - 1))
    result = slow(session)
    (head, _), (rest, _) = session.passes
    assert rest == head[3:PARTIAL_RERANK_CANDIDATES]
    assert sorted(_numbers(result)) == sorted(_score(passage) for passage in head[:PARTIAL_RERANK_CANDIDATES])
    assert result.ranking_read == (PARTIAL_RERANK_CANDIDATES, CANDIDATES)


def test_a_stopped_pass_that_scored_the_whole_top_25_counts_as_the_sessions_success(slow):
    """Nothing of the top is left to score after the stopped pass, but its scores were this session's work:
    the reranker records the success, as a recovering one must to serve again."""
    session = _SlowSession(fits=0, done=tuple(range(PARTIAL_RERANK_CANDIDATES)))
    result = slow(session)
    assert len(session.passes) == 1
    assert result.ranking_read == (PARTIAL_RERANK_CANDIDATES, CANDIDATES) and result.rerank_degradation is None
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).success.provider == CPU


def test_a_reranker_that_cannot_load_in_the_calls_time_is_time_limited_and_no_fault(native_text_searcher,
                                                                                    monkeypatch):
    """The reranker's load ran out of the call's time: the reply says the device was too slow for the call, and
    health records no provider fault."""
    from daecore.inference.failures import AcceleratorError
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    monkeypatch.setattr(execution_profile, 'placement', execution_profile.profile_for_mode('cpu').placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: [CPU])

    def build(**_kwargs):
        raise AcceleratorError('gpu_request_deadline', provider=CPU, operation='create_session')

    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', build)
    native_text_searcher.reranker = RerankerLifetime(MODEL_ID)
    for number in range(3):
        _put(native_text_searcher, f'{number}.md', f'anchor passage number {number} of the set')
    result = native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0])
    assert result.rerank_degradation.code == 'rerank_time_limited'
    assert rolling.RERANK_ATTEMPTS.snapshot()['by_outcome'] == {'rerank_time_limited': 1}
    assert rolling.FAULTS.snapshot()['count'] == 0


def test_a_device_too_slow_for_the_top_25_keeps_fusion_order_and_blames_no_model(slow):
    before = execution_profile.breaker_snapshot(ModelRole.RERANKING)
    session = _SlowSession(fits=0)
    result = slow(session)
    assert len(session.passes) == 2
    assert result.rerank_degradation.code == 'rerank_time_limited' and result.ranking_read is None
    assert "time limit" in result.rerank_degradation.message and 'Retry' not in result.rerank_degradation.message
    assert all(row['score_kind'] == 'rrf' for row in result)
    # The device's speed, not a fault: the next call ranks normally.
    assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(CPU) is None
    assert execution_profile.breaker_snapshot(ModelRole.RERANKING) == before
