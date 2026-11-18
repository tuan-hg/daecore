"""Required retrieval stages never turn caller expiry into degraded success."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from daecore.inference import execution
from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline
from daecore.retrieval.reranking import RerankerLifetime
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server.reads import degradation


@pytest.mark.parametrize('role', ['embedding', 'reranking', 'reranker_lifetime'])
def test_required_model_stage_expires_without_serving_a_fallback(monkeypatch, role):
    def infer(*_a, **_kw):
        execution.wait_for_availability(lambda **_kw: True, provider='CPUExecutionProvider', operation=role)
        pytest.fail('expired inference ran')

    monkeypatch.setattr(degradation, 'get_context', lambda: SimpleNamespace(embed=infer))
    lifetime = RerankerLifetime()
    searcher = object.__new__(SemanticSearcher)
    searcher.reranker = lifetime
    model = SimpleNamespace(rerank=infer)
    deadline = RequestDeadline(time.perf_counter() - 1, .5)
    with bind_deadline(deadline), execution.inference_request(deadline=deadline.deadline), \
            pytest.raises(RequestDeadlineExceeded):
        if role == 'embedding':
            degradation.embed_query_or_degrade('required question')
        elif role == 'reranking':
            searcher._score_passages('required question', ['one'], texts={'one': (b'one', 'passage')}, reranker=model)
        else:
            with lifetime.session():
                pytest.fail('expired lifetime yielded a degraded session')


def test_a_model_queue_lock_fault_during_query_embedding_ends_the_recall_as_itself(monkeypatch):
    """No lexical substitute stands in for a coordination fault: it reaches the operator.
    The ranking stage's case runs through the retrieval route."""
    import errno

    from daecore._exclusive_lock import ExecutionQueueLockError

    fault = ExecutionQueueLockError('native', errno.EACCES, 5)

    def fail(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(degradation, 'get_context', lambda: SimpleNamespace(embed=fail))
    with pytest.raises(ExecutionQueueLockError) as raised:
        degradation.embed_query_or_degrade('question')
    assert raised.value is fault
