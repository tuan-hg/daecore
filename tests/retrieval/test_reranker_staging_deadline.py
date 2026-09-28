"""Recall never queues behind another process's model download."""
from __future__ import annotations

import threading

import pytest

from daecore.inference.profile import circuit
from daecore.inference.profile.registry import CUDA_PROFILE
from daecore.retrieval.searcher import SemanticSearcher


@pytest.fixture(autouse=True)
def _fresh_breaker():
    circuit.reset_all_for_tests()
    yield
    circuit.reset_all_for_tests()


def test_recall_initializes_the_reranker_without_waiting(monkeypatch) -> None:
    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher._reranker_lock = threading.RLock()
    searcher._reranker_warm_lock = threading.Lock()
    searcher._reranker_active = 0
    searcher._reranker = None
    searcher._reranker_warmed = False
    searcher._reranker_init_attempted = False
    searcher._reranker_failed_at = None
    searcher._effective_reranker_model = lambda: "daecore/ettin-150m-memory-reranker-ft-v1"
    calls = []
    sentinel = object()
    # The active profile must SERVE reranking for construction to happen at
    # all; CUDA is the release's qualified reranker placement.
    monkeypatch.setattr(
        "daecore.inference.profile.placement",
        CUDA_PROFILE.placement,
    )
    monkeypatch.setattr(
        "daecore.inference.providers.rerank_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "daecore.inference.lora_reranker.make_reranker",
        lambda **kwargs: calls.append(kwargs) or sentinel,
    )

    searcher.prepare_reranker()

    assert searcher._reranker is sentinel
    assert calls[0]["wait"] is False
    assert calls[0]["cache_wait"] is False
