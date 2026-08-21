"""Recall never queues behind another process's model download."""
from __future__ import annotations

from daecore.retrieval.searcher import SemanticSearcher


def test_recall_initializes_the_reranker_without_waiting(monkeypatch) -> None:
    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher._reranker = None
    searcher._reranker_warmed = False
    searcher._reranker_init_attempted = False
    searcher._reranker_failed_at = None
    searcher._effective_reranker_model = lambda: "daecore/gte-reranker-modernbert"
    calls = []
    sentinel = object()
    monkeypatch.setattr(
        "daecore.inference.providers.rerank_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "daecore.inference.lora_reranker.make_reranker",
        lambda **kwargs: calls.append(kwargs) or sentinel,
    )

    searcher._init_reranker()

    assert searcher._reranker is sentinel
    assert calls[0]["wait"] is False
