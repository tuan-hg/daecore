from __future__ import annotations


def test_adaptive_topk_expands_on_low_confidence(monkeypatch):
    from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    policy = AdaptiveTopKPolicy()

    decision = policy.next_top_k(
        current_top_k=3,
        results=[{"score": 0.42}],
        query="How should auth and storage interact?",
    )

    assert decision.expanded is True
    assert decision.top_k == 5
    assert "low_confidence" in decision.triggers


def test_adaptive_topk_respects_env_opt_out(monkeypatch):
    from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "off")
    policy = AdaptiveTopKPolicy()

    decision = policy.next_top_k(current_top_k=3, results=[{"score": 0.1}], query="x")

    assert decision.expanded is False
    assert decision.top_k == 3


def test_adaptive_topk_ladder_extends_to_55(monkeypatch):
    from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    policy = AdaptiveTopKPolicy()

    assert policy.next_top_k(current_top_k=21, results=[{"score": 0.1}], query="x").top_k == 34
    assert policy.next_top_k(current_top_k=34, results=[{"score": 0.1}], query="x").top_k == 55
    assert policy.next_top_k(current_top_k=55, results=[{"score": 0.1}], query="x").top_k == 55


def test_adaptive_topk_does_not_treat_missing_metadata_as_low_diversity(monkeypatch):
    from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    policy = AdaptiveTopKPolicy()

    decision = policy.next_top_k(
        current_top_k=3,
        results=[{"score": 0.9}, {"score": 0.8}, {"score": 0.7}],
        query="x",
    )

    assert decision.expanded is False
    assert "low_diversity" not in decision.triggers


def test_adaptive_topk_is_off_by_default(monkeypatch):
    from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy

    monkeypatch.delenv("DAECORE_ADAPTIVE_TOPK", raising=False)
    policy = AdaptiveTopKPolicy()

    assert policy.enabled() is False
    decision = policy.next_top_k(current_top_k=3, results=[{"score": 0.1}], query="x")
    assert decision.expanded is False
    assert decision.top_k == 3
