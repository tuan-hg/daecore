from __future__ import annotations


def test_query_shape_controls_are_not_registered() -> None:
    from daecore.envconf import REGISTRY

    assert {
        'DAECORE_RERANK_KEYWORD_CAP',
        'DAECORE_RERANK_KEYWORD_MODE',
        'DAECORE_RERANK_FUNCWORD_THRESHOLD',
        'DAECORE_PARAPHRASE_ROUTE',
        'DAECORE_RERANK_CAP',
        'DAECORE_DISABLE_RERANKER',
    }.isdisjoint(REGISTRY)
