from __future__ import annotations

import pytest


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


def test_rerank_mode_has_no_success_shaped_unknown_posture(monkeypatch) -> None:
    from daecore.retrieval.searcher import resolve_rerank_mode

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'typo')

    with pytest.raises(ValueError, match='must be `replace` or `off`'):
        resolve_rerank_mode()
