"""Ownership and lane boundaries for the retained Salience floor."""
from __future__ import annotations

from daecore.salience.gate import structural_floor


def test_structural_floor_keeps_corpus_and_memory_lanes_distinct() -> None:
    corpus = {"in_index": True, "from_corpus": True, "attention": None}
    assert structural_floor(**corpus, corpus_state="live")
    assert not structural_floor(**corpus, corpus_state="sealed")
    assert not structural_floor(
        **corpus,
        corpus_state="sealed",
        operator_override=True,
    )

    memory = {"in_index": True, "from_corpus": False}
    assert not structural_floor(**memory, attention="active")
    assert structural_floor(
        **memory,
        attention="active",
        operator_override=True,
    )
    assert not structural_floor(
        **memory,
        attention="dormant",
        operator_override=True,
    )
    assert not structural_floor(**memory, attention=None)
    assert not structural_floor(
        **memory,
        attention=None,
        corpus_state="live",
    )
