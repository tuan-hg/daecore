from __future__ import annotations

from daecore.retrieval.context_composer import _corpus_item


def test_corpus_item_composes_retained_parent_context() -> None:
    item = _corpus_item({
        "chunk_id": "child-1",
        "text": "bounded child",
        "parent_excerpt": "complete canonical parent",
    })

    assert item["text"] == "complete canonical parent"
