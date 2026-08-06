from __future__ import annotations

from daecore.server.formatting import format_simple_results


def test_simple_result_excerpt_uses_parent_context_around_matched_passage() -> None:
    passage = "the matched passage"
    parent = ("before " * 120) + passage + (" after" * 120)

    parts = format_simple_results(
        "mechanisms",
        [
            {
                "text": passage,
                    "parent_excerpt": parent[600:1100],
                "source_path": "docs/guide.md",
                "section_path": "Guide (passage 2/3)",
                "score": 0.9,
            }
        ],
    )

    excerpt = next(part for part in parts if part.startswith("<corpus-excerpt"))
    assert passage in excerpt
    assert "before" in excerpt
    assert "after" in excerpt
