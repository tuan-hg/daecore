"""Rendered generated-memory excerpts must disclose their own truncation."""
from __future__ import annotations

from daecore.server.formatting import format_memory_results


def _item(text: str) -> dict:
    return {
        'memory_id': 'mem_abc',
        'tier': 'long',
        'attention': 'established',
        'score': 1.25,
        'text': text,
    }


def test_a_body_longer_than_the_excerpt_budget_is_marked_truncated() -> None:
    # The recall excerpt is capped far below the accepted content ceiling, so an
    # agent reading a fence must be able to tell that the record continues.
    rendered = '\n'.join(format_memory_results('memory', [_item('x' * 5000)]))

    assert 'excerpt truncated' in rendered


def test_a_body_within_the_excerpt_budget_is_rendered_whole_and_unmarked() -> None:
    body = 'A short durable observation.'

    rendered = '\n'.join(format_memory_results('memory', [_item(body)]))

    assert body in rendered
    assert 'excerpt truncated' not in rendered
