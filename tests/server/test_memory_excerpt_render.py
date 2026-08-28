"""Rendered generated-memory excerpts must disclose their own shortening."""
from __future__ import annotations

from daecore.retrieval.context_composer import (
    EXCERPT_LADDER_CHARS,
    compose_context_bundle,
    render_context_bundle,
)
from tests._helpers.evidence_ids import mem_ref


def _memory_context(text: str) -> dict:
    return {
        'items': [{
            'memory_id': mem_ref('abc'),
            'tier': 'long',
            'attention': 'active',
            'score': 1.25,
            'text': text,
        }],
        'filtered_total': 0,
        'filtered_reasons': {},
    }


def _render(text: str) -> str:
    bundle = compose_context_bundle(
        'what do we know', [], _memory_context(text), max_results=5,
    )
    return render_context_bundle(bundle)


def test_a_body_longer_than_the_excerpt_budget_is_marked_as_a_prefix() -> None:
    # The excerpt is capped far below the accepted content ceiling, so an agent
    # reading a fence must be able to tell that the record continues.
    rendered = _render('sustained ' * 900)

    assert 'the record continues' in rendered
    assert 'inspect for the exact body' in rendered


def test_a_body_within_the_excerpt_budget_is_rendered_whole_and_unmarked() -> None:
    body = 'A short durable observation.'
    assert len(body) < EXCERPT_LADDER_CHARS[-1]

    rendered = _render(body)

    assert body in rendered
    assert 'the record continues' not in rendered
    assert 'inspect for the exact body' not in rendered
