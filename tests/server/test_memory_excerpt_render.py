"""Rendered generated-memory excerpts must disclose their own shortening."""
from __future__ import annotations

from daecore.retrieval.context_composer import (
    compose_context_bundle,
    context_items,
    render_context_bundle,
)
from daecore.retrieval.prefix_selection import select_prefix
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
    context = _memory_context(text)
    prefix = select_prefix(context_items([], context), calibration=None, binding=None, healthy=False)
    bundle = compose_context_bundle(
        'what do we know', prefix.items, selection=prefix.metadata(), memory_context=context,
    )
    return render_context_bundle(bundle)


def test_a_body_longer_than_the_excerpt_budget_is_marked_as_a_prefix(monkeypatch) -> None:
    monkeypatch.setattr("daecore.retrieval.context_composer.CONTEXT_BUDGET_CHARS", 1500)
    # The excerpt is capped far below the accepted content ceiling, so an agent
    # reading a fence must be able to tell that the record continues.
    rendered = _render('sustained ' * 900)

    assert 'shortened="true" original_chars="9000"' in rendered
    assert 'Marked passages were shortened; their original lengths are shown.' in rendered
    assert rendered.count('inspect_memory(reference)') == 1


def test_a_body_within_the_excerpt_budget_is_rendered_whole_and_unmarked() -> None:
    body = 'A short durable observation.'

    rendered = _render(body)

    assert body in rendered
    assert 'shortened="true"' not in rendered
    assert rendered.count('inspect_memory(reference)') == 1
