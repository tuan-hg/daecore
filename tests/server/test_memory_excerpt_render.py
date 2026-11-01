"""Packaged generated-memory excerpts must disclose their own shortening."""
from __future__ import annotations

import json

from daecore.retrieval.context_composer import (
    compose_context_bundle,
    context_items,
)
from daecore.retrieval.prefix_selection import select_prefix
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.recall_packet import packaged, with_recording_dates


def _memory_context(text: str) -> dict:
    return {
        'items': with_recording_dates([{
            'memory_id': mem_ref('abc'),
            'tier': 'long',
            'attention': 'active',
            'score': 1.25,
            'text': text,
        }]),
        'filtered_total': 0,
        'filtered_reasons': {},
    }


def _packet(text: str) -> dict:
    context = _memory_context(text)
    prefix = select_prefix(context_items([], context), calibration=None, binding=None, healthy=False)
    bundle = compose_context_bundle(
        'what do we know', prefix.items, selection=prefix.metadata(), memory_context=context,
    )
    return packaged(bundle)


def test_a_body_longer_than_the_excerpt_budget_is_marked_as_a_prefix(monkeypatch) -> None:
    monkeypatch.setattr("daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES", 1500)
    # The excerpt is capped far below the accepted content ceiling, so an agent
    # reading a package must be able to tell that the record continues.
    packet = _packet('sustained ' * 900)

    assert packet['items'][0]['shortened'] is True
    assert packet['items'][0]['original_chars'] == 9000
    assert ('sustained ' * 900).startswith(packet['items'][0]['content'])
    assert packet['inspection_hint'].count('inspect(id)') == 1


def test_a_body_within_the_excerpt_budget_is_rendered_whole_and_unmarked() -> None:
    body = 'A short durable observation.'

    packet = _packet(body)

    assert packet['items'][0]['content'] == body
    assert 'shortened' not in packet['items'][0] and 'original_chars' not in packet['items'][0]
    # Whole evidence carries no pointer to a call it does not need.
    assert 'inspection_hint' not in packet and 'inspect(id)' not in json.dumps(packet)
