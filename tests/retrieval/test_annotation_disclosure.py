"""Recall discloses notes exactly: bounded whole notes, an exact total, a hint that survives."""
from __future__ import annotations

import json

import pytest

from daecore.memory.records.annotations import MORE_NOTES_HINT
from daecore.retrieval import context_composer as composer
from daecore.retrieval.presentation import (
    NOTE_PREVIEWS_CHARS_MAX,
    NOTE_TEXT_PER_MEMORY_MAX,
    NOTES_PER_MEMORY_MAX,
)
from daecore.server.packets import RECALL_METADATA_BUDGET_BYTES
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.recall_packet import packaged, rendered_size


def _bundle(items):
    return composer.compose_context_bundle('What is the decision?', items, selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': len(items),
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    }, focus='general')


def _item(index: int, notes: list[str]) -> dict:
    return {
        'memory_id': mem_ref(str(index)), 'kind': 'owned_memory', 'text': f'Exact body {index}.',
        'annotations_summary': [
            {'content': note, 'event_id': f'evt_{position:064d}', 'at': f'2026-09-{position + 1:02d}T00:00:00Z'}
            for position, note in enumerate(notes)
        ],
    }


def _blocks(packet) -> list[dict]:
    return [item['annotations'] for item in packet['items'] if 'annotations' in item]


def test_at_most_two_whole_notes_per_memory_in_latest_change_order_with_an_exact_total():
    packet = packaged(_bundle([_item(1, ['first', 'second', 'third'])]))
    (block,) = _blocks(packet)
    assert block == {'total': 3, 'items': [{'content': 'third', 'at': '2026-09-03T00:00:00Z'},
                                           {'content': 'second', 'at': '2026-09-02T00:00:00Z'}],
                     'hint': MORE_NOTES_HINT}
    assert len(block['items']) <= NOTES_PER_MEMORY_MAX

    packet = packaged(_bundle([_item(1, ['only one'])]))
    (block,) = _blocks(packet)
    assert block == {'total': 1, 'items': [{'content': 'only one', 'at': '2026-09-01T00:00:00Z'}]}, \
        'nothing omitted, no hint'
    assert 'annotations' not in packaged(_bundle([_item(1, [])]))['items'][0]


def test_note_text_per_memory_is_bounded_by_whole_notes_never_fragments():
    long_note = 'x' * (NOTE_TEXT_PER_MEMORY_MAX - 10)
    packet = packaged(_bundle([_item(1, ['a short earlier note', long_note])]))
    (block,) = _blocks(packet)
    assert block['items'] == [{'content': long_note, 'at': '2026-09-02T00:00:00Z'}], \
        'the second whole note would exceed 512 characters'
    assert block['total'] == 2 and block['hint'] == MORE_NOTES_HINT

    packet = packaged(_bundle([_item(1, ['y' * (NOTE_TEXT_PER_MEMORY_MAX + 1)])]))
    (block,) = _blocks(packet)
    assert block == {'total': 1, 'items': [], 'hint': MORE_NOTES_HINT}, 'a note is shown whole or not at all'


def test_response_wide_note_budget_is_admitted_round_robin_and_the_header_always_survives():
    note = 'n' * 400
    items = [_item(index, [note, note]) for index in range(12)]
    packet = packaged(_bundle(items))
    blocks = _blocks(packet)
    assert len(blocks) == 12 and all(block['total'] == 2 for block in blocks)
    serialized = sum(len(json.dumps(block['items'], ensure_ascii=False)) for block in blocks if block['items'])
    assert serialized <= NOTE_PREVIEWS_CHARS_MAX
    shown = [len(block['items']) for block in blocks]
    assert max(shown) - min(shown) <= 1, 'one note per memory per pass, in result order'
    assert shown[0] >= shown[-1] and sum(shown) >= 1
    assert all(block['hint'] == MORE_NOTES_HINT for block in blocks if block['total'] > len(block['items']))
    assert all('hint' not in block for block in blocks if block['total'] == len(block['items']))


def test_note_dates_are_measured_as_the_widest_offset_shows_them():
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    # A historical offset keeps its seconds, the widest a shown time can be.
    wide = LocalCalendar(tzinfo_zone(timezone(-timedelta(hours=5, seconds=21))))
    # Four such previews fit with UTC dates (2,032 characters) but not with these (2,064).
    note = 'n' * 461
    blocks = _blocks(packaged(_bundle([_item(index, [note, note]) for index in range(12)]), calendar=wide))
    assert {entry['at'][-9:] for block in blocks for entry in block['items']} == {'-05:00:21'}
    serialized = sum(len(json.dumps(block['items'], ensure_ascii=False)) for block in blocks if block['items'])
    assert serialized <= NOTE_PREVIEWS_CHARS_MAX
    assert sum(len(block['items']) for block in blocks) == 3


def test_packet_budget_trims_note_text_before_labels_and_never_the_disclosure():
    items = [{**_item(index, ['m' * 300] * 4), 'source_path': f'docs/source-{index}.md'} for index in range(12)]
    packet = packaged(_bundle(items))
    assert packet['metadata_omitted'] is True
    for item in packet['items']:
        assert item['annotations']['total'] == 4 and item['annotations']['hint'] == MORE_NOTES_HINT
    for item in packet['items']:
        item['content'] = ''
    assert rendered_size(packet) <= RECALL_METADATA_BUDGET_BYTES


def test_required_note_headers_survive_an_exhausted_preview_budget(monkeypatch):
    monkeypatch.setattr('daecore.server.packets.NOTE_PREVIEWS_CHARS_MAX', 20)
    packet = packaged(_bundle([_item(1, ['retained note'])]))
    assert packet['items'][0]['annotations'] == {'total': 1, 'items': [], 'hint': MORE_NOTES_HINT}
    assert packet['items'][0]['content'] == 'Exact body 1.'

    # Only the overall metadata limit may refuse mandatory disclosure.
    monkeypatch.setattr('daecore.server.packets.RECALL_METADATA_BUDGET_BYTES', 20)
    with pytest.raises(composer.CompositionBudgetExceeded, match='required recall metadata'):
        packaged(_bundle([_item(1, ['retained note'])]))
