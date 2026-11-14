"""Recall discloses notes exactly: bounded whole notes, an exact total, a hint that survives."""
from __future__ import annotations

import json

import pytest

from daecore.memory.read_facts import note_facts
from daecore.memory.records.annotations import MORE_NOTES_HINT
from daecore.retrieval import context_composer as composer
from daecore.server import packets
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.recall_packet import (
    omission_statement,
    packaged,
    rendered_size,
    with_recording_dates,
)


def _bundle(items):
    return composer.compose_context_bundle('What is the decision?', with_recording_dates(items), selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': len(items),
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    }, focus='general')


def _item(index: int, notes: list[str]) -> dict:
    return {
        'memory_id': mem_ref(str(index)), 'kind': 'owned_memory', 'text': f'Exact body {index}.',
        **note_facts([
            {'content': note, 'note_id': f'note_{position:016x}', 'at': f'2026-09-{position + 1:02d}T00:00:00Z'}
            for position, note in enumerate(notes)
        ]),
    }


def _blocks(packet) -> list[dict]:
    return [item['annotations'] for item in packet['items'] if 'annotations' in item]


def test_all_short_notes_fit_in_latest_change_order_with_an_exact_total():
    packet = packaged(_bundle([_item(1, ['first', 'second', 'third'])]))
    (block,) = _blocks(packet)
    # Each note is named by its id, which annotate_memory takes to edit or withdraw it.
    assert block == {'total': 3, 'items': [
        {'note_id': 'note_0000000000000002', 'content': 'third', 'at': '2026-09-03T00:00:00Z'},
        {'note_id': 'note_0000000000000001', 'content': 'second', 'at': '2026-09-02T00:00:00Z'},
        {'note_id': 'note_0000000000000000', 'content': 'first', 'at': '2026-09-01T00:00:00Z'},
    ]}
    assert 'metadata_omitted' not in packet and 'next' not in packet

    packet = packaged(_bundle([_item(1, ['only one'])]))
    (block,) = _blocks(packet)
    assert block == {'total': 1, 'items': [
        {'note_id': 'note_0000000000000000', 'content': 'only one', 'at': '2026-09-01T00:00:00Z'},
    ]}, 'nothing omitted, no hint'
    assert 'annotations' not in packaged(_bundle([_item(1, [])]))['items'][0]


def test_note_text_is_bounded_by_whole_notes_never_fragments(monkeypatch):
    from types import SimpleNamespace

    long_note = 'x' * 500
    bundle = _bundle([_item(1, ['y' * 500, long_note])])
    core = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    baseline = json.loads(packets.reply_body(core, automatic=False))
    baseline['items'][0]['content'] = ''
    baseline['items'][0]['annotations']['items'] = []
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', rendered_size(baseline) + 650)
    packet = packaged(bundle)
    (block,) = _blocks(packet)
    assert block['items'] == [{'note_id': 'note_0000000000000001', 'content': long_note,
                               'at': '2026-09-02T00:00:00Z'}]
    assert block['total'] == 2 and block['hint'] == MORE_NOTES_HINT

    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', rendered_size(baseline) + 100)
    packet = packaged(_bundle([_item(1, [long_note])]))
    (block,) = _blocks(packet)
    assert block == {'total': 1, 'hint': MORE_NOTES_HINT}, 'a note is shown whole or not at all'


def test_response_wide_note_budget_is_admitted_round_robin_and_the_header_always_survives():
    note = 'n' * 400
    items = [_item(index, [note, note]) for index in range(12)]
    packet = packaged(_bundle(items))
    blocks = _blocks(packet)
    assert len(blocks) == 12 and all(block['total'] == 2 for block in blocks)
    metadata = {**packet, 'items': [{**item, 'content': ''} for item in packet['items']]}
    assert rendered_size(metadata) <= packets.RECALL_METADATA_TARGET_BYTES
    shown = [len(block.get('items', ())) for block in blocks]
    assert max(shown) - min(shown) <= 1, 'one note per memory per pass, in result order'
    assert shown[0] >= shown[-1] and sum(shown) >= 1
    assert all(block['hint'] == MORE_NOTES_HINT for block in blocks if block['total'] > len(block.get('items', ())))
    assert all('hint' not in block for block in blocks if block['total'] == len(block.get('items', ())))


def test_note_dates_are_measured_as_the_widest_offset_shows_them():
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    # A historical offset keeps its seconds, the widest a shown time can be.
    wide = LocalCalendar(tzinfo_zone(timezone(-timedelta(hours=5, seconds=21))))
    note = 'n' * 461
    packet = packaged(_bundle([_item(index, [note, note]) for index in range(12)]), calendar=wide)
    blocks = _blocks(packet)
    assert {entry['at'][-9:] for block in blocks for entry in block.get('items', ())} == {'-05:00:21'}
    metadata = {**packet, 'items': [{**item, 'content': ''} for item in packet['items']]}
    assert rendered_size(metadata) <= packets.RECALL_METADATA_TARGET_BYTES


def test_packet_budget_trims_note_text_before_labels_and_never_the_disclosure():
    items = [{**_item(index, ['m' * 300] * 4), 'source_path': f'docs/source-{index}.md'} for index in range(12)]
    packet = packaged(_bundle(items))
    assert 'notes' in omission_statement(packet)
    for item in packet['items']:
        assert item['annotations']['total'] == 4 and item['annotations']['hint'] == MORE_NOTES_HINT
        assert item['source_path'].startswith('docs/source-')
    for item in packet['items']:
        item['content'] = ''
    assert rendered_size(packet) <= packets.RECALL_METADATA_TARGET_BYTES


def test_required_note_headers_survive_an_exhausted_preview_budget(monkeypatch):
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', 20)
    packet = packaged(_bundle([_item(1, ['retained note'])]))
    assert packet['items'][0]['annotations'] == {'total': 1, 'hint': MORE_NOTES_HINT}
    assert packet['items'][0]['content'] == 'Exact body 1.'

    # Only the complete response limit may refuse mandatory disclosure.
    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', 20)
    with pytest.raises(composer.CompositionBudgetExceeded, match='required recall metadata'):
        packaged(_bundle([_item(1, ['retained note'])]))
