"""Recall discloses notes exactly: whole notes as evidence, an exact total, a hint that survives."""
from __future__ import annotations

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


def _long_item(index: int, notes: list[str]) -> dict:
    """A result whose passage is long enough that a full reply shortens some."""
    return {**_item(index, notes), 'text': f'Decision {index}. ' + 'The rollout waits for the review. ' * 150}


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


def test_a_note_is_shown_whole_or_not_at_all(monkeypatch):
    from types import SimpleNamespace

    long_note = 'x' * 500
    bundle = _bundle([_item(1, ['y' * 500, long_note])])
    latest = {'note_id': 'note_0000000000000001', 'content': long_note, 'at': '2026-09-02T00:00:00Z'}
    # The preview holds the latest note alone: two would pass a memory's 512 characters.
    core = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    preview = packets.recall_delivery_size(core, automatic=False)

    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', preview + 100)
    (block,) = _blocks(packaged(bundle))
    assert block == {'total': 2, 'items': [latest], 'hint': MORE_NOTES_HINT}, 'no part of the second note joins'

    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', preview - 200)
    packet = packaged(bundle)
    (block,) = _blocks(packet)
    assert block == {'total': 2, 'hint': MORE_NOTES_HINT}, 'the note that cannot fit leaves whole'
    assert packet['items'][0]['content'] == 'Exact body 1.'


def test_shown_notes_count_as_evidence_and_not_against_the_detail_target():
    note = 'n' * 250
    packet = packaged(_bundle([{**_item(index, [note, note]), 'section_path': 'Rollout > Review'}
                               for index in range(20)]))
    blocks = _blocks(packet)
    assert sum(len(entry['content']) for block in blocks
               for entry in block['items']) > packets.RECALL_METADATA_TARGET_BYTES
    assert len(blocks) == 20
    assert all(block['total'] == 2 == len(block['items']) and 'hint' not in block for block in blocks)
    # Nothing an item says about itself is left out to make room for them.
    assert all(item['section_path'] == 'Rollout > Review' for item in packet['items'])
    assert omission_statement(packet) is None
    details = {**packet, 'items': [{**item, 'content': '', 'annotations': {'total': 2}} for item in packet['items']]}
    assert rendered_size(details) <= packets.RECALL_METADATA_TARGET_BYTES


def test_notes_on_the_top_results_outlast_lower_notes_and_passage_text():
    note = 'Checked against the rollout log. ' * 7
    items = [_long_item(index, [note, note]) for index in range(20)]
    packet = packaged(_bundle(items))
    blocks = _blocks(packet)
    # The ten whole results alone hold more text than the reply can; their notes stay,
    # and the lower results' notes go before any passage is shortened.
    assert sum(len(item['text']) for item in items[:10]) > composer.RESPONSE_BUDGET_BYTES
    assert [len(block.get('items', ())) for block in blocks] == [2] * 10 + [0] * 10
    assert all(block['total'] == 2 for block in blocks)
    assert all(block['hint'] == MORE_NOTES_HINT for block in blocks[10:])
    assert 'notes' in omission_statement(packet)
    assert any(item.get('shortened') for item in packet['items'][:10])
    for original, item in zip(items, packet['items'], strict=True):
        assert item['content'] and original['text'].startswith(item['content'])


def test_only_the_lower_notes_a_reply_cannot_hold_are_left_out(monkeypatch):
    from types import SimpleNamespace

    note = 'Checked against the rollout log. ' * 7
    bundle = _bundle([_item(index, [note, note]) for index in range(12)])
    # Past its detail target a reply refills no spare room, so it shows exactly what the fit kept.
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', 20)
    core = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', packets.recall_delivery_size(core, automatic=False) - 50)
    packet = packaged(bundle)
    shown = [len(block.get('items', ())) for block in _blocks(packet)]
    # Saying that a note was left out takes room too, so the lowest result may give both of its notes.
    assert shown[:11] == [2] * 11 and shown[11] < 2
    assert not any(item.get('shortened') for item in packet['items'])


def test_top_notes_give_way_from_the_lowest_rank_before_a_reply_is_refused(monkeypatch):
    # A quote or a backslash takes four bytes in the delivered reply, so these ten
    # previews alone come close to the whole bound set here.
    note = '\\"' * 255
    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', 24_000)
    items = [_long_item(index, [note]) for index in range(20)]
    packet = packaged(_bundle(items))
    assert [item['rank'] for item in packet['items']] == list(range(1, 21))
    blocks = _blocks(packet)
    shown = [len(block.get('items', ())) for block in blocks]
    assert shown[0] == 1 and 0 < sum(shown[:10]) < 10 and shown == sorted(shown, reverse=True)
    assert len(blocks) == 20 and all(block['total'] == 1 for block in blocks)
    for original, item in zip(items, packet['items'], strict=True):
        assert original['text'].startswith(item['content'])


def test_note_dates_are_measured_as_the_widest_offset_shows_them():
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    # A historical offset keeps its seconds, the widest a shown time can be.
    wide = LocalCalendar(tzinfo_zone(timezone(-timedelta(hours=5, seconds=21))))
    note = 'n' * 250
    # Passages of one-letter words leave the fit no slack to hide a date measured shorter than shown.
    items = [{**_item(index, [note, note]), 'text': 'a ' * 3000} for index in range(10)]
    packet = packaged(_bundle(items), calendar=wide)
    blocks = _blocks(packet)
    assert all(len(block['items']) == 2 for block in blocks)
    assert {entry['at'][-9:] for block in blocks for entry in block['items']} == {'-05:00:21'}
    assert any(item.get('shortened') for item in packet['items'])


def test_the_detail_target_takes_no_note_and_only_the_whole_bound_refuses(monkeypatch):
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', 20)
    packet = packaged(_bundle([_item(1, ['retained note'])]))
    assert [note['content'] for note in packet['items'][0]['annotations']['items']] == ['retained note']
    assert packet['items'][0]['content'] == 'Exact body 1.'

    # Only the complete response limit may refuse mandatory disclosure.
    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', 20)
    with pytest.raises(composer.CompositionBudgetExceeded, match='required recall metadata'):
        packaged(_bundle([_item(1, ['retained note'])]))


# Control characters take the most bytes a note can in the delivered reply, so ten previews press on the bound.
_HEAVY = '\x01'


def test_a_top_note_dropped_before_details_were_trimmed_returns_with_the_room_that_frees():
    # At this length the first fit must leave the tenth note out, and trimmed details then free room for it.
    items = [{**_item(index, [_HEAVY * 432]), 'kind': 'source_projection', 'text': 'a ' * 500,
              'source_path': 'memory.md', 'section_path': 'S' * 120} for index in range(20)]
    packet = packaged(_bundle(items))
    assert omission_statement(packet)
    # Shortened passages pushed the details past their target, heading paths gave way, and the room
    # went to the tenth result's note before any passage regained text.
    assert [len(block.get('items', ())) for block in _blocks(packet)] == [1] * 10 + [0] * 10


def test_spare_room_never_shows_a_lower_note_while_a_top_note_is_left_out():
    items = [{**_item(index, [_HEAVY * 480 if index < 10 else 'small note']),
              'text': 'A meaningful passage. ' * 250} for index in range(20)]
    packet = packaged(_bundle(items))
    shown = [len(block.get('items', ())) for block in _blocks(packet)]
    assert 0 in shown[:10], 'the fixture must leave a top note out'
    assert not any(shown[10:])
    assert shown[:10] == sorted(shown[:10], reverse=True)
