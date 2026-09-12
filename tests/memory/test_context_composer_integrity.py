"""Optional presentation cannot change or displace selected evidence."""
import json

import pytest

from daecore.retrieval import context_composer as composer
from tests._helpers.evidence_ids import evt_ref, mem_ref
from tests._helpers.recall_packet import packaged


def _bundle(items):
    return composer.compose_context_bundle('What is the decision?', items, selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': len(items),
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    })


@pytest.mark.parametrize('metadata', [
    None,
    {},
    {'annotations_summary': [{'content': 'Related context.', 'event_id': evt_ref('note')}]},
    {'lifecycle': {'attention': 'dormant', 'dormant_at': '2020-01-01T00:00:00Z',
                   'credited_deliveries': 0}},
], ids=['empty', 'complete', 'additive-note', 'long-dormant-unused'])
def test_inspection_hint_is_once_without_spurious_correction_labels(metadata):
    items = [] if metadata is None else [{
        'memory_id': mem_ref('ordinary'), 'kind': 'owned_memory',
        'text': 'The retry limit is three because requests have a short deadline.',
        **metadata,
    }]
    bundle = _bundle(items)
    assert all(not item['presentation'].get('corrected') for item in bundle['items'])
    assert packaged(bundle)['inspection_hint'].count('inspect_memory(reference)') == 1
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]


def test_correction_history_offers_optional_detail_without_claiming_an_error():
    reference = mem_ref('winner')
    bundle = _bundle([{
        'memory_id': reference,
        'kind': 'owned_memory', 'text': 'The corrected retry limit is three.',
        'correction': {'corrected_memory_id': mem_ref('previous')},
    }])
    assert bundle['items'][0]['presentation']['corrected'] is True
    packet = packaged(bundle)
    assert packet['items'][0]['corrected'] and packet['items'][0]['rank'] == 1
    assert packet['inspection_hint'].count('inspect_memory(reference)') == 1
    assert json.dumps(packet).count(reference) == 1
    assert bundle['items'][0]['excerpt'] == 'The corrected retry limit is three.'


def test_optional_presentation_overflow_preserves_every_selected_passage(monkeypatch):
    monkeypatch.setattr('daecore.server.packets.RECALL_PACKET_BUDGET_CHARS', 5000)
    items = [{'memory_id': mem_ref(str(i)), 'kind': 'owned_memory', 'origin': 'authored',
              'channel': 'generated_memory', 'text': f'exact evidence {i}',
              'usefulness_probability': .8, 'selection_confident': True,
              'correction': {'corrected_memory_id': mem_ref(f'previous-{i}')},
              'source_path': 'source/' * 200,
              'lifecycle': {'effective_tier': 'long', 'attention': 'active', 'tier_mode': 'auto'}}
             for i in range(20)]
    bundle = composer.compose_context_bundle('q' * 4000, items, selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': 20,
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    })
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    packet = packaged(bundle)
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    assert all(item['corrected'] for item in packet['items'])
    assert packet['metadata_omitted']
    assert packet['inspection_hint'].count('inspect_memory(reference)') == 1
    for item in packet['items']:
        item['content'] = ''
    assert len(json.dumps(packet, ensure_ascii=False)) <= 5000
