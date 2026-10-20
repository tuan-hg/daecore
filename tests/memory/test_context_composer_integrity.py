"""Optional presentation cannot change or displace selected evidence."""
import json
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.reference_cleanup import scrub_record_fields
from daecore.memory.records.contracts import SAC_CORRECTION_PROVENANCE_KEY
from daecore.memory.search import MemorySearchHit
from daecore.retrieval import context_composer as composer
from daecore.retrieval.presentation import FOCUS_VALUES
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref, shown
from tests._helpers.recall_packet import packaged, rendered_size
from tests._helpers.records import make_record


def _bundle(items, focus='general'):
    return composer.compose_context_bundle('What is the decision?', items, selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': len(items),
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    }, focus=focus)


@pytest.mark.parametrize('metadata', [
    None,
    {},
    {'annotations_summary': [make_annotation('Related context.', event_id=evt_ref('note'))]},
    {'lifecycle': {'attention': 'dormant', 'dormant_at': '2020-01-01T00:00:00Z',
                   'credited_deliveries': 0}},
], ids=['empty', 'complete', 'additive-note', 'long-dormant-unused'])
def test_whole_evidence_carries_no_inspection_pointer_or_correction_label(metadata):
    items = [] if metadata is None else [{
        'memory_id': mem_ref('ordinary'), 'kind': 'owned_memory',
        'text': 'The retry limit is three because requests have a short deadline.',
        **metadata,
    }]
    bundle = _bundle(items)
    assert all('correction' not in item['presentation'] for item in bundle['items'])
    packet = json.dumps(packaged(bundle))
    assert 'inspection_hint' not in packet and 'replace earlier memories' not in packet
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]


@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_correction_history_offers_optional_detail_without_claiming_an_error(merged, focus):
    reference = mem_ref('winner')
    predecessors = [mem_ref('previous'), mem_ref('other')] if merged else [mem_ref('previous')]
    correction = {'corrected_memory_id': predecessors[0], 'reason': 'Requests have a shorter deadline.'}
    if merged:
        correction['corrected_memory_ids'] = predecessors
    bundle = _bundle([{
        'memory_id': reference,
        'kind': 'owned_memory', 'text': 'The corrected retry limit is three.',
        'correction': correction,
    }], focus=focus)
    expected = {'replaces': predecessors, 'reason': correction['reason']}
    assert bundle['items'][0]['presentation']['correction'] == expected
    packet = packaged(bundle)
    shown_expected = {**expected, 'replaces': [shown(item) for item in predecessors]}
    assert packet['items'][0]['correction'] == shown_expected and packet['items'][0]['rank'] == 1
    assert packet['items'][0]['corrected'] is True
    assert packet['inspection_hint'].count('inspect(id)') == 1
    assert 'replace earlier memories' in packet['inspection_hint']
    assert json.dumps(packet).count(shown(reference)) == 1
    assert bundle['items'][0]['excerpt'] == 'The corrected retry limit is three.'


def test_optional_presentation_overflow_preserves_every_selected_passage(monkeypatch):
    monkeypatch.setattr('daecore.server.packets.RECALL_METADATA_BUDGET_BYTES', 5000)
    items = [{'memory_id': mem_ref(str(i)), 'kind': 'owned_memory', 'origin': 'authored',
              'channel': 'generated_memory', 'text': f'exact evidence {i}',
              'usefulness_probability': .8, 'selection_confident': True,
              'correction': {'corrected_memory_ids': [mem_ref(f'previous-{i}-{j}') for j in range(3)],
                             'reason': 'The supported behavior changed. ' * 8},
              'source_path': f'source-{i}.md',
              'lifecycle': {'effective_tier': 'long', 'attention': 'active'}}
             for i in range(20)]
    bundle = composer.compose_context_bundle('q' * 4000, items, selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': 20,
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    })
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    packet = packaged(bundle)
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    # Trimming may drop the details, never the marker.
    assert [item['rank'] for item in packet['items'] if item.get('corrected')] == list(range(1, 21))
    assert 'replace earlier memories' in packet['inspection_hint']
    assert any('correction' in item for item in packet['items'])
    assert any('correction' not in item for item in packet['items'])
    for original, presented in zip(items, packet['items'], strict=True):
        if 'correction' in presented:
            assert presented['correction'] == {
                'replaces': [shown(item) for item in original['correction']['corrected_memory_ids']],
                'reason': original['correction']['reason']}
    assert packet['metadata_omitted']
    assert packet['inspection_hint'].count('inspect(id)') == 1
    for item in packet['items']:
        item['content'] = ''
    assert rendered_size(packet) <= 5000


def test_note_text_is_dropped_before_source_labels_without_changing_evidence():
    items = [{'memory_id': mem_ref(str(i)), 'text': f'Exact body {i}.',
              'source_path': f'source-{i}.md',
              'annotations_summary': [{'content': '\\"\n' * 170, 'event_id': evt_ref(f'{i}-{n}'),
                                       'at': f'2026-09-{n + 1:02d}T00:00:00Z'} for n in range(4)]}
             for i in range(3)]
    packet = packaged(_bundle(items))
    assert packet['metadata_omitted'] is True
    # Note text goes first, but the disclosure header never leaves.
    assert all(item['annotations']['total'] == 4 for item in packet['items'])
    assert all(item['annotations']['hint'] == 'More notes; inspect.' for item in packet['items'])
    assert any(item['annotations']['items'] == [] for item in packet['items'])
    assert [item['source_path'] for item in packet['items']] == [item['source_path'] for item in items]
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    for item in packet['items']:
        item['content'] = ''
    assert len(json.dumps(packet, ensure_ascii=False)) <= 8000


@pytest.mark.parametrize('historical_correction', [False, True])
@pytest.mark.parametrize('focus', ['general', 'trap'])
def test_history_displays_only_the_returned_versions_notes_and_corrections(historical_correction, focus):
    earlier_note = make_annotation('Note on the earlier words.')
    version = {'memory_id': mem_ref('historical'), 'text': 'Earlier exact words.',
               'annotations_summary': [earlier_note]}
    if historical_correction:
        version['correction'] = {'corrected_memory_id': mem_ref('earliest'), 'reason': 'Earlier reason.'}
    bundle = _bundle([{
        'memory_id': mem_ref('current'), 'text': '', 'historical_versions': [version],
        'annotations_summary': [make_annotation('Note on the current words.')],
        'correction': {'corrected_memory_id': mem_ref('not-returned'), 'reason': 'Current reason.'},
    }], focus=focus)
    packet = packaged(bundle)
    slot = packet['items'][0]
    assert 'annotations' not in slot and 'correction' not in slot
    assert slot['versions'][0]['annotations'] == {
        'total': 1, 'items': [{'content': 'Note on the earlier words.', 'at': earlier_note['at']}],
    }
    assert ('replace earlier memories' in packet.get('inspection_hint', '')) is historical_correction
    assert ('inspection_hint' in packet) is historical_correction
    if historical_correction:
        assert slot['versions'][0]['correction'] == {'replaces': [shown(mem_ref('earliest'))], 'reason': 'Earlier reason.'}
    else:
        assert 'correction' not in slot['versions'][0]


@pytest.mark.parametrize('state', ['single', 'reason-erased', 'partial-merge', 'whole-merge'])
def test_erased_predecessors_do_not_break_recall_or_reappear_as_references(state):
    first, second = mem_ref('first'), mem_ref('second')
    reason = first if state == 'reason-erased' else 'The supported behavior changed.'
    provenance = {'reason': reason, 'correction_id': corr_ref('operation'), 'at': '2026-09-12T00:00:00Z'}
    if state.endswith('merge'):
        provenance['target_ids'] = [first, second]
    else:
        provenance['target_id'] = first
    record = make_record('The current memory remains available.',
                         metadata={SAC_CORRECTION_PROVENANCE_KEY: provenance})
    erased = {first, second} if state == 'whole-merge' else {first}
    assert scrub_record_fields(record, erased)
    context = composer.prepare_memory_context(
        SimpleNamespace(), 'current memory', hits=[MemorySearchHit(record, 1., ['hybrid=1'])],
    )
    packet = packaged(_bundle(context['items']))
    # A shown reference is a prefix of its canonical form, so neither appears.
    assert all(shown(reference) not in json.dumps(packet) for reference in erased)
    assert packet['items'][0]['content'] == record.content
    # The forgotten memories are counted, never named; a reason that was only
    # an erased id leaves the count alone.
    assert packet['items'][0]['correction'] == {
        **({'replaces': [shown(second)]} if state == 'partial-merge' else {}),
        'replaced_forgotten': len(erased),
        **({} if state == 'reason-erased' else {'reason': reason}),
    }
    assert packet['items'][0]['corrected'] is True
    assert 'replace earlier memories' in packet['inspection_hint']
