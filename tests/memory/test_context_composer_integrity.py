"""Optional presentation cannot change or displace selected evidence."""

import json

import pytest

from daecore.classifier.labels import FOCUS_VALUES
from daecore.memory.read_facts import note_facts
from daecore.memory.records.annotations import MORE_NOTES_HINT
from daecore.memory.search import MemorySearchHit
from daecore.retrieval import context_composer as composer
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import corr_ref, mem_ref, shown
from tests._helpers.read_facts import correction_facts, observed_facts
from tests._helpers.recall_packet import (
    fuller_reads,
    omission_statement,
    packaged,
    rendered_size,
    with_recording_dates,
)


def _bundle(items, focus='general'):
    return composer.compose_context_bundle('What is the decision?', with_recording_dates(items), selection={
        'policy': 'relevance-threshold', 'status': 'confident', 'depth': len(items),
        'calibration_id': 'a' * 64, 'estimated_precision': .8,
    }, focus=focus)


@pytest.mark.parametrize('metadata', [
    None,
    {},
    note_facts([make_annotation('Related context.')]),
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
    assert '"next"' not in packet and 'replaced earlier memories' not in packet
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]


@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_correction_history_offers_optional_detail_without_claiming_an_error(merged, focus):
    reference = mem_ref('winner')
    predecessors = [mem_ref('previous'), mem_ref('other')] if merged else [mem_ref('previous')]
    correction = correction_facts(reference, predecessors, 'Requests have a shorter deadline.')
    bundle = _bundle([{
        'memory_id': reference,
        'kind': 'owned_memory', 'text': 'The corrected retry limit is three.',
        'correction': correction, 'corrected': True,
    }], focus=focus)
    assert bundle['items'][0]['presentation']['correction'] == correction
    packet = packaged(bundle)
    event = packet['items'][0]['correction']['events'][0]
    assert event['replaces'] == [shown(item) for item in predecessors]
    assert event['reason'] == 'Requests have a shorter deadline.'
    assert event['correction_id'] == shown(corr_ref(reference))
    assert packet['items'][0]['rank'] == 1 and packet['items'][0]['corrected'] is True
    # One reply-level call serves every corrected result; the item carries no pointer of its own.
    assert fuller_reads(packet) == [('lineage', 'bodies')]
    assert 'history' not in packet['items'][0]['correction']
    assert bundle['items'][0]['excerpt'] == 'The corrected retry limit is three.'


def test_required_correction_facts_outlive_the_optional_target_but_not_the_delivery_bound(monkeypatch):
    from copy import deepcopy

    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', 5000)
    items = [{'memory_id': mem_ref(str(i)), 'kind': 'owned_memory', 'text': f'exact evidence {i}', 'corrected': True,
              'correction': correction_facts(mem_ref(str(i)), [mem_ref(f'prior-{i}')], 'Changed requirement. ' * 10)}
             for i in range(20)]
    bundle = _bundle(items)
    before = deepcopy(bundle)
    result = packaged(bundle)
    assert len(result['items']) == 20
    assert all(item['corrected'] and item['correction']['events'] for item in result['items'])
    assert rendered_size(result) <= composer.RESPONSE_BUDGET_BYTES
    monkeypatch.setattr(composer, 'RESPONSE_BUDGET_BYTES', 5000)
    with pytest.raises(composer.CompositionBudgetExceeded, match='required recall metadata'):
        packaged(bundle)
    assert bundle == before


def test_notes_past_the_detail_target_cost_no_passage_and_no_note(monkeypatch):
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', 5000)
    items = [{'memory_id': mem_ref(str(i)), 'kind': 'owned_memory', 'text': f'exact evidence {i}',
              **note_facts([make_annotation('Additional context. ' * 10)])}
             for i in range(20)]
    packet = packaged(_bundle(items))
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    assert [item['rank'] for item in packet['items']] == list(range(1, 21))
    notes = [note['content'] for item in packet['items'] for note in item['annotations']['items']]
    assert notes == ['Additional context. ' * 10] * 20
    assert omission_statement(packet) is None
    # The target bounds what an item says besides its passage and the notes it shows.
    for item in packet['items']:
        item['content'] = ''
    assert rendered_size(packet) > 5000
    for item in packet['items']:
        item['annotations'] = {'total': 1}
    assert rendered_size(packet) <= 5000


def test_more_notes_join_in_rounds_by_rank_until_the_reply_is_full():
    # Quotes, backslashes and line breaks take the most bytes a note can inside the delivered reply.
    items = [{'memory_id': mem_ref(str(i)), 'text': f'Exact body {i}.',
              'source_path': f'source-{i}.md',
              **note_facts([{'content': '\\"\n' * 170, 'note_id': f'note_{i:08x}{n:08x}',
                             'at': f'2026-09-{n + 1:02d}T00:00:00Z'} for n in range(4)])}
             for i in range(10)]
    packet = packaged(_bundle(items))
    assert 'notes' in omission_statement(packet)
    # Each memory's preview is one whole note; the rest join a round at a time while the reply has
    # room, and the disclosure header never leaves.
    assert all(item['annotations']['total'] == 4 for item in packet['items'])
    assert all(item['annotations']['hint'] == MORE_NOTES_HINT for item in packet['items'])
    shown = [len(item['annotations']['items']) for item in packet['items']]
    assert 10 < sum(shown) < 40 and max(shown) - min(shown) <= 1 and shown == sorted(shown, reverse=True)
    assert [item['source_path'] for item in packet['items']] == [item['source_path'] for item in items]
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]


@pytest.mark.parametrize('state', ['single', 'reason-erased', 'partial-merge', 'whole-merge'])
@pytest.mark.usefixtures('canonical_store_authority')
def test_erased_predecessors_do_not_break_recall_or_reappear_as_references(store, state):
    from daecore.memory.correction import merge_records, supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from tests._helpers.memory_revisions import reviewed_revisions

    targets = [store.remember('The original rule.').record]
    if state.endswith('merge'):
        targets.append(store.remember('The other original rule.').record)
    record = store.remember('The current memory remains available.').record
    reason = targets[0].id if state == 'reason-erased' else 'The supported behavior changed.'
    ids = [target.id for target in targets]
    correct = merge_records if len(ids) > 1 else supersede_record
    correct(store, ids if len(ids) > 1 else ids[0], CorrectionRequest(
        reason=reason, expected_revisions=reviewed_revisions(store, ids, winner=record)),
        replacement=Replacement(record))
    erased = {target.id: target.incarnation_id for target in (targets if state == 'whole-merge' else targets[:1])}
    store.database.commit_erasure(erased)
    record = store.get(record.id)
    context = composer.prepare_memory_context(
        hits=[MemorySearchHit(record, 1., ['hybrid=1'], memory_revision=store.database.observe_record(record.id).memory_revision,
                              read_facts=observed_facts(store, record.id))],
    )
    packet = packaged(_bundle(context['items']))
    # A shown reference is a prefix of its canonical form, so neither appears.
    assert all(shown(reference) not in json.dumps(packet) for reference in erased)
    assert packet['items'][0]['content'] == record.content
    # The forgotten memories are counted, never named; a reason that was only
    # an erased id leaves the count alone.
    correction = packet['items'][0]['correction']
    if state != 'partial-merge':
        assert correction['relationships_total'] is None
    event = correction['events'][0]
    assert event['replaced_forgotten'] == len(erased)
    assert event['reason'] == (None if state == 'reason-erased' else reason)
    assert event['replaces'] == ([shown(ids[1])] if state == 'partial-merge' else [])
    assert packet['items'][0]['corrected'] is True
    assert ('lineage', 'bodies') in fuller_reads(packet)
