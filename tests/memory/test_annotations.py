"""Notes: a bounded set kept on the memory as current state, with no citations or history."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.classifier.inputs import input_digest, memory_input
from daecore.memory.annotation_writes import annotate_record, edit_annotation, withdraw_annotation
from daecore.memory.correction import CorrectionError
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.annotations import (
    AnnotationError,
    active_annotations,
    latest_change_order,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import ANNOTATIONS_CAP, is_note_id, note_revision
from daecore.memory.records.revisions import MemoryRevisionError
from daecore.memory.records.validation import RecordValidationError, validate_record
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import make_record

NOW = datetime(2026, 9, 17, tzinfo=UTC)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _event_types(store, record_id):
    return [event.event_type.value for event in store.subject_events_for_record(record_id)]


def test_latest_note_order_crosses_a_whole_second():
    earlier = make_annotation('Earlier.', at='2026-09-19T12:00:00Z')
    later = make_annotation('Later.', at='2026-09-19T12:00:00.500000Z')
    assert latest_change_order([earlier, later]) == [later, earlier]


def test_returned_notes_are_independent_of_the_stored_record(store):
    parent = store.remember('A supported statement.', now=NOW).record
    annotate_record(store, parent.id, content='Holds for the pool too.', now=NOW,
                    expected_revisions=reviewed_revisions(store, parent.id))
    record = store.get(parent.id)
    expected = active_annotations(record)
    read_copy = active_annotations(record)
    read_copy[0]['content'] = 'Changed by a reader'
    assert active_annotations(record) == expected
    from daecore.memory.search import MemorySearchHit
    from daecore.retrieval.context_composer import prepare_memory_context
    from tests._helpers.read_facts import observed_facts

    context = prepare_memory_context(hits=[
        MemorySearchHit(record, .9, [], store.observe(record.id).memory_revision,
                        read_facts=observed_facts(store, record.id))])
    preview = context['items'][0]['annotations_summary'][0]
    assert set(preview) == {'content', 'note_id', 'at'}
    preview['content'] = 'Presentation changed'
    assert active_annotations(record) == expected


def test_note_and_correction_writes_do_not_scan_unrelated_records(store, monkeypatch):
    from daecore.memory.correction import merge_records, revert_correction, supersede_record

    parent = store.remember('A record with a note.', now=NOW).record
    winner = store.remember('An existing replacement.', now=NOW).record
    peer = store.remember('Another old statement.', now=NOW).record
    monkeypatch.setattr(store.database, 'read_records', lambda: pytest.fail('a bounded correction scanned the store'))
    note = annotate_record(store, parent.id, content='A note.', now=NOW, expected_revisions=reviewed_revisions(store, parent.id))
    edit_annotation(store, parent.id, note_id=note['note_id'],
                             content='An edited note.', now=NOW,
                             expected_revisions=reviewed_revisions(store, parent.id))
    withdraw_annotation(store, parent.id, note_id=note['note_id'], now=NOW,
                        expected_revisions=reviewed_revisions(store, parent.id))
    correction = supersede_record(store, parent.id, CorrectionRequest(
        reason='Replace.', now=NOW, expected_revisions=reviewed_revisions(store, parent.id, winner=winner),
    ), replacement=Replacement(winner),
    )
    revert_correction(store, correction['correction_id'], now=NOW)
    merged = merge_records(store, [parent.id, peer.id], CorrectionRequest(
        reason='Consolidate.', now=NOW,
        expected_revisions=reviewed_revisions(store, [parent.id, peer.id], winner=winner),
    ), replacement=Replacement(winner),
    )
    revert_correction(store, merged['correction_id'], now=NOW)
    assert all(store.get(record.id).is_current for record in (parent, winner, peer))


def test_a_note_is_current_state_named_by_its_own_id(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    reviewed = store.observe(target.id).memory_revision
    events_before = _event_types(store, target.id)

    result = annotate_record(
        store, target.id, content='Confirmed by the load measurement.', author=MemoryAuthor(client='codex', model='claude-test'),
        now=NOW + timedelta(seconds=1), expected_revisions={target.id: reviewed},
    )

    assert result['outcome'] == 'annotated' and result['annotation_count'] == 1
    (note,) = active_annotations(store.get(target.id))
    assert is_note_id(note['note_id']) and note['note_id'] == result['note_id']
    assert (note['client'], note['model'], note['at']) == ('codex', 'claude-test', '2026-09-17T00:00:01Z')
    assert note['revision'] == note_revision(
        note_id=note['note_id'], content=note['content'], client='codex', model='claude-test', at=note['at'])
    assert set(note) == {'note_id', 'revision', 'content', 'client', 'model', 'at'}
    assert _event_types(store, target.id) == events_before, 'no event records a note'
    after = store.get(target.id)
    assert after.updated_at == target.updated_at and after.citations == []
    # A label belongs to the exact text it read, which a note leaves alone.
    assert input_digest(memory_input(after.content)) == input_digest(memory_input(target.content))
    assert store.observe(target.id).memory_revision != reviewed, 'a note changes the reviewed state'


def test_a_memory_stores_at_most_four_notes() -> None:
    from daecore.memory.records.metadata import validate_annotation_collections

    notes = [make_annotation(f'Note {number}.', at='2026-09-17T00:00:00Z')
             for number in range(ANNOTATIONS_CAP + 1)]
    validate_annotation_collections({'annotations': notes[:ANNOTATIONS_CAP]})
    with pytest.raises(ValueError, match=f'at most {ANNOTATIONS_CAP} notes'):
        validate_annotation_collections({'annotations': notes})
    with pytest.raises(ValueError, match='more than once'):
        validate_annotation_collections({'annotations': [notes[0], dict(notes[0])]})


def test_an_identical_note_is_unchanged_and_an_addition_at_capacity_is_refused(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    first = annotate_record(store, target.id, content='note 0', now=NOW, expected_revisions=reviewed_revisions(store, target.id))
    again = annotate_record(store, target.id, content='note 0', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert again['outcome'] == 'unchanged' and again['note_id'] == first['note_id']
    assert len(active_annotations(store.get(target.id))) == 1, 'no duplicate note'

    for index in range(1, 4):
        annotate_record(store, target.id, content=f'note {index}', now=NOW + timedelta(seconds=index + 1),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    before = active_annotations(store.get(target.id))
    assert len(before) == 4
    events_before = len(store.list_events())
    with pytest.raises(AnnotationError) as refused:
        annotate_record(store, target.id, content='one too many', now=NOW + timedelta(minutes=1),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    assert refused.value.code == 'annotation_capacity'
    # Each note's id, text and time, latest first, so one can be chosen without a read.
    assert refused.value.notes == [{key: note[key] for key in ('content', 'note_id', 'at')}
                                   for note in reversed(before)]
    assert active_annotations(store.get(target.id)) == before and len(store.list_events()) == events_before
    assert annotate_record(store, target.id, content='note 3', now=NOW + timedelta(minutes=2),
        expected_revisions=reviewed_revisions(store, target.id),
    )['outcome'] == 'unchanged'


def test_unchanged_notes_check_the_memory_revision_without_writing(store):
    target = store.remember('An annotated memory.', now=NOW).record
    first = annotate_record(store, target.id, content='Original note.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id),
    )
    before_edit = reviewed_revisions(store, target.id)
    edit_annotation(
        store, target.id, note_id=first['note_id'], content='Current note.',
        now=NOW, expected_revisions=before_edit,
    )
    connection = store.database._connection()
    changes = connection.total_changes
    statements = []
    connection.set_trace_callback(statements.append)
    try:
        assert annotate_record(store, target.id, content='Current note.', now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )['outcome'] == 'unchanged'
        assert edit_annotation(
            store, target.id, note_id=first['note_id'],
            content='Current note.', now=NOW, expected_revisions=reviewed_revisions(store, target.id),
        )['outcome'] == 'unchanged'
        # The same text under a token read before the edit is still refused.
        with pytest.raises(MemoryRevisionError) as stale:
            edit_annotation(
                store, target.id, note_id=first['note_id'],
                content='Current note.', now=NOW, expected_revisions=before_edit,
            )
        assert stale.value.code == 'memory_changed'
    finally:
        connection.set_trace_callback(None)
    assert connection.total_changes == changes
    assert any(sql.lstrip().upper().startswith('BEGIN IMMEDIATE') for sql in statements)


def test_an_edit_overwrites_and_a_withdrawal_deletes_without_history(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    events_before = _event_types(store, target.id)
    reviewed = reviewed_revisions(store, target.id)
    added = annotate_record(
        store, target.id, content='Confirmed by the load measurement.', author=MemoryAuthor(client='codex', model='claude-test'),
        now=NOW + timedelta(seconds=1), expected_revisions=reviewed,
    )
    note_id = added['note_id']
    (first,) = active_annotations(store.get(target.id))

    # The note is part of the memory's state: a token read before it was added is stale.
    with pytest.raises(MemoryRevisionError) as stale:
        edit_annotation(store, target.id, note_id=note_id, content='x',
                        now=NOW + timedelta(seconds=2), expected_revisions=reviewed)
    assert stale.value.code == 'memory_changed'
    with pytest.raises(AnnotationError) as unknown:
        edit_annotation(store, target.id, note_id='note_' + 'a' * 16, content='x',
                        now=NOW + timedelta(seconds=2), expected_revisions=reviewed_revisions(store, target.id))
    assert unknown.value.code == 'annotation_unknown'

    edited = edit_annotation(
        store, target.id, note_id=note_id, content='Confirmed twice by the load measurement.',
        author=MemoryAuthor(client='gpt', model='gpt-test'), now=NOW + timedelta(seconds=3),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert edited['outcome'] == 'edited' and edited['note_id'] == note_id
    (note,) = active_annotations(store.get(target.id))
    assert note['content'] == 'Confirmed twice by the load measurement.'
    assert (note['client'], note['model'], note['at']) == ('gpt', 'gpt-test', '2026-09-17T00:00:03Z'), \
        'the editor becomes the writer'
    assert note['revision'] != first['revision'], 'the edit gives the note a new revision'

    withdrawn = withdraw_annotation(
        store, target.id, note_id=note_id, now=NOW + timedelta(seconds=4),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert withdrawn['outcome'] == 'withdrawn' and withdrawn['annotation_count'] == 0
    assert withdrawn['note_id'] == note_id
    assert 'annotations' not in store.get(target.id).metadata
    with pytest.raises(AnnotationError) as twice:
        withdraw_annotation(store, target.id, note_id=note_id,
                            now=NOW + timedelta(seconds=5), expected_revisions=reviewed_revisions(store, target.id))
    assert twice.value.code == 'annotation_unknown'
    assert _event_types(store, target.id) == events_before, 'no event keeps a note version'


def test_a_retired_memory_keeps_its_notes_and_a_revert_brings_them_back(store) -> None:
    from daecore.memory.correction import revert_correction, supersede_record

    target = store.remember('the portal listens on port 3001', now=NOW).record
    annotate_record(store, target.id, content='Checked on the staging host.', now=NOW + timedelta(seconds=1),
                    expected_revisions=reviewed_revisions(store, target.id))
    notes = active_annotations(store.get(target.id))
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='Retired.', now=NOW + timedelta(seconds=2),
        expected_revisions=reviewed_revisions(store, target.id),
    ))
    retired = store.get(target.id)
    assert not retired.is_current and active_annotations(retired) == notes
    revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=3))
    restored = store.get(target.id)
    assert restored.is_current and active_annotations(restored) == notes


def test_an_ineligible_target_refuses_before_any_effect(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    events_before = len(store.list_events())
    with pytest.raises(CorrectionError, match='not found'):
        annotate_record(store, mem_ref('absent'), content='no parent', now=NOW, expected_revisions={})
    with pytest.raises(CorrectionError, match='non-empty'):
        annotate_record(store, target.id, content='  ', now=NOW, expected_revisions=reviewed_revisions(store, target.id))
    assert len(store.list_events()) == events_before and active_annotations(store.get(target.id)) == []


def test_the_durable_note_shape_is_closed() -> None:
    record = make_record('a body')
    record.metadata['annotations'] = [make_annotation('a note')]
    validate_record(record)
    for extra in ('citations', 'event_id', 'evidence_refs'):
        record.metadata['annotations'] = [{**make_annotation('a note'), extra: []}]
        with pytest.raises(RecordValidationError, match='exactly note_id'):
            validate_record(record)
    record.metadata['annotations'] = [{**make_annotation('a note'), 'note_id': 'note_short'}]
    with pytest.raises(RecordValidationError, match='note_id'):
        validate_record(record)
    record.metadata['annotations'] = [{**make_annotation('a note'), 'content': 'altered without a revision'}]
    with pytest.raises(RecordValidationError, match='revision must derive'):
        validate_record(record)
