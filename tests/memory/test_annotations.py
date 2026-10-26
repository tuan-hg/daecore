"""Notes: bounded active set, editable versions, retained history, own citations."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import (
    CorrectionError,
    annotate_record,
    edit_annotation,
    withdraw_annotation,
)
from daecore.memory.records.annotations import (
    AnnotationError,
    active_annotations,
    annotations_match,
    latest_change_order,
    reduce_annotations,
)
from daecore.memory.records.citations import CitationError, CitationInput
from daecore.memory.records.contracts import (
    ANNOTATIONS_CAP,
    MemoryEventType,
    annotation_revision,
)
from daecore.memory.records.validation import RecordValidationError, validate_record
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import make_record

NOW = datetime(2026, 9, 17, tzinfo=UTC)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_latest_note_order_crosses_a_whole_second():
    earlier = make_annotation('Earlier.', at='2026-09-19T12:00:00Z')
    later = make_annotation('Later.', at='2026-09-19T12:00:00.500000Z')
    assert latest_change_order([earlier, later]) == [later, earlier]


def test_note_replay_checks_citation_bindings_and_returned_notes_are_independent(store):
    from copy import deepcopy

    parent = store.remember('A supported statement.', now=NOW).record
    target = store.remember('Exact supporting words.', now=NOW).record
    annotate_record(store, parent.id, content='Supported here.', citations=(CitationInput(target.id),), now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    record = store.get(parent.id)
    expected = active_annotations(record)
    modified = deepcopy(expected)
    modified[0]['citations'][0]['target_binding']['incarnation_id'] = 'e' * 32
    assert not annotations_match(expected, modified)
    read_copy = active_annotations(record)
    read_copy[0]['citations'][0]['target_binding']['incarnation_id'] = 'f' * 32
    assert active_annotations(record) == expected
    from daecore.memory.search import MemorySearchHit
    from daecore.retrieval.context_composer import prepare_memory_context
    from tests._helpers.read_facts import observed_facts

    context = prepare_memory_context('Supported', hits=[
        MemorySearchHit(record, .9, [], store.observe(record.id).memory_revision,
                        read_facts=observed_facts(store, record.id))], now=NOW)
    preview = context['items'][0]['annotations_summary'][0]
    assert set(preview) == {'content', 'event_id', 'at'}
    preview['content'] = 'Presentation changed'
    assert active_annotations(record) == expected


def test_note_and_correction_writes_do_not_scan_unrelated_records(store, monkeypatch):
    from daecore.memory.correction import merge_records, revert_correction, supersede_record

    parent = store.remember('A record with a note.', now=NOW).record
    winner = store.remember('An existing replacement.', now=NOW).record
    peer = store.remember('Another old statement.', now=NOW).record
    monkeypatch.setattr(store.backend, 'read_records', lambda: pytest.fail('a bounded correction scanned the store'))
    note = annotate_record(store, parent.id, content='A note.', now=NOW, expected_revisions=reviewed_revisions(store, parent.id))
    edited = edit_annotation(store, parent.id, annotation_event_id=note['annotation_event_id'],
                             annotation_revision=note['annotation_revision'], content='An edited note.', now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    withdraw_annotation(store, parent.id, annotation_event_id=note['annotation_event_id'],
                        annotation_revision=edited['annotation_revision'], now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    correction = supersede_record(store, parent.id, winner=winner, reason='Replace.', now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id, winner=winner),
    )
    revert_correction(store, correction['correction_id'], now=NOW)
    merged = merge_records(store, [parent.id, peer.id], winner=winner, reason='Consolidate.', now=NOW,
        expected_revisions=reviewed_revisions(store, [parent.id, peer.id], winner=winner),
    )
    revert_correction(store, merged['correction_id'], now=NOW)
    assert all(store.get(record.id).is_current for record in (parent, winner, peer))


def _note_events(store, record_id):
    return [
        event for event in store.subject_events_for_record(record_id)
        if event.event_type in (
            MemoryEventType.ANNOTATED, MemoryEventType.ANNOTATION_EDITED, MemoryEventType.ANNOTATION_WITHDRAWN,
        )
    ]


def test_a_note_is_its_own_versioned_statement_with_its_own_citations(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    evidence = store.remember('measured at ten under load', now=NOW).record

    result = annotate_record(
        store, target.id, content='Confirmed by the load measurement.', runtime='codex', model='claude-test',
        citations=(CitationInput(evidence.id, source_quote='load measurement', target_quote='under load'),),
        now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )

    assert result['outcome'] == 'annotated' and result['annotation_count'] == 1
    (note,) = active_annotations(store.get(target.id))
    assert note['event_id'] == result['annotation_event_id']
    assert note['revision'] == result['annotation_revision'] == annotation_revision(note['event_id'])
    assert (note['client'], note['model']) == ('codex', 'claude-test')
    (citation,) = note['citations']
    assert citation['target_id'] == evidence.id and citation['source_span'] == [len('Confirmed by the '), len('Confirmed by the load measurement')]
    assert citation['edge_id'].startswith('edge_')
    (event,) = _note_events(store, target.id)
    assert event.event_id == note['event_id'] and event.metadata['revision'] == note['revision']
    assert event.metadata['citations'] == note['citations']
    after = store.get(target.id)
    assert after.updated_at == target.updated_at and after.citations == [] and after.dormant_at == target.dormant_at


def test_a_memory_stores_at_most_four_notes_in_each_collection() -> None:
    """Five active or five archived notes cannot be stored; four can."""
    from daecore.memory.records.metadata import validate_annotation_collections

    notes = [make_annotation(f'Note {number}.', at='2026-09-17T00:00:00Z')
             for number in range(ANNOTATIONS_CAP + 1)]
    for key in ('annotations', 'annotations_stale'):
        validate_annotation_collections({key: notes[:ANNOTATIONS_CAP]})
        with pytest.raises(ValueError, match=f'at most {ANNOTATIONS_CAP} notes'):
            validate_annotation_collections({key: notes})


def test_an_identical_note_is_unchanged_and_an_addition_at_capacity_is_refused(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    first = annotate_record(store, target.id, content='note 0', now=NOW, expected_revisions=reviewed_revisions(store, target.id))
    again = annotate_record(store, target.id, content='note 0', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert again['outcome'] == 'unchanged' and again['annotation_event_id'] == first['annotation_event_id']
    assert len(_note_events(store, target.id)) == 1, 'no duplicate note or event'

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
    assert active_annotations(store.get(target.id)) == before and len(store.list_events()) == events_before
    assert annotate_record(store, target.id, content='note 3', now=NOW + timedelta(minutes=2),
        expected_revisions=reviewed_revisions(store, target.id),
    )['outcome'] == 'unchanged'


def test_unchanged_notes_check_the_revision_without_writing_records_or_events(store):
    target = store.remember('An annotated memory.', now=NOW).record
    first = annotate_record(store, target.id, content='Original note.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id),
    )
    edited = edit_annotation(
        store, target.id, annotation_event_id=first['annotation_event_id'],
        annotation_revision=first['annotation_revision'], content='Current note.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id),
    )
    connection = store.backend._connection()
    changes = connection.total_changes
    statements = []
    connection.set_trace_callback(statements.append)
    try:
        assert annotate_record(store, target.id, content='Current note.', now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )['outcome'] == 'unchanged'
        assert edit_annotation(
            store, target.id, annotation_event_id=first['annotation_event_id'],
            annotation_revision=edited['annotation_revision'], content='Current note.', now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )['outcome'] == 'unchanged'
        with pytest.raises(AnnotationError) as stale:
            edit_annotation(
                store, target.id, annotation_event_id=first['annotation_event_id'],
                annotation_revision=first['annotation_revision'], content='Current note.', now=NOW,
                expected_revisions=reviewed_revisions(store, target.id),
            )
        assert stale.value.code == 'annotation_revision_stale'
    finally:
        connection.set_trace_callback(None)
    assert connection.total_changes == changes
    assert any(sql.lstrip().upper().startswith('BEGIN IMMEDIATE') for sql in statements)
    assert len(_note_events(store, target.id)) == 2


def test_full_note_set_skips_unnecessary_corpus_reads_but_rechecks_possible_duplicates(store):
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    parent = store.remember('A fully annotated memory.', now=NOW).record
    source_id = corp_ref('note evidence')
    body = ['The original source evidence.']
    lookups = []

    def resolve(reference):
        lookups.append(reference)
        return document_target(source_id, f'# Evidence\n\n{body[0]}\n', near=body[0])

    citations = (CitationInput(source_id),)
    first = annotate_record(store, parent.id, content='Cited note.', citations=citations,
                            corpus_resolver=resolve, now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    for index in range(ANNOTATIONS_CAP - 1):
        annotate_record(store, parent.id, content=f'Other note {index}.', now=NOW,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    lookups.clear()
    with pytest.raises(AnnotationError) as full:
        annotate_record(store, parent.id, content='Different note.', citations=citations,
                        corpus_resolver=resolve, now=NOW,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    assert full.value.code == 'annotation_capacity' and not lookups
    same = annotate_record(store, parent.id, content='Cited note.', citations=citations,
                           corpus_resolver=resolve, now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    assert same['outcome'] == 'unchanged' and same['annotation_event_id'] == first['annotation_event_id']
    assert lookups == [source_id]
    body[0] = 'The changed source evidence.'
    with pytest.raises(AnnotationError) as changed:
        annotate_record(store, parent.id, content='Cited note.', citations=citations,
                        corpus_resolver=resolve, now=NOW,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    assert changed.value.code == 'annotation_capacity' and lookups == [source_id, source_id]
    assert len(_note_events(store, parent.id)) == ANNOTATIONS_CAP


@pytest.mark.parametrize('short', [False, True], ids=['full-id', 'short-id'])
def test_edit_authors_a_new_version_and_withdraw_retains_history(store, short) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    evidence = store.remember('measured at ten under load', now=NOW).record
    added = annotate_record(
        store, target.id, content='Confirmed by the load measurement.', runtime='codex', model='claude-test',
        citations=(CitationInput(evidence.id, source_quote='load measurement'),), now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    pointer, revision = added['annotation_event_id'], added['annotation_revision']
    reference = pointer[:20] if short else pointer
    original_edge = active_annotations(store.get(target.id))[0]['citations'][0]['edge_id']

    with pytest.raises(AnnotationError) as stale:
        edit_annotation(store, target.id, annotation_event_id=reference, annotation_revision='f' * 32,
                        content='x', now=NOW + timedelta(seconds=2),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    assert stale.value.code == 'annotation_revision_stale'
    with pytest.raises(AnnotationError) as unknown:
        edit_annotation(store, target.id, annotation_event_id='evt_' + 'a' * 64, annotation_revision=revision,
                        content='x', now=NOW + timedelta(seconds=2),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    assert unknown.value.code == 'annotation_unknown'

    # Omitted citations carry over only while their quoted words still occur once.
    edited = edit_annotation(
        store, target.id, annotation_event_id=reference, annotation_revision=revision,
        content='Confirmed twice by the load measurement.', runtime='gpt', model='gpt-test',
        now=NOW + timedelta(seconds=3),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert edited['outcome'] == 'edited' and edited['annotation_event_id'] == pointer
    assert edited['annotation_revision'] != revision
    (note,) = active_annotations(store.get(target.id))
    assert note['content'] == 'Confirmed twice by the load measurement.' and (note['client'], note['model']) == ('gpt', 'gpt-test')
    assert note['citations'][0]['source_span'] == [len('Confirmed twice by the '), len('Confirmed twice by the load measurement')]
    assert note['citations'][0]['edge_id'] != original_edge and note['revision'] == edited['annotation_revision']
    with pytest.raises(CitationError) as gone:
        edit_annotation(store, target.id, annotation_event_id=reference, annotation_revision=note['revision'],
                        content='The quoted words are gone.', now=NOW + timedelta(seconds=4),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    assert gone.value.code == 'citation_quote_stale'
    cleared = edit_annotation(
        store, target.id, annotation_event_id=reference, annotation_revision=note['revision'],
        content='The quoted words are gone.', citations=(), now=NOW + timedelta(seconds=5),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert active_annotations(store.get(target.id))[0]['citations'] == []
    unchanged = edit_annotation(
        store, target.id, annotation_event_id=reference, annotation_revision=cleared['annotation_revision'],
        content='The quoted words are gone.', now=NOW + timedelta(seconds=6),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert unchanged['outcome'] == 'unchanged' and unchanged['annotation_revision'] == cleared['annotation_revision']

    (creation, first_edit, second_edit) = _note_events(store, target.id)
    assert first_edit.metadata['previous_revision'] == revision and first_edit.metadata['annotation_event_id'] == pointer
    assert second_edit.metadata['previous_revision'] == first_edit.metadata['revision']
    assert creation.metadata['client'] == 'codex', 'the original creator stays on the creation event'

    withdrawn = withdraw_annotation(
        store, target.id, annotation_event_id=reference, annotation_revision=cleared['annotation_revision'],
        model='claude-test', now=NOW + timedelta(seconds=7),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    assert withdrawn['outcome'] == 'withdrawn' and withdrawn['annotation_count'] == 0
    assert active_annotations(store.get(target.id)) == [] and 'annotations_stale' not in store.get(target.id).metadata
    events = _note_events(store, target.id)
    assert [event.event_type.value for event in events] == ['annotated', 'annotation_edited', 'annotation_edited', 'annotation_withdrawn']
    with pytest.raises(AnnotationError) as twice:
        withdraw_annotation(store, target.id, annotation_event_id=reference,
                            annotation_revision=cleared['annotation_revision'], now=NOW + timedelta(seconds=8),
            expected_revisions=reviewed_revisions(store, target.id),
        )
    assert twice.value.code == 'annotation_unknown'
    replayed, consistent = reduce_annotations(events)
    assert consistent and replayed == []


def test_the_active_set_is_exactly_what_the_events_replay_to(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    first = annotate_record(store, target.id, content='first note', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    annotate_record(store, target.id, content='second note', now=NOW + timedelta(seconds=2),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    edit_annotation(
        store, target.id, annotation_event_id=first['annotation_event_id'],
        annotation_revision=first['annotation_revision'], content='first note, revised', now=NOW + timedelta(seconds=3),
        expected_revisions=reviewed_revisions(store, target.id),
    )

    replayed, consistent = reduce_annotations(_note_events(store, target.id))

    assert consistent and annotations_match(active_annotations(store.get(target.id)), replayed)
    assert [note['content'] for note in replayed] == ['first note, revised', 'second note']
    tampered = [dict(note, content='forged') for note in replayed]
    assert not annotations_match(tampered, replayed)


def test_short_note_ids_match_only_the_selected_memory_and_refuse_collisions(store, monkeypatch):
    parent = store.remember('A memory with notes.', now=NOW).record
    other = store.remember('A different memory with notes.', now=NOW).record
    pointers = ['evt_' + 'a' * 16 + f'{number:048x}' for number in range(3)]

    def add_note(record, content, pointer):
        with monkeypatch.context() as scoped:
            scoped.setattr('daecore.memory.correction.memory_event_id', lambda: pointer)
            return annotate_record(store, record.id, content=content, now=NOW,
                expected_revisions=reviewed_revisions(store, record.id),
            )

    first = add_note(parent, 'First note.', pointers[0])
    add_note(other, 'Unrelated note.', pointers[1])
    edited = edit_annotation(store, parent.id, annotation_event_id=pointers[0][:20],
                             annotation_revision=first['annotation_revision'], content='First note, updated.', now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    assert edited['annotation_event_id'] == pointers[0]
    assert active_annotations(store.get(other.id))[0]['content'] == 'Unrelated note.'
    second = add_note(parent, 'Second note.', pointers[2])
    before = store.get(parent.id).to_dict(), store.backend.event_count()
    with pytest.raises(AnnotationError) as ambiguous:
        edit_annotation(store, parent.id, annotation_event_id=pointers[0][:20],
                        annotation_revision=edited['annotation_revision'], content='Must not be written.', now=NOW,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    assert ambiguous.value.code == 'annotation_ambiguous'
    assert pointers[0] in str(ambiguous.value) and pointers[2] in str(ambiguous.value)
    assert pointers[1] not in str(ambiguous.value)
    assert (store.get(parent.id).to_dict(), store.backend.event_count()) == before
    withdrawn = withdraw_annotation(store, parent.id, annotation_event_id=pointers[2],
                                    annotation_revision=second['annotation_revision'], now=NOW,
        expected_revisions=reviewed_revisions(store, parent.id),
    )
    assert withdrawn['annotation_event_id'] == pointers[2]
    assert [entry['event_id'] for entry in active_annotations(store.get(parent.id))] == [pointers[0]]


def test_unusable_citations_and_ineligible_targets_refuse_before_any_effect(store) -> None:
    target = store.remember('the pool size is ten', now=NOW).record
    events_before = len(store.list_events())
    with pytest.raises(CitationError):
        annotate_record(store, target.id, content='cites nothing real', citations=(CitationInput(mem_ref('missing')),), now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )
    with pytest.raises(CitationError):
        annotate_record(store, target.id, content='quote absent', citations=(CitationInput(target.id, source_quote='nope'),), now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )
    with pytest.raises(CorrectionError, match='not found'):
        annotate_record(store, mem_ref('absent'), content='no parent', now=NOW, expected_revisions={})
    assert len(store.list_events()) == events_before and active_annotations(store.get(target.id)) == []


def test_the_durable_note_shape_is_closed() -> None:
    record = make_record('a body')
    record.metadata['annotations'] = [make_annotation('a note')]
    validate_record(record)
    record.metadata['annotations'][0]['evidence_refs'] = []
    with pytest.raises(RecordValidationError, match='exactly event_id'):
        validate_record(record)
    record.metadata['annotations'] = [make_annotation('a note')]
    record.metadata['annotations'][0]['revision'] = 'not-hex'
    with pytest.raises(RecordValidationError, match='revision'):
        validate_record(record)
    record.metadata['annotations'] = [make_annotation('a note', citations=[{'edge_id': 'x'}])]
    with pytest.raises(RecordValidationError, match='citation'):
        validate_record(record)

def test_a_note_chain_that_revisits_a_revision_terminates_and_is_inconsistent() -> None:
    """A malformed edit chain (an edit naming its own revision as the previous one)
    must end with consistent=False, never spin on the same link."""
    from types import SimpleNamespace

    from daecore.memory.records.annotations import reduce_annotations

    created = SimpleNamespace(
        event_id='evt-created', event_type=MemoryEventType.ANNOTATED,
        created_at=datetime(2026, 9, 17, tzinfo=UTC),
        metadata={'content': 'first', 'revision': 'r1', 'citations': []},
    )
    looping = SimpleNamespace(
        event_id='evt-edit', event_type=MemoryEventType.ANNOTATION_EDITED,
        created_at=datetime(2026, 9, 17, 0, 1, tzinfo=UTC),
        metadata={'annotation_event_id': 'evt-created', 'previous_revision': 'r1', 'revision': 'r1',
                  'content': 'again', 'citations': []},
    )

    notes, consistent = reduce_annotations([created, looping])

    assert consistent is False and [note['content'] for note in notes] == ['again']
