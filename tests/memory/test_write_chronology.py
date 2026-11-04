"""Local changes cannot precede the state they change; stored dates are never clamped."""
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.citations import CitationInput, citations_revision_for
from daecore.memory.records.schema import format_time
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
EARLY = datetime(2026, 1, 1, tzinfo=UTC)
LATE = EARLY + timedelta(seconds=1)


def test_independent_backdated_write_is_allowed_but_annotating_future_state_is_not(store):
    latest = store.remember('Created under the later clock.', now=LATE).record
    independent = store.remember('Independent earlier-clock write.', now=EARLY).record
    assert independent.created_at == EARLY and latest.created_at == LATE
    before = store.get(latest.id).to_dict(), len(store.list_events())
    with pytest.raises(ValueError, match='clock'):
        annotate_record(store, latest.id, content='Must not appear before its parent.', now=EARLY,
            expected_revisions=reviewed_revisions(store, latest.id),
        )
    assert (store.get(latest.id).to_dict(), len(store.list_events())) == before


def test_a_current_note_fences_a_later_local_change_and_a_withdrawn_one_keeps_no_time(store):
    parent = store.remember('A parent with a note.', now=EARLY).record
    target = store.remember('Evidence.', now=EARLY).record
    note = annotate_record(store, parent.id, content='A note.', now=LATE, expected_revisions=reviewed_revisions(store, parent.id))
    regressed = EARLY + timedelta(microseconds=500_000)
    before = store.get(parent.id).to_dict(), len(store.list_events())
    with pytest.raises(ValueError, match='clock'):
        annotate_record(store, parent.id, content='A new note from a regressed clock.', now=regressed,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    with pytest.raises(ValueError, match='clock'):
        store.update_citations(parent.id, citations_revision=citations_revision_for(parent),
                               add=(CitationInput(target.id),), now=regressed,
                               memory_revision=store.observe(parent.id).memory_revision)
    assert (store.get(parent.id).to_dict(), len(store.list_events())) == before
    withdraw_annotation(store, parent.id, note_id=note['note_id'], note_revision=note['note_revision'],
                        now=LATE + timedelta(microseconds=1), expected_revisions=reviewed_revisions(store, parent.id))
    # A withdrawal leaves nothing behind, its time included.
    later = annotate_record(store, parent.id, content='Written after the withdrawal.', now=regressed,
                            expected_revisions=reviewed_revisions(store, parent.id))
    assert later['outcome'] == 'annotated'


def test_after_a_transfer_only_a_note_still_as_carried_keeps_its_source_time_out(store):
    """Receipt resets the clock once: a carried note's source date cannot block
    a change here, but a note written or edited here fences a regressed clock."""
    from daecore.memory.annotation_writes import edit_annotation
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    received = LATE + timedelta(hours=1)
    record = store.remember('Received from a machine whose clock ran ahead.', now=EARLY).record
    carried = annotate_record(store, record.id, content='Dated by the source clock.', now=received + timedelta(days=1),
                              expected_revisions=reviewed_revisions(store, record.id))
    append_historical_events(store, [MemoryEvent(
        record_id=record.id, event_type=MemoryEventType.ARRIVED, created_at=received,
        metadata={'lifecycle_credit': True, 'current': True, 'tier_mode': 'auto',
                  'carried_notes': [carried['note_revision']]},
    )])
    edited = edit_annotation(store, record.id, note_id=carried['note_id'], note_revision=carried['note_revision'],
                             content='Restated here.', now=received + timedelta(minutes=10),
                             expected_revisions=reviewed_revisions(store, record.id))
    assert edited['outcome'] == 'edited'
    before = store.get(record.id).to_dict()
    with pytest.raises(ValueError, match='clock'):
        withdraw_annotation(store, record.id, note_id=edited['note_id'], note_revision=edited['note_revision'],
                            now=received + timedelta(minutes=5), expected_revisions=reviewed_revisions(store, record.id))
    assert store.get(record.id).to_dict() == before


def test_removing_the_last_citation_does_not_erase_its_time_fence(store):
    target = store.remember('Evidence.', now=EARLY).record
    parent = store.remember('A supported claim.', now=EARLY, citations=(CitationInput(target.id),)).record
    store.update_citations(parent.id, citations_revision=citations_revision_for(parent),
                           remove=(parent.citations[0]['edge_id'],), now=LATE,
        memory_revision=store.observe(parent.id).memory_revision,
    )
    current = store.get(parent.id)
    with pytest.raises(ValueError, match='clock'):
        store.update_citations(parent.id, citations_revision=citations_revision_for(current),
                               add=(CitationInput(target.id),), now=EARLY,
            memory_revision=store.observe(parent.id).memory_revision,
        )
    assert store.get(parent.id).to_dict() == current.to_dict()


def test_revert_cannot_rewrite_a_period_from_before_its_correction(store):
    target = store.remember('A claim later retired.', now=EARLY).record
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='No longer correct.', now=LATE, expected_revisions=reviewed_revisions(store, target.id),
    ),
    )
    before = store.get(target.id).to_dict(), len(store.list_events())
    with pytest.raises(ValueError, match='clock'):
        revert_correction(store, correction['correction_id'], now=EARLY)
    assert (store.get(target.id).to_dict(), len(store.list_events())) == before


def test_retirement_checks_event_time_at_fractional_second_precision(store):
    created_at = EARLY + timedelta(microseconds=1)
    target = store.remember('A local retirement must follow creation.', now=created_at).record
    with pytest.raises(ValueError, match='clock'):
        supersede_record(store, target.id, CorrectionRequest(
            reason='Too early.', now=EARLY, expected_revisions=reviewed_revisions(store, target.id),
        ),
        )
    assert store.get(target.id).is_current
    supersede_record(store, target.id, CorrectionRequest(
        reason='Correct instant.', now=created_at + timedelta(microseconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    ),
    )
    assert store.get(target.id).invalid_at == created_at + timedelta(microseconds=1)


def test_a_missing_stored_column_date_is_an_integrity_error_not_clock_skew(store):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    parent = store.remember('A record with damaged query columns.', now=EARLY).record
    conn = store.database._connection()
    conn.execute('UPDATE records SET updated_at=? WHERE id=?', ('', parent.id))
    conn.commit()
    with pytest.raises(MemoryStoreIntegrityError, match='invalid stored timestamp'):
        annotate_record(store, parent.id, content='Cannot infer its chronology.', now=LATE,
            expected_revisions=reviewed_revisions(store, parent.id),
        )


def test_an_empty_latest_event_date_is_not_replaced_with_the_current_clock(store):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    parent = store.remember('A record with a damaged event date.', now=EARLY).record
    conn = store.database._connection()
    conn.execute('UPDATE events SET created_at=? WHERE record_id=?', ('', parent.id))
    conn.commit()
    before = conn.total_changes
    with pytest.raises(MemoryStoreIntegrityError, match='invalid stored timestamp'):
        annotate_record(store, parent.id, content='Cannot guess when its history happened.', now=LATE,
            expected_revisions=reviewed_revisions(store, parent.id),
        )
    assert conn.total_changes == before


@pytest.mark.parametrize('operation', ['remember', 'annotate', 'citations'])
def test_live_clock_is_sampled_after_waiting_for_the_writer_lock(store, monkeypatch, operation):
    parent = store.remember('A record changed while a later caller waited.', now=LATE).record
    target = store.remember('Citation evidence.', now=EARLY).record
    clock = [EARLY]
    monkeypatch.setattr('daecore.memory.writes.utc_now', lambda: clock[0])
    monkeypatch.setattr('daecore.memory.correction.utc_now', lambda: clock[0])
    monkeypatch.setattr('daecore.memory.citation_updates.utc_now', lambda: clock[0])
    locked = store._locked

    @contextmanager
    def after_wait():
        with locked():
            clock[0] = LATE + timedelta(seconds=1)
            yield

    monkeypatch.setattr(store, '_locked', after_wait)
    if operation == 'remember':
        store.remember(parent.content)
    elif operation == 'annotate':
        annotate_record(store, parent.id, content='The queued note.', expected_revisions=reviewed_revisions(store, parent.id))
    else:
        store.update_citations(parent.id, citations_revision=citations_revision_for(parent),
                               add=(CitationInput(target.id),),
            memory_revision=store.observe(parent.id).memory_revision,
        )
    if operation == 'annotate':
        # A note records no event; it carries the time it was written.
        (note,) = store.get(parent.id).metadata['annotations']
        assert note['at'] == format_time(clock[0])
    else:
        assert max(event.created_at for event in store.subject_events_for_record(parent.id)) == clock[0]


def test_pending_replacement_checks_its_target_before_saving_anything(store):
    from daecore.memory.canonical.errors import MemoryWriteTimeError
    from daecore.memory.records.contracts import memory_id

    parent = store.remember('A future-dated correction target.', now=LATE).record
    body = 'This replacement must not be staged in its past.'
    before = store.get(parent.id).to_dict(), store.list_events()
    with pytest.raises(MemoryWriteTimeError):
        store.remember(body, now=EARLY, _pending_winner_for=parent.id)
    assert store.get(memory_id(body)) is None
    assert (store.get(parent.id).to_dict(), store.list_events()) == before


@pytest.mark.parametrize('retired', [False, True])
def test_suggested_candidate_clock_does_not_block_independent_creation(store, retired):
    candidate = store.remember('A later-dated candidate.', now=LATE).record
    if retired:
        supersede_record(store, candidate.id, CorrectionRequest(
            reason='Retired.', now=LATE, expected_revisions=reviewed_revisions(store, candidate.id),
        ),
        )
    before = store.get(candidate.id).to_dict()
    store.configure_similar_memory_probe(threshold=0.9, probe=lambda _content: [(candidate.id, 1.0)])

    result = store.remember('An independent earlier observation.', now=EARLY)

    assert result.record.id != candidate.id
    assert result.record.created_at == EARLY
    assert result.similar_memory_id == (None if retired else candidate.id)
    assert store.get(candidate.id).to_dict() == before


def test_concurrent_exact_winner_ignores_the_unused_suggested_candidate_clock(store, tmp_path):
    from contextlib import closing

    candidate = store.remember('The probe candidate has a later clock.', now=LATE).record
    with closing(MemoryStore(store_config(tmp_path))) as concurrent:
        def probe(content):
            # The exact record appears after the optimistic lookup but before
            # admission. It alone owns the ensuing reaffirmation.
            concurrent.remember(content, now=EARLY)
            return [(candidate.id, 1.0)]

        store.configure_similar_memory_probe(threshold=0.9, probe=probe)
        result = store.remember('The concurrently saved exact body.', now=EARLY)

    assert result.record.content == 'The concurrently saved exact body.'
    assert result.record.created_at == EARLY
    assert store.get(candidate.id).to_dict() == candidate.to_dict()


def test_a_receipt_starts_a_new_clock_for_everything_dated_before_it(store):
    """A source machine's dates, ahead of this one, stay provenance and cannot block a change here."""
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    received = EARLY + timedelta(days=1)
    record = store.remember('Received from a machine whose clock ran ahead.', now=received + timedelta(days=1)).record
    append_historical_events(store, [MemoryEvent(
        record_id=record.id, event_type=MemoryEventType.ARRIVED, created_at=received,
        metadata={'lifecycle_credit': True, 'current': True, 'tier_mode': 'auto', 'carried_notes': []},
    )])
    note = annotate_record(store, record.id, content='Written here.', now=received + timedelta(minutes=1),
                           expected_revisions=reviewed_revisions(store, record.id))
    assert note['outcome'] == 'annotated'
