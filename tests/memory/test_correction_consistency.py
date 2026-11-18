"""Write verification, repair and read-only observation on real correction histories."""
from datetime import UTC, datetime

import pytest

from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.revisions import MemoryRevisionError
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 18, tzinfo=UTC)


def replace_memory(store, old, new):
    return supersede_record(store, old.id, CorrectionRequest(
        reason='The limits changed.', now=NOW, expected_revisions=reviewed_revisions(store, old.id, winner=new)),
        replacement=Replacement(store.get(new.id)))['correction_id']


def test_observation_and_repair_of_a_lost_closing_key(store):
    old, new = [store.remember(text, now=NOW).record for text in ('Old limit.', 'New limit.')]
    note = annotate_record(store, old.id, content='Review this limit.', now=NOW,
                           expected_revisions=reviewed_revisions(store, old.id))
    decision = replace_memory(store, old, new)
    conn = store.database._connection()
    original = conn.execute('SELECT closing_operation_key FROM records WHERE id=?', (old.id,)).fetchone()[0]
    revision = store.observe(old.id).memory_revision
    with conn:
        conn.execute('UPDATE records SET closing_operation_key=NULL WHERE id=?', (old.id,))
    before = conn.total_changes
    # A check reads the decisions that name the memories asked about; the replacement's own state is sound.
    assert store.database.retirement_conflicts({old.id}) == {old.id}
    assert not store.database.retirement_conflicts({new.id})
    assert conn.total_changes == before

    def withdraw():
        return withdraw_annotation(store, old.id, note_id=note['note_id'], now=NOW,
                                   expected_revisions=reviewed_revisions(store, old.id))

    with pytest.raises(MemoryRevisionError, match='repaired') as refused:
        withdraw()
    assert refused.value.code == 'memory_changed'
    assert not store.database.retirement_conflicts({old.id})
    assert withdraw()['outcome'] == 'withdrawn'
    assert store.observe(old.id).memory_revision != revision
    assert conn.execute('SELECT closing_operation_key,closed_by FROM records WHERE id=?', (old.id,)).fetchone()[:] == (
        original, decision)


def test_an_edit_costs_the_same_however_long_the_history_behind_its_memory(store):
    conn = store.database._connection()

    def statements_for_a_note(length):
        head = store.remember(f'Version 0 of a history of {length}.', now=NOW).record
        for step in range(1, length + 1):
            new = store.remember(f'Version {step} of a history of {length}.', now=NOW).record
            replace_memory(store, head, new)
            head = new
        revisions = reviewed_revisions(store, head.id)
        seen = []
        conn.set_trace_callback(seen.append)
        try:
            annotate_record(store, head.id, content='A note.', now=NOW, expected_revisions=revisions)
        finally:
            conn.set_trace_callback(None)
        return len(seen)

    assert statements_for_a_note(40) == statements_for_a_note(3)


def test_no_history_length_refuses_a_further_correction(store):
    head = store.remember('Version 0.', now=NOW).record
    for step in range(1, 140):
        new = store.remember(f'Version {step}.', now=NOW).record
        replace_memory(store, head, new)
        head = new
    assert store.get(head.id).is_current and not store.database.retirement_conflicts({head.id})


def test_repair_restores_the_reviewed_route_and_queues_its_projection(store):
    old, new = [store.remember(text, now=NOW).record for text in ('Former limit.', 'Replacement limit.')]
    note = annotate_record(store, old.id, content='Review this limit.', now=NOW,
                           expected_revisions=reviewed_revisions(store, old.id))
    correction = replace_memory(store, old, new)
    conn = store.database._connection()
    with conn:
        conn.execute("UPDATE records SET superseded_by=NULL,route_state='unavailable',route_incarnation_id=NULL"
                     ' WHERE id=?', (old.id,))
        conn.execute('DELETE FROM projection_outbox')
    revision = store.observe(old.id).memory_revision
    # An edit of the replacement names no decision that the damaged memory's fields disagree with.
    annotated = annotate_record(store, new.id, content='Document the replacement.', now=NOW,
                                expected_revisions=reviewed_revisions(store, new.id))
    assert annotated['outcome'] == 'annotated' and store.get(old.id).superseded_by is None
    # The edit that names the damaged memory repairs it and is refused once.
    with pytest.raises(MemoryRevisionError, match='repaired'):
        withdraw_annotation(store, old.id, note_id=note['note_id'], now=NOW,
                            expected_revisions=reviewed_revisions(store, old.id))
    restored = store.get(old.id)
    assert (restored.closed_by, restored.superseded_by, restored.succession.target_incarnation_id) == (
        correction, new.id, new.incarnation_id)
    assert store.observe(old.id).memory_revision != revision
    assert conn.execute('SELECT 1 FROM projection_outbox WHERE record_id=?', (old.id,)).fetchone()


def test_repair_refuses_a_disputed_decision_without_touching_the_records(store):
    old, new = [store.remember(text, now=NOW).record for text in ('Former limit.', 'Replacement limit.')]
    correction = replace_memory(store, old, new)
    conn = store.database._connection()
    with conn:
        conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.invalid_at',?) "
                     "WHERE memory_id=? AND role='target'", ('2026-01-01T00:00:00Z', old.id))
        conn.execute('UPDATE records SET closing_operation_key=NULL WHERE id=?', (old.id,))
    with pytest.raises(CorrectionHistoryError, match=correction):
        annotate_record(store, new.id, content='A disputed correction.', now=NOW,
                        expected_revisions=reviewed_revisions(store, new.id))
    assert conn.execute('SELECT closing_operation_key FROM records WHERE id=?', (old.id,)).fetchone()[0] is None




def test_a_retirement_without_any_decision_cannot_be_published_by_an_ordinary_edit(store):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from daecore.memory.records.succession import TERMINAL_SUCCESSION

    record = store.remember('An ordinary observation.', now=NOW).record
    record.invalid_at, record.succession = NOW, TERMINAL_SUCCESSION
    event = MemoryEvent(record_id=record.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW)
    with pytest.raises(CorrectionHistoryError, match=record.id):
        store.database.commit_record_events([record], [event])
    assert store.get(record.id).is_current
    assert [entry.event_type for entry in store.list_events()] == [MemoryEventType.CREATED]


def test_an_unowned_history_entry_blocks_edits_even_when_the_record_is_current(store):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent

    record = store.remember('A retained observation.', now=NOW).record
    dangling = MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_PARTICIPANT, created_at=NOW)
    with pytest.raises(CorrectionHistoryError, match=record.id):
        store.database.commit_record_events([record], [dangling])
    assert [entry.event_type for entry in store.list_events()] == [MemoryEventType.CREATED]


def test_an_edit_checks_the_recorded_instance_of_a_reused_replacement(store):
    import secrets

    old, new = [store.remember(text, now=NOW).record for text in ('Before.', 'After.')]
    replace_memory(store, old, new)
    conn = store.database._connection()
    with conn:
        conn.execute('UPDATE records SET incarnation_id=? WHERE id=?', (secrets.token_hex(32), new.id))
    assert new.id in store.database.retirement_conflicts({new.id})
