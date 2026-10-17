"""A reverted correction changes the present; it never changes the past.

Every state here is built through the real correction verbs, because the
defect these guard against is precisely that `revert` restores `invalid_at`
and `superseded_by` in place: a reader that trusts those columns answers "what
did the store hold at T" with today's arrangement instead of that day's.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.as_of import resolve_selected_as_of
from daecore.memory.correction import (
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.store import MemoryStore
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = datetime(2026, 3, 1, tzinfo=UTC)
T2 = datetime(2026, 6, 1, tzinfo=UTC)
T3 = datetime(2026, 9, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(store_config(tmp_path), encryption_key=b'H' * 32)
    try:
        yield value
    finally:
        value.close()


def _remember(store, content, *, now, **kwargs):
    return store.remember(content, now=now, **kwargs).record


def _winner(store, content, target_id, *, now):
    """Mint a replacement the way `supersede_memory` does — fenced until commit."""
    return _remember(store, content, now=now, _pending_winner_for=target_id)


def _held_at(store, head_id, at):
    items, outside = resolve_selected_as_of(
        ({'memory_id': head_id, 'channel': 'generated_memory', 'text': 'selected'},),
        at, lambda: store,
    )
    if not items:
        return set(), outside
    versions = items[0].get('historical_versions')
    ids = ({version['memory_id'] for version in versions} if versions
           else {items[0]['memory_id']})
    return ids, outside


def test_a_reverted_supersession_still_shows_the_winner_that_stood(store) -> None:
    target = _remember(store, 'Use port 3001.', now=T0)
    winner = _winner(store, 'Use port 3002.', target.id, now=T1)
    correction = supersede_record(
        store, target.id, reason='The service moved.', winner=winner,
        winner_created=True, activate_winner=True, now=T1,
    )
    revert_correction(store, correction['correction_id'], reason='Wrong.', now=T2)

    assert store.get(target.id).is_current, 'the revert restored the target'
    assert _held_at(store, target.id, T1 - TICK)[0] == {target.id}
    # The window the winner actually stood in belongs to the winner ALONE: the
    # target was hidden then, however its columns read today.
    assert _held_at(store, target.id, T1)[0] == {winner.id}
    assert _held_at(store, target.id, T2 - TICK)[0] == {winner.id}
    assert _held_at(store, target.id, T2)[0] == {target.id}


def test_a_reverted_merge_still_shows_the_consolidated_winner(store) -> None:
    first = _remember(store, 'The pool size is ten.', now=T0)
    second = _remember(store, 'The pool holds ten connections.', now=T0)
    winner = _winner(store, 'The pool size is ten connections.', first.id, now=T1)
    correction = merge_records(
        store, [first.id, second.id], reason='Consolidate duplicates.',
        winner=winner, winner_created=True, activate_winner=True, now=T1,
    )
    revert_correction(store, correction['correction_id'], reason='Wrong.', now=T2)

    # The merge winner was PURE-retired by the revert — it points at no
    # successor, so only the correction log can still reach it.
    assert store.get(winner.id).superseded_by is None
    # Both branches were co-valid before the merge and are co-valid again
    # after the revert; between the two, the consolidated body stood alone.
    assert _held_at(store, first.id, T0)[0] == {first.id, second.id}
    assert _held_at(store, first.id, T1)[0] == {winner.id}
    assert _held_at(store, first.id, T2 - TICK)[0] == {winner.id}
    assert _held_at(store, first.id, T2)[0] == {first.id, second.id}


def test_a_revived_record_keeps_both_of_its_separate_periods(store) -> None:
    target = _remember(store, 'The retry budget is three.', now=T0)
    first_winner = _winner(store, 'The retry budget is four.', target.id, now=T1)
    first = supersede_record(
        store, target.id, reason='Raised.', winner=first_winner,
        winner_created=True, activate_winner=True, now=T1,
    )
    revert_correction(store, first['correction_id'], reason='Wrong.', now=T2)
    second_winner = _winner(store, 'The retry budget is five.', target.id, now=T3)
    supersede_record(
        store, target.id, reason='Raised again.', winner=second_winner,
        winner_created=True, activate_winner=True, now=T3,
    )

    assert _held_at(store, second_winner.id, T0)[0] == {target.id}
    assert _held_at(store, second_winner.id, T1)[0] == {first_winner.id}
    assert _held_at(store, second_winner.id, T2 - TICK)[0] == {first_winner.id}
    # Revived at T2, hidden again at T3: two disjoint periods on one record.
    assert _held_at(store, second_winner.id, T2)[0] == {target.id}
    assert _held_at(store, second_winner.id, T3 - TICK)[0] == {target.id}
    assert _held_at(store, second_winner.id, T3)[0] == {second_winner.id}


def test_a_mint_that_never_committed_is_not_a_period(store) -> None:
    """A crashed correction left a fenced winner; it was never held."""
    target = _remember(store, 'The cache ttl is sixty.', now=T0)
    winner = _winner(store, 'The cache ttl is ninety.', target.id, now=T1)

    assert store.get(winner.id).pending_winner_for == target.id
    assert _held_at(store, target.id, T1)[0] == {target.id}
    assert _held_at(store, target.id, T2)[0] == {target.id}


def test_equal_timestamp_boundaries_do_not_treat_insertion_order_as_history(store) -> None:
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    first = _remember(store, 'Initial claim.', now=T0)
    middle = _winner(store, 'Intermediate claim.', first.id, now=T1)
    supersede_record(store, first.id, reason='First change.', winner=middle,
                     winner_created=True, activate_winner=True, now=T1)
    last = _winner(store, 'Final claim.', middle.id, now=T1)
    supersede_record(store, middle.id, reason='Second change.', winner=last,
                     winner_created=True, activate_winner=True, now=T1)
    assert _held_at(store, last.id, T0)[0] == {first.id}
    with pytest.raises(MemoryStoreIntegrityError, match='boundary order is ambiguous'):
        _held_at(store, last.id, T1)


def test_unrelated_history_does_not_increase_selected_chain_query_work(store) -> None:
    from tests._helpers.records import commit_test_records, make_record

    target = _remember(store, 'The selected historical claim.', now=T0)
    unrelated = [make_record(f'Unrelated retained record {i}', created_at=T0, updated_at=T0)
                 for i in range(2_000)]
    commit_test_records(store.backend, unrelated)
    steps = 0

    def progress():
        nonlocal steps
        steps += 100
        return 0

    with store.backend.query_snapshot() as reader:
        connection = reader._connection()
        connection.set_progress_handler(progress, 100)
        try:
            assert [record.id for record in reader.historical_versions_at(target.id, T0)] == [target.id]
        finally:
            connection.set_progress_handler(None, 0)
    assert steps < 2_000, 'one selected chain must not scan unrelated creation or correction events'


def test_historical_notes_follow_creation_edit_and_withdrawal(store) -> None:
    from daecore.memory.correction import annotate_record, edit_annotation, withdraw_annotation
    from daecore.retrieval.context_composer import compose_context_bundle
    from tests._helpers.recall_packet import packaged

    parent = _remember(store, 'The deployment uses a bounded retry policy.', now=T0)
    created = annotate_record(store, parent.id, content='Initially three attempts.', now=T1)
    edited = edit_annotation(store, parent.id, annotation_event_id=created['annotation_event_id'],
                             annotation_revision=created['annotation_revision'], content='Now four attempts.', now=T2)
    withdraw_annotation(store, parent.id, annotation_event_id=created['annotation_event_id'],
                        annotation_revision=edited['annotation_revision'], now=T3)
    for moment, expected in [(T0, []), (T1, ['Initially three attempts.']),
                             (T2, ['Now four attempts.']), (T3, [])]:
        items, gaps = resolve_selected_as_of(
            ({'memory_id': parent.id, 'channel': 'generated_memory', 'text': parent.content},),
            moment, lambda: store,
        )
        assert not gaps
        assert [note['content'] for note in items[0]['annotations_summary']] == expected
        packet = packaged(compose_context_bundle('retry', items, selection={'status': 'historical', 'depth': 1}))
        shown = packet['items'][0]
        assert shown['content'] == parent.content
        if expected:
            assert [note['content'] for note in shown['annotations']['items']] == expected
        else:
            assert 'annotations' not in shown, 'a snapshot before any note or after withdrawal surfaces the body alone'


def test_historical_note_replay_is_bounded_and_never_guesses_missing_history(store, monkeypatch) -> None:
    from daecore.memory.as_of import HistoricalContextTooLarge
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.correction import annotate_record, edit_annotation, withdraw_annotation
    from daecore.memory.records.contracts import MemoryEventType

    parent = _remember(store, 'A claim with retained notes.', now=T0)
    created = annotate_record(store, parent.id, content='First note.', now=T1)
    edited = edit_annotation(store, parent.id, annotation_event_id=created['annotation_event_id'],
                             annotation_revision=created['annotation_revision'], content='Edited note.', now=T2)
    withdraw_annotation(store, parent.id, annotation_event_id=created['annotation_event_id'],
                        annotation_revision=edited['annotation_revision'], now=T3)
    monkeypatch.setattr('daecore.memory.as_of._MAX_ANNOTATION_HISTORY_EVENTS', 1)
    with pytest.raises(HistoricalContextTooLarge, match='annotation history'):
        _held_at(store, parent.id, T1)
    monkeypatch.setattr('daecore.memory.as_of._MAX_ANNOTATION_HISTORY_EVENTS', 4_096)
    connection = store.backend._connection()
    connection.execute('DELETE FROM events WHERE record_id = ? AND event_type = ?',
                       (parent.id, MemoryEventType.ANNOTATION_EDITED.value))
    connection.commit()
    with pytest.raises(MemoryStoreIntegrityError, match='current note set'):
        _held_at(store, parent.id, T1)


def test_shared_historical_notes_are_read_once_per_snapshot(store, monkeypatch) -> None:
    from daecore.memory.correction import annotate_record

    parent = _remember(store, 'A claim selected through multiple passages.', now=T0)
    annotate_record(store, parent.id, content='One retained note.', now=T1)
    monkeypatch.setattr('daecore.memory.as_of._MAX_ANNOTATION_HISTORY_EVENTS', 1)
    selected = {'memory_id': parent.id, 'channel': 'generated_memory', 'text': parent.content}
    items, gaps = resolve_selected_as_of((selected, selected), T1, lambda: store)
    assert not gaps
    assert [item['annotations_summary'][0]['content'] for item in items] == ['One retained note.'] * 2


def test_an_undated_archive_reports_unavailable_history_instead_of_store_corruption(store):
    from daecore.memory.as_of import HistoricalContextUnavailable
    from daecore.memory.correction import annotate_record
    from tests._helpers.memory_state import set_exact_record_state

    parent = _remember(store, 'A preserved body with an undated note archive.', now=T0)
    annotate_record(store, parent.id, content='A formerly active note.', now=T1)
    record = store.get(parent.id)
    record.metadata['annotations_stale'] = record.metadata.pop('annotations')
    set_exact_record_state(store, [record])
    with pytest.raises(HistoricalContextUnavailable, match='membership boundary'):
        _held_at(store, parent.id, T2)


@pytest.mark.parametrize('field,value', [('created_at', None), ('created_at', ''), ('revision', None)])
def test_malformed_persisted_note_history_refuses_before_replay(store, field, value) -> None:
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.correction import annotate_record, withdraw_annotation

    parent = _remember(store, 'A claim whose note was withdrawn.', now=T0)
    created = annotate_record(store, parent.id, content='A withdrawn note.', now=T1)
    withdraw_annotation(store, parent.id, annotation_event_id=created['annotation_event_id'],
                        annotation_revision=created['annotation_revision'], now=T2)
    connection = store.backend._connection()
    event_id = (connection.execute("SELECT event_id FROM events WHERE record_id=? AND event_type='annotation_withdrawn'",
                                   (parent.id,)).fetchone()['event_id']
                if field == 'created_at' else created['annotation_event_id'])
    row = connection.execute('SELECT payload FROM events WHERE event_id=?', (event_id,)).fetchone()
    payload = json.loads(row['payload'])
    if field == 'revision':
        payload['metadata'].pop(field)
    else:
        payload[field] = value
    connection.execute('UPDATE events SET payload=? WHERE event_id=?', (json.dumps(payload), event_id))
    connection.commit()
    with pytest.raises(MemoryStoreIntegrityError, match='annotation history is unreadable'):
        _held_at(store, parent.id, T3)
