"""A reverted correction changes the present; it never changes the past.

Every state here is built through the real correction verbs, because the
defect these guard against is precisely that `revert` restores `invalid_at`
and `superseded_by` in place: a reader that trusts those columns answers "what
did the store hold at T" with today's arrangement instead of that day's.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.as_of import resolve_selected_as_of
from daecore.memory.correction import (
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.store import MemoryStore

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = datetime(2026, 3, 1, tzinfo=UTC)
T2 = datetime(2026, 6, 1, tzinfo=UTC)
T3 = datetime(2026, 9, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(tmp_path, encryption_key=b'H' * 32)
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
    from daecore.memory.backend_errors import MemoryStoreIntegrityError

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
