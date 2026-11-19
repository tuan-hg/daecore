"""Current supersede, merge, annotate, and revert invariants."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import (
    CorrectionError,
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.annotations import active_annotations
from daecore.memory.records.authorship import MemoryAuthor, author_chain
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.coordinates import Origin
from daecore.memory.search import score_memory
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record

NOW = datetime(2026, 6, 24, tzinfo=UTC)


pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _remember(store: MemoryStore, content: str, **kwargs):
    # Attention is derived from the dormancy deadline, so it is not something
    # a writer sets — a freshly written record is active by construction.
    kwargs.setdefault("now", NOW)
    return store.remember(content, **kwargs).record


def _hidden_winner(store: MemoryStore, content: str, target_id: str, *, now=NOW):
    return _remember(
        store,
        content,
        _pending_winner_for=target_id,
        now=now,
    )


@pytest.mark.parametrize('target_id', ['', False, 'imp_' + 'a' * 64])
def test_pending_winner_requires_an_exact_owned_target_before_writing(store, target_id):
    with pytest.raises((TypeError, ValueError)):
        _remember(store, 'Uncommitted replacement.', _pending_winner_for=target_id)
    assert store.list_records(include_inactive=True) == []
    assert store.list_events() == []


def test_pending_winner_is_fenced_without_metadata_and_only_its_target_can_retry(store):
    first = _remember(store, 'First target.')
    other = _remember(store, 'Other target.')
    pending = _remember(store, 'Replacement.', _pending_winner_for=first.id)
    assert not pending.is_current and pending.pending_winner_for == first.id
    assert store.database.health_counts()['current_memories'] == 2, 'an uncommitted winner is not current'
    before = store.get(pending.id).to_dict()
    with pytest.raises(ValueError, match='inactive revision'):
        _remember(store, 'Replacement.', _pending_winner_for=other.id)
    assert store.get(pending.id).to_dict() == before


def test_a_pending_winner_is_marked_at_birth_and_its_retry_earns_no_credit(store) -> None:
    target = _remember(store, 'Target.')
    pending = _remember(store, 'Replacement.', _pending_winner_for=target.id)

    _remember(store, 'Replacement.', _pending_winner_for=target.id, now=NOW + timedelta(seconds=1))

    created, retried = store.subject_events_for_record(pending.id)
    assert created.metadata['created_pending_correction'] is True
    assert retried.event_type is MemoryEventType.REINFORCED
    assert retried.metadata['lifecycle_credit'] is False
    assert not store.get(pending.id).is_current


def test_store_reads_show_a_retired_revision_only_when_asked(store) -> None:
    kept = _remember(store, 'Still true.')
    retired = _remember(store, 'No longer true.')
    supersede_record(store, retired.id, CorrectionRequest(
        reason='Corrected.', now=NOW, expected_revisions=reviewed_revisions(store, retired.id),
    ))

    assert [record.id for record in store.list_records()] == [kept.id]
    assert {record.id for record in store.list_records(include_inactive=True)} == {kept.id, retired.id}
    windows = [[record.id for record in window] for window in store.iter_record_batches(batch_size=1)]
    assert windows == [[kept.id]], 'a window of only retired revisions is skipped, not yielded empty'
    assert len(list(store.iter_record_batches(include_inactive=True, batch_size=1))) == 2


def test_pure_retire_closes_validity_and_preserves_the_record(store) -> None:
    target = _remember(store, "The service uses port 3001.")

    result = supersede_record(
        store,
        target.id,
        CorrectionRequest(
            reason="The old port is no longer valid.",
            author=MemoryAuthor(client="codex", session="session-1"), now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        ),
    )

    retired = store.get(target.id)
    assert result["mode"] == "retire"
    assert retired is not None and not retired.is_current
    assert retired.invalid_at == NOW
    assert retired.superseded_by is None
    assert retired.content == target.content
    assert score_memory(retired, "service port") is None
    assert author_chain(retired)[-1]["action"] == "superseded"


def test_retrieval_visible_correction_still_enqueues_projection(store) -> None:
    target = _remember(store, "The service uses port 3001.")
    for pending in store.database.pending_projection():
        store.database.complete_projection(pending.seq)

    supersede_record(
        store,
        target.id,
        CorrectionRequest(
            reason="The old port is no longer valid.", now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        ),
    )

    assert [
        (pending.record_id, pending.op)
        for pending in store.database.pending_projection()
    ] == [(target.id, 'upsert')]


def test_the_retirement_decision_keeps_only_the_state_needed_for_undo(store) -> None:
    target = _remember(store, "Use two decimal places.")

    result = supersede_record(store, target.id, CorrectionRequest(
        reason="Use four places.", now=NOW, expected_revisions=reviewed_revisions(store, target.id),
    ),
    )
    operation = store.database.correction_history(result['correction_id']).operation()
    (slot,) = operation.targets
    (entry,) = store.database.correction_events(operation.public_id)
    assert (entry.event_id, entry.record_id, entry.event_type, entry.metadata, entry.reason) == (
        slot.event_id, target.id, MemoryEventType.SUPERSEDED, {}, None)
    assert slot.preimage == {
        "superseded_by": None,
        "succession": None,
        "invalid_at": None,
        "closed_by": None,
        "incarnation_id": target.incarnation_id,
        "authors": [],
        "first_recorded": {"created_at": '2026-06-24T00:00:00Z', "carried": {}},
    }


def test_replacement_activation_and_revert_are_atomic_as_one_correction(store) -> None:
    target = _remember(store, "Use port 3001.")
    winner = _hidden_winner(store, "Use port 3002.", target.id)

    result = supersede_record(
        store,
        target.id,
        CorrectionRequest(
            reason="The service moved.", now=NOW,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    old = store.get(target.id)
    current = store.get(winner.id)
    assert old is not None and old.superseded_by == winner.id and not old.is_current
    assert current is not None and current.is_current
    assert store.database.replaced_memories(current.id) == (target.id,)

    reverted = revert_correction(
        store,
        result["correction_id"],
        now=NOW + timedelta(minutes=1),
    )

    assert reverted['removed_count'] == 1
    assert reverted["replacement_retired"] is False
    assert store.get(target.id).is_current
    assert store.get(winner.id) is None


def test_revert_is_idempotently_refused(store) -> None:
    target = _remember(store, "Old setting.")
    result = supersede_record(store, target.id, CorrectionRequest(reason="Retire it.", now=NOW, expected_revisions=reviewed_revisions(store, target.id)),
    )
    revert_correction(store, result["correction_id"], now=NOW + timedelta(seconds=1))

    with pytest.raises(CorrectionError, match="already been reverted"):
        revert_correction(store, result["correction_id"], now=NOW + timedelta(seconds=2))


def test_resolving_and_reverting_one_correction_does_not_scan_or_decode_unrelated_history(store, monkeypatch):
    from daecore.memory.records.schema import MemoryEvent
    from daecore.memory.reference import resolve_correction_reference

    target = _remember(store, 'The old deployment rule.')
    correction_id = supersede_record(store, target.id, CorrectionRequest(
        reason='No longer applicable.', now=NOW, expected_revisions=reviewed_revisions(store, target.id),
    ),
    )['correction_id']
    conn = store.database._connection()

    def lookup_steps():
        steps = 0

        def progressed():
            nonlocal steps
            steps += 1
            return 0

        conn.set_progress_handler(progressed, 1)
        try:
            assert resolve_correction_reference(store, correction_id[:21], operation='revert') == correction_id
        finally:
            conn.set_progress_handler(None, 0)
        return steps

    small_lookup = lookup_steps()
    for number in range(80):
        unrelated = _remember(store, f'Independent durable fact number {number}.')
        supersede_record(store, unrelated.id, CorrectionRequest(
            reason='An unrelated correction.', now=NOW,
            expected_revisions=reviewed_revisions(store, unrelated.id),
        ),
        )
    decoded = []
    decode = MemoryEvent.from_dict

    def tracked(payload):
        decoded.append(payload['record_id'])
        return decode(payload)

    monkeypatch.setattr(MemoryEvent, 'from_dict', tracked)
    assert lookup_steps() <= small_lookup * 2
    assert decoded == []
    reverted = revert_correction(store, correction_id, now=NOW + timedelta(seconds=1))
    assert reverted['target_id'] == target.id and store.get(target.id).is_current
    assert decoded and set(decoded) == {target.id}


def test_revert_refuses_to_overwrite_a_later_revision(store) -> None:
    target = _remember(store, "First revision.")
    first = supersede_record(store, target.id, CorrectionRequest(
        reason="First correction.", now=NOW, expected_revisions=reviewed_revisions(store, target.id),
    ),
    )
    revert_correction(store, first["correction_id"], now=NOW + timedelta(seconds=1))
    supersede_record(store, target.id, CorrectionRequest(
        reason="Later correction.", now=NOW + timedelta(seconds=2),
        expected_revisions=reviewed_revisions(store, target.id),
    ),
    )

    with pytest.raises(CorrectionError, match="already been reverted"):
        revert_correction(store, first["correction_id"], now=NOW + timedelta(seconds=3))


@pytest.mark.parametrize('merge', [False, True])
@pytest.mark.parametrize('dependent', ['retire', 'replace', 'reuse', 'merge_reuse'])
def test_undo_refuses_dependents_atomically_and_safe_order_restores_state(store, merge, dependent):
    first = _remember(store, 'Original claim.')
    other = _remember(store, 'Other original claim.')
    winner = _hidden_winner(store, 'Corrected claim.', first.id)
    if merge:
        correction = merge_records(store, [first.id, other.id], CorrectionRequest(
            reason='Consolidate.', now=NOW,
            expected_revisions=reviewed_revisions(store, [first.id, other.id], winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
        )
    else:
        correction = supersede_record(store, first.id, CorrectionRequest(
            reason='Correct.', now=NOW,
            expected_revisions=reviewed_revisions(store, first.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
        )
    winner = store.get(winner.id)
    at = NOW + timedelta(seconds=1)
    if dependent == 'retire':
        later = supersede_record(store, winner.id, CorrectionRequest(
            reason='Withdraw.', now=at, expected_revisions=reviewed_revisions(store, winner.id),
        ),
        )
    elif dependent == 'replace':
        newer = _hidden_winner(store, 'Newer corrected claim.', winner.id)
        later = supersede_record(store, winner.id, CorrectionRequest(
            reason='Correct again.', now=at,
            expected_revisions=reviewed_revisions(store, winner.id, winner=newer, winner_created=True),
        ), replacement=Replacement(newer, created=True, activate=True),
        )
    else:
        extra = _remember(store, 'Independently recorded claim.')
        if dependent == 'merge_reuse':
            extra_two = _remember(store, 'Another independently recorded claim.')
            later = merge_records(store, [extra.id, extra_two.id], CorrectionRequest(
                reason='Reuse consolidated claim.', now=at,
                expected_revisions=reviewed_revisions(store, [extra.id, extra_two.id], winner=winner),
            ), replacement=Replacement(winner),
            )
        else:
            later = supersede_record(store, extra.id, CorrectionRequest(
                reason='Reuse corrected claim.', now=at,
                expected_revisions=reviewed_revisions(store, extra.id, winner=winner),
            ), replacement=Replacement(winner),
            )

    # Compare the entire canonical database, including events and projection work.
    def database_state():
        conn = store.database._connection()
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {name: [tuple(row) for row in conn.execute('SELECT * FROM "' + name.replace('"', '""') + '"')]
                for name in tables}

    before = database_state()
    with pytest.raises(CorrectionError) as refused:
        revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=1))
    assert later['correction_id'] in str(refused.value)
    assert 'first' in str(refused.value).lower()
    assert database_state() == before

    revert_correction(store, later['correction_id'], now=at + timedelta(seconds=2))
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=3))
    assert store.get(first.id).is_current and store.get(other.id).is_current
    assert store.get(winner.id) is None
    if dependent in ('reuse', 'merge_reuse'):
        assert store.get(extra.id).is_current
        if dependent == 'merge_reuse':
            assert store.get(extra_two.id).is_current
    elif dependent == 'replace':
        assert store.get(newer.id) is None


def test_the_unlocked_undo_check_never_holds_a_damaged_record(store):
    import json

    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.correction import undo_dependents

    target = _remember(store, 'Original claim.')
    winner = _hidden_winner(store, 'Corrected claim.', target.id)
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='Correct.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
    ), replacement=Replacement(winner, created=True, activate=True))
    conn = store.database._connection()
    damaged = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (winner.id,)).fetchone()[0])
    del damaged['schema_version']
    with store._locked():
        conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(damaged), winner.id))
        conn.commit()

    # The check outside the writer lock reads only: the damaged replacement is reported, not held.
    with pytest.raises(MemoryStoreIntegrityError):
        undo_dependents(store, correction['correction_id'])
    assert conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 0


def test_an_undo_holds_a_damaged_replacement_and_refuses_cleanly(store):
    import json

    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.correction import CorrectionError

    target = _remember(store, 'Original claim.')
    winner = _hidden_winner(store, 'Corrected claim.', target.id)
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='Correct.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
    ), replacement=Replacement(winner, created=True, activate=True))
    conn = store.database._connection()
    damaged = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (winner.id,)).fetchone()[0])
    del damaged['schema_version']
    with store._locked():
        conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(damaged), winner.id))
        conn.commit()

    # The undo itself may isolate what it reads, as every writing call does; it then refuses with a reason,
    # never a database error, and a retry finds the record already held.
    for _attempt in range(2):
        with pytest.raises((CorrectionError, MemoryStoreIntegrityError)) as refused:
            revert_correction(store, correction['correction_id'])
        assert 'transaction' not in str(refused.value)
    assert [row[0] for row in conn.execute('SELECT record_id FROM record_holds')] == [winner.id]
    assert store.get(target.id) is None or not store.get(target.id).is_current


def test_undo_names_transitive_dependencies_in_safe_order_even_at_the_same_time(store):
    first = _remember(store, 'First claim.')
    second = _hidden_winner(store, 'Second claim.', first.id)
    c1 = supersede_record(store, first.id, CorrectionRequest(
        reason='First correction.', now=NOW,
        expected_revisions=reviewed_revisions(store, first.id, winner=second, winner_created=True),
    ), replacement=Replacement(second, created=True, activate=True),
    )
    third = _hidden_winner(store, 'Third claim.', second.id)
    c2 = supersede_record(store, second.id, CorrectionRequest(
        reason='Second correction.', now=NOW,
        expected_revisions=reviewed_revisions(store, second.id, winner=third, winner_created=True),
    ), replacement=Replacement(third, created=True, activate=True),
    )
    c3 = supersede_record(store, third.id, CorrectionRequest(
        reason='Retire third.', now=NOW, expected_revisions=reviewed_revisions(store, third.id),
    ),
    )
    with pytest.raises(CorrectionError) as refused:
        revert_correction(store, c1['correction_id'], now=NOW)
    message = str(refused.value)
    assert c3['correction_id'] in message and c2['correction_id'] in message
    assert message.index(c3['correction_id']) < message.index(c2['correction_id'])
    for correction in (c3, c2, c1):
        revert_correction(store, correction['correction_id'], now=NOW)
    assert store.get(first.id).is_current
    assert store.get(second.id) is None and store.get(third.id) is None


def test_reused_winners_earlier_merge_marker_does_not_block_valid_undo(store):
    old = _remember(store, 'Old fragment.')
    old_two = _remember(store, 'Another old fragment.')
    winner = _hidden_winner(store, 'Existing consolidated claim.', old.id)
    merge_records(store, [old.id, old_two.id], CorrectionRequest(
        reason='Earlier unrelated merge.', now=NOW,
        expected_revisions=reviewed_revisions(store, [old.id, old_two.id], winner=winner, winner_created=True),
    ), replacement=Replacement(winner, created=True, activate=True),
    )
    first = _remember(store, 'First new fragment.')
    second = _remember(store, 'Second new fragment.')
    reused = merge_records(store, [first.id, second.id], CorrectionRequest(
        reason='Reuse existing claim.', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, [first.id, second.id, winner.id]),
    ), replacement=Replacement(store.get(winner.id)),
    )
    newer = _hidden_winner(store, 'Latest consolidated claim.', winner.id, now=NOW + timedelta(seconds=2))
    supersede_record(store, winner.id, CorrectionRequest(
        reason='Later replacement.', now=NOW + timedelta(seconds=2),
        expected_revisions=reviewed_revisions(store, winner.id, winner=newer, winner_created=True),
    ), replacement=Replacement(newer, created=True, activate=True),
    )
    result = revert_correction(store, reused['correction_id'], now=NOW + timedelta(seconds=3))
    assert not result['replacement_retired']
    assert store.get(first.id).is_current and store.get(second.id).is_current
    assert not store.get(winner.id).is_current and store.get(winner.id).superseded_by == newer.id
    assert store.get(newer.id).is_current


def test_a_replacement_carries_the_earliest_date_its_claims_were_first_recorded(store) -> None:
    from daecore.memory.correction import first_recorded_at

    admin = _remember(store, "Port 3003 serves the admin API.", now=NOW - timedelta(days=90))
    api = _remember(store, "Port 3001 serves the API.", now=NOW - timedelta(days=60))
    moved = _hidden_winner(store, "Port 3002 serves the API.", api.id)
    supersede_record(store, api.id, CorrectionRequest(
        reason="The API moved.", now=NOW,
        expected_revisions=reviewed_revisions(store, api.id, winner=moved, winner_created=True),
    ), replacement=Replacement(moved, created=True, activate=True),
    )
    current = store.get(moved.id)
    assert first_recorded_at(current) == NOW - timedelta(days=60)

    # A chain carries the date on; a merge keeps the earliest of its targets.
    later = NOW + timedelta(days=1)
    merged = _hidden_winner(store, "Ports 3002 and 3003 serve the APIs.", moved.id)
    merge_records(store, [moved.id, admin.id], CorrectionRequest(
        reason="One port table.", now=later,
        expected_revisions=reviewed_revisions(store, [moved.id, admin.id], winner=merged, winner_created=True),
    ), replacement=Replacement(merged, created=True, activate=True),
    )
    winner = store.get(merged.id)
    assert first_recorded_at(winner) == NOW - timedelta(days=90)

    # Forgetting removes the live links and invalidates the winner's edit token, while its date stays established.
    observed = store.observe(winner.id)
    assert set(observed.record.linked_memory_ids) == {moved.id, admin.id}
    store.database.commit_erasure({record.id: record.incarnation_id for record in (moved, admin)})
    (retained,) = store.database.forgotten_predecessors(winner.id)
    assert retained['replaced_forgotten'] == 2
    updated = store.observe(winner.id)
    assert updated.memory_revision != observed.memory_revision and updated.record.linked_memory_ids == []
    winner = updated.record
    assert first_recorded_at(winner) == NOW - timedelta(days=90)


def test_a_correction_onto_an_existing_memory_carries_its_date_until_reverted(store) -> None:
    from daecore.memory.correction import first_recorded_at

    old = _remember(store, "Port 3001 serves the API.", now=NOW - timedelta(days=60))
    saved = _remember(store, "Port 3002 serves the API.", now=NOW - timedelta(days=1))
    other = _remember(store, "Port 3004 serves the API.", now=NOW - timedelta(days=30))
    # An agent saved first, then corrected the older memory onto that saved one.
    replaced = supersede_record(store, old.id, CorrectionRequest(
        reason="The API moved.", now=NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=saved),
    ), replacement=Replacement(saved),
    )
    assert first_recorded_at(store.get(saved.id)) == NOW - timedelta(days=60)
    revert_correction(store, replaced["correction_id"], now=NOW + timedelta(minutes=1))
    assert store.get(saved.id).is_current
    assert first_recorded_at(store.get(saved.id)) == NOW - timedelta(days=1)

    merged = merge_records(store, [old.id, other.id], CorrectionRequest(
        reason="One port.", now=NOW + timedelta(minutes=2),
        expected_revisions=reviewed_revisions(store, [old.id, other.id, saved.id]),
    ), replacement=Replacement(store.get(saved.id)),
    )
    assert first_recorded_at(store.get(saved.id)) == NOW - timedelta(days=60)
    revert_correction(store, merged["correction_id"], now=NOW + timedelta(minutes=3))
    assert store.get(saved.id).is_current
    assert first_recorded_at(store.get(saved.id)) == NOW - timedelta(days=1)


@pytest.mark.parametrize("merge", [False, True])
def test_a_reverted_correction_takes_its_date_back_from_a_retired_memory(store, merge) -> None:
    from daecore.memory.correction import first_recorded_at

    old = _remember(store, "Port 3001 serves the API.", now=NOW - timedelta(days=60))
    other = _remember(store, "Port 3004 serves the API.", now=NOW - timedelta(days=30))
    saved = _remember(store, "Port 3002 serves the API.", now=NOW - timedelta(days=1))
    if merge:
        carried = merge_records(store, [old.id, other.id], CorrectionRequest(
            reason="One port.", now=NOW,
            expected_revisions=reviewed_revisions(store, [old.id, other.id], winner=saved),
        ), replacement=Replacement(saved),
        )
    else:
        carried = supersede_record(store, old.id, CorrectionRequest(
            reason="The API moved.", now=NOW,
            expected_revisions=reviewed_revisions(store, old.id, winner=saved),
        ), replacement=Replacement(saved),
        )
    retired = supersede_record(store, saved.id, CorrectionRequest(
        reason="Wrong port.", now=NOW + timedelta(minutes=1),
        expected_revisions=reviewed_revisions(store, saved.id),
    ),
    )
    revert_correction(store, carried["correction_id"], now=NOW + timedelta(minutes=2))
    # Bringing the saved memory back must not bring back the reverted date.
    revert_correction(store, retired["correction_id"], now=NOW + timedelta(minutes=3))
    assert store.get(saved.id).is_current
    assert first_recorded_at(store.get(saved.id)) == NOW - timedelta(days=1)


def test_reverting_an_earlier_correction_corrects_the_date_a_later_one_carried_on(store) -> None:
    from daecore.memory.correction import first_recorded_at

    old = _remember(store, "Port 3001 serves the API.", now=NOW - timedelta(days=60))
    saved = _remember(store, "Port 3002 serves the API.", now=NOW - timedelta(days=10))
    first = supersede_record(store, old.id, CorrectionRequest(
        reason="The API moved.", now=NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=saved),
    ), replacement=Replacement(saved),
    )
    newer = _hidden_winner(store, "Port 3003 serves the API.", saved.id)
    supersede_record(store, saved.id, CorrectionRequest(
        reason="It moved again.", now=NOW + timedelta(minutes=1),
        expected_revisions=reviewed_revisions(store, saved.id, winner=newer, winner_created=True),
    ), replacement=Replacement(newer, created=True, activate=True),
    )
    assert first_recorded_at(store.get(newer.id)) == NOW - timedelta(days=60)

    before = store.database.observe_record(newer.id)
    assert '_sac_first_recorded' not in before.record.metadata
    revert_correction(store, first["correction_id"], now=NOW + timedelta(minutes=2))
    assert store.get(old.id).is_current
    after = store.database.observe_record(newer.id)
    assert first_recorded_at(after.record) == NOW - timedelta(days=10)
    assert before.memory_revision != after.memory_revision


@pytest.mark.parametrize(("admin_age", "forget"), [(30, False), (90, True)])
def test_a_later_merge_recomputes_its_date_only_while_it_holds_every_target(store, admin_age, forget) -> None:
    from daecore.memory.correction import first_recorded_at

    old = _remember(store, "Port 3001 serves the API.", now=NOW - timedelta(days=60))
    saved = _remember(store, "Port 3002 serves the API.", now=NOW - timedelta(days=10))
    admin = _remember(store, "Port 3003 serves the admin API.", now=NOW - timedelta(days=admin_age))
    first = supersede_record(store, old.id, CorrectionRequest(
        reason="The API moved.", now=NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=saved),
    ), replacement=Replacement(saved),
    )
    merged = _hidden_winner(store, "Ports 3002 and 3003 serve the APIs.", saved.id)
    merge_records(store, [saved.id, admin.id], CorrectionRequest(
        reason="One port table.", now=NOW + timedelta(minutes=1),
        expected_revisions=reviewed_revisions(store, [saved.id, admin.id], winner=merged, winner_created=True),
    ), replacement=Replacement(merged, created=True, activate=True),
    )
    if forget:
        with store._locked():
            store.database.commit_erasure({admin.id: admin.incarnation_id})

    revert_correction(store, first["correction_id"], now=NOW + timedelta(minutes=2))
    # Holding every target, the merge recomputes its date without the reverted one.
    # A forgotten target's date cannot be read again, so the merge keeps its own.
    assert first_recorded_at(store.get(merged.id)) == NOW - timedelta(days=admin_age)


def test_unrelated_undo_keeps_the_last_established_date_after_an_intermediate_memory_is_forgotten(store):
    from daecore.memory.correction import first_recorded_at

    def replace(target, winner, minute):
        return supersede_record(store, target.id, CorrectionRequest(
            reason='The rule changed.', now=NOW + timedelta(minutes=minute),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner)),
            replacement=Replacement(winner))['correction_id']

    old, middle, later, last, separate, alternate = [
        _remember(store, text, now=NOW - timedelta(days=age)) for text, age in
        [('Old rule.', 60), ('Middle rule.', 30), ('Later rule.', 20), ('Last rule.', 10),
         ('Separate policy.', 4), ('Alternate policy.', 3)]]
    first = replace(old, middle, 0)
    replace(middle, later, 1)
    replace(later, last, 2)
    unrelated = replace(separate, alternate, 3)
    assert first_recorded_at(store.get(last.id)) == old.created_at
    revert_correction(store, first, now=NOW + timedelta(minutes=4))
    assert first_recorded_at(store.get(last.id)) == middle.created_at
    with store._locked():
        store.database.commit_erasure({middle.id: middle.incarnation_id})
    assert first_recorded_at(store.get(last.id)) == middle.created_at
    before = store.database.observe_record(last.id)
    revert_correction(store, unrelated, now=NOW + timedelta(minutes=6))
    after = store.database.observe_record(last.id)
    assert first_recorded_at(after.record) == middle.created_at
    assert after.memory_revision == before.memory_revision


def test_merge_is_all_or_nothing_and_revert_restores_every_target(store) -> None:
    first = _remember(store, "First fragment.")
    second = _remember(store, "Second fragment.")
    winner = _hidden_winner(store, "Consolidated fact.", first.id)

    result = merge_records(
        store,
        [first.id, second.id],
        CorrectionRequest(
            reason="Consolidate duplicates.", now=NOW,
            expected_revisions=reviewed_revisions(store, [first.id, second.id], winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    assert not store.get(first.id).is_current
    assert not store.get(second.id).is_current
    merged = store.get(winner.id)
    assert merged.is_current
    assert store.database.replaced_memories(merged.id) == tuple(sorted([first.id, second.id]))
    assert not {'_sac_merges', '_sac_correction'} & merged.metadata.keys()

    revert_correction(store, result["correction_id"], now=NOW + timedelta(minutes=1))

    assert store.get(first.id).is_current
    assert store.get(second.id).is_current
    assert store.get(winner.id) is None


def test_merge_event_references_grow_linearly_and_whole_group_remains_reversible(store):
    targets = [_remember(store, f'Fragment number {index}.') for index in range(32)]
    target_ids = [target.id for target in targets]
    winner = _hidden_winner(store, 'One consolidated fact.', targets[0].id)
    result = merge_records(store, target_ids, CorrectionRequest(
        reason='Consolidate duplicate fragments.', now=NOW,
        expected_revisions=reviewed_revisions(store, target_ids, winner=winner, winner_created=True),
    ), replacement=Replacement(winner, created=True, activate=True),
    )
    events = store.database.correction_events(result['correction_id'])
    event_ids = [event.event_id for event in events]
    conn = store.database._connection()
    references = conn.execute(
        'SELECT COUNT(*) FROM durable_reference_index WHERE owner_kind = ? AND owner_id IN ('
        + ','.join('?' for _ in event_ids) + ')', ('event', *event_ids),
    ).fetchone()[0]
    assert len(events) == len(targets)
    assert references == 0
    names = conn.execute("SELECT owner,target_id,target_incarnation_id FROM durable_reference_index"
                         " WHERE owner_kind='operation' AND owner_id=(SELECT CAST(operation_key AS TEXT)"
                         " FROM correction_operations WHERE public_id=?)", (result['correction_id'],))
    expected = {('structure', identity, '') for identity in [*target_ids, winner.id]}
    expected.add(('succession', winner.id, winner.incarnation_id))
    assert {tuple(row) for row in names} == expected
    assert store.get(winner.id).linked_memory_ids == sorted(target_ids)
    assert 'linked_memory_ids' not in store.get(winner.id).to_dict()
    from daecore.memory.evidence_inspection import inspect_evidence
    assert inspect_evidence(winner.id, store=store)['record']['linked_memory_ids'] == sorted(target_ids)
    assert store.database.replaced_memories(winner.id) == tuple(sorted(target_ids))

    reverted = revert_correction(store, result['correction_id'], now=NOW + timedelta(minutes=1))
    assert set(reverted['target_ids']) == set(target_ids)
    assert all(store.get(target.id).is_current and store.get(target.id).content == target.content
               for target in targets)
    assert store.get(winner.id) is None


@pytest.mark.parametrize('held_index', [0, 1])
def test_revert_does_not_partially_restore_a_merge_with_a_held_target(store, held_index):
    from daecore.memory.canonical.record_holds import (
        PayloadFailure,
        create_hold,
        payload_sha256,
        release_hold,
    )
    from daecore.memory.reference import resolve_correction_reference

    targets = [_remember(store, text) for text in ('The first fragment.', 'The second fragment.')]
    winner = _hidden_winner(store, 'Consolidated fact.', targets[0].id)
    correction_id = merge_records(
        store, [record.id for record in targets], CorrectionRequest(
            reason='Consolidate duplicates.', now=NOW,
            expected_revisions=reviewed_revisions(store, [record.id for record in targets], winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )['correction_id']
    held = targets[held_index]
    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (held.id,)).fetchone()[0]
    create_hold(conn, record_id=held.id, raw_payload=raw,
                failure=PayloadFailure('payload_schema_invalid', held.schema_version),
                current_runtime_identity='correction-revert-test')
    conn.commit()
    assert store.get(winner.id).linked_memory_ids == [targets[1 - held_index].id]
    # The visible participant still names this operation. Undo must retain
    # all of its targets and refuse rather than restoring only that participant.
    assert resolve_correction_reference(store, correction_id[:21], operation='revert') == correction_id
    before = [tuple(row) for row in conn.execute('SELECT id, payload FROM records ORDER BY id')], len(store.database.list_events())
    with pytest.raises(CorrectionError, match='no longer owns every target'):
        revert_correction(store, correction_id, now=NOW + timedelta(seconds=1))
    after = [tuple(row) for row in conn.execute('SELECT id, payload FROM records ORDER BY id')], len(store.database.list_events())
    assert after == before
    release_hold(conn, record_id=held.id, raw_hash=payload_sha256(raw), current_runtime_identity='correction-revert-test')
    conn.commit()
    revert_correction(store, correction_id)
    assert all(store.get(record.id).is_current for record in targets)
    assert store.get(winner.id) is None


@pytest.mark.parametrize(
    "targets",
    [[], ["missing"], ["same", "same"]],
)
def test_merge_requires_two_distinct_targets(store, targets) -> None:
    winner = _remember(store, "Winner.")
    with pytest.raises(CorrectionError, match="at least 2 distinct"):
        merge_records(store, targets, CorrectionRequest(
            reason="Bad merge.", now=NOW,
            expected_revisions=reviewed_revisions(store, targets, winner=winner),
        ), replacement=Replacement(winner),
        )


def test_merge_refusal_leaves_every_valid_target_current(store) -> None:
    first = _remember(store, "First valid target.")
    winner = _remember(store, "Winner target.")

    with pytest.raises(CorrectionError, match="not found"):
        merge_records(
            store,
            [first.id, mem_ref("missing")],
            CorrectionRequest(
                expected_revisions=reviewed_revisions(store, [first.id, winner.id]),
                reason="Must refuse together.", now=NOW,
            ), replacement=Replacement(winner),
        )

    assert store.get(first.id).is_current


def test_imported_memory_can_be_annotated_but_not_superseded(store) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources

    grant_install_sources([SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=Path('/agent/memories'),
        segment_key='',
        files=(),
    )])
    imported = make_record(
        "Imported host note.",
        origin=Origin.IMPORTED,
        origin_subtype="codex",
        created_at=NOW,
        updated_at=NOW,
        metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']},
    )
    set_exact_record_state(store, [imported])

    annotation = annotate_record(
        store,
        imported.id,
        content="Used during verification.",
        now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, imported.id),
    )

    assert annotation["target_id"] == imported.id
    assert active_annotations(store.get(imported.id))[-1]["content"] == (
        "Used during verification."
    )
    with pytest.raises(CorrectionError, match="read from its source document"):
        supersede_record(store, imported.id, CorrectionRequest(
            reason="Cannot own this.", now=NOW, expected_revisions=reviewed_revisions(store, imported.id),
        ),
        )


def test_annotation_preserves_the_memory_and_its_lifecycle(store) -> None:
    target = _remember(store, "Keep this fact.")
    before = store.get(target.id)
    events_before = len(store.list_events())

    annotate_record(
        store,
        target.id,
        content="Checked against the implementation.",
        author=MemoryAuthor(client="codex"),
        now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, target.id),
    )
    after = store.get(target.id)

    assert after.is_current == before.is_current
    assert after.invalid_at is None
    assert after.content == before.content
    assert after.updated_at == before.updated_at
    assert after.dormant_at == before.dormant_at
    assert after.dormancy_basis_event_id == before.dormancy_basis_event_id
    # The note republishes the memory: still exactly one pending publication.
    assert [(item.record_id, item.op, item.attempts) for item in store.database.pending_projection()] == [
        (target.id, 'upsert', 0),
    ]
    summary = active_annotations(after)[-1]
    assert summary["content"] == "Checked against the implementation."
    assert "class" not in summary
    assert summary["note_id"].startswith("note_")
    assert len(store.list_events()) == events_before, 'no event records a note'

    # Public readers return an isolated copy; mutating it cannot alter storage.
    summary['content'] = 'caller mutation'
    stored = active_annotations(store.get(target.id))[-1]
    assert stored['content'] == 'Checked against the implementation.'


def test_annotation_refuses_oversized_content_without_partial_storage(store) -> None:
    target = _remember(store, "Bounded annotation target.")
    before_events = list(store.list_events())

    with pytest.raises(CorrectionError, match='exceeds 512 characters'):
        annotate_record(
            store,
            target.id,
            content=('x' * 511) + ' ' + 'tail',
            now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        )

    assert active_annotations(store.get(target.id)) == []
    assert store.list_events() == before_events


def test_correction_commit_failure_persists_neither_record_nor_event(store, monkeypatch) -> None:
    target = _remember(store, "Atomic failure target.")
    events_before = list(store.list_events())

    def _fail(*_args, **_kwargs):
        raise OSError("injected commit failure")

    monkeypatch.setattr(store.database, "commit_operation", _fail)
    with pytest.raises(OSError, match="injected commit failure"):
        supersede_record(store, target.id, CorrectionRequest(
            reason="Should not land.", now=NOW, expected_revisions=reviewed_revisions(store, target.id),
        ),
        )

    assert store.get(target.id).is_current
    assert store.list_events() == events_before


@pytest.mark.parametrize('state', ['missing', 'retired'])
def test_pending_winner_refuses_a_target_that_cannot_own_the_correction(store, state):
    from daecore.memory.correction import CorrectionTargetChangedError

    target_id = mem_ref('missing-correction-target')
    if state == 'retired':
        target = _remember(store, 'A target already retired by another correction.')
        target_id = target.id
        supersede_record(store, target_id, CorrectionRequest(
            reason='retired before staging', now=NOW,
            expected_revisions=reviewed_revisions(store, target_id),
        ),
        )
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], len(store.list_events())

    with pytest.raises(CorrectionTargetChangedError) as refused:
        _hidden_winner(store, 'An orphan replacement must not be minted.', target_id)
    assert refused.value.code == {'missing': 'not_found', 'retired': 'target_retired'}[state]

    assert ([record.to_dict() for record in store.list_records(include_inactive=True)],
            len(store.list_events())) == before


def test_pending_winner_stays_out_of_sql_selection(store):
    from daecore.memory.policy import canonical_selection_sql

    target = _remember(store, 'The currently visible decision.')
    winner = _hidden_winner(store, 'The replacement awaiting activation.', target.id)

    def selected(current):
        predicate, params = canonical_selection_sql({}, current=current)
        with store.database.query_snapshot() as reader:
            return {row['id'] for row in reader._connection().execute(
                f'SELECT r.id FROM record_queries r WHERE {predicate}', params,
            )}

    assert selected(False) == selected(True) == {target.id}
    revision = store.database.query_revision()

    supersede_record(store, target.id, CorrectionRequest(
        reason='activate the prepared correction', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner),
    ), replacement=Replacement(winner, activate=True),
    )

    assert selected(False) == {target.id, winner.id}
    assert selected(True) == {winner.id}
    assert store.get(winner.id).pending_winner_for is None
    assert store.database.query_revision() > revision


@pytest.mark.parametrize('operation', ['supersede', 'merge'])
@pytest.mark.parametrize('state', ['missing', 'retired', 'foreign_pending', 'recreated'])
def test_correction_refuses_an_unusable_replacement_without_retiring_targets(store, operation, state):
    targets = [_remember(store, 'First retained target.'), _remember(store, 'Second retained target.')]
    if state == 'missing':
        # The prepared object can outlive the row if erasure wins the race.
        winner = make_record('A replacement that no longer exists.')
    elif state == 'foreign_pending':
        owner = _remember(store, 'A different correction target.')
        winner = _hidden_winner(store, 'A different correction replacement.', owner.id)
    else:
        winner = _remember(store, 'A previously prepared replacement.')
        if state == 'retired':
            supersede_record(store, winner.id, CorrectionRequest(
                reason='retired before activation', now=NOW,
                expected_revisions=reviewed_revisions(store, winner.id),
            ),
            )
        else:
            recreated = store.get(winner.id)
            recreated.incarnation_id = 'e' * 64
            set_exact_record_state(store, [recreated])
    before = {record.id: record.to_dict() for record in store.list_records(include_inactive=True)}, len(store.list_events())

    with pytest.raises(CorrectionError, match='replacement'):
        if operation == 'supersede':
            supersede_record(store, targets[0].id, CorrectionRequest(
                reason='replace', now=NOW,
                expected_revisions=reviewed_revisions(store, targets[0].id, winner=winner),
            ), replacement=Replacement(winner, activate=True),
            )
        else:
            merge_records(store, [record.id for record in targets], CorrectionRequest(
                reason='merge', now=NOW,
                expected_revisions=reviewed_revisions(store, [record.id for record in targets], winner=winner),
            ), replacement=Replacement(winner, activate=True),
            )

    assert ({record.id: record.to_dict() for record in store.list_records(include_inactive=True)},
            len(store.list_events())) == before


@pytest.mark.parametrize(('operation', 'count', 'new_content'), [
    ('retire', 1, 'The cache holds 512 entries.'),
    ('replace', 1, None),
    ('replace', 2, 'The cache holds 512 entries.'),
    ('merge', 1, 'The cache holds 512 entries.'),
    ('merge', 2, None),
], ids=['retire-with-text', 'replace-without-text', 'replace-two', 'merge-one', 'merge-without-text'])
def test_the_shared_correction_refuses_what_its_operation_does_not_allow(store, operation, count, new_content):
    """Every caller gets each operation's rules, not only the callers that check them first."""
    from daecore.memory.correction_request import (
        CorrectionRefused,
        CorrectionRequest,
        apply_correction,
    )

    targets = [_remember(store, f'The cache holds {256 * (number + 1)} items.') for number in range(count)]
    references = [target.id for target in targets]

    with pytest.raises(CorrectionRefused) as refused:
        apply_correction(
            store, operation, references,
            CorrectionRequest(
                reason='the cache size changed', carry_citations=True, author=MemoryAuthor(producer_id='test'),
                expected_revisions={reference: store.observe(reference).memory_revision for reference in references},
                corpus_resolver_for=lambda _inputs: (lambda _reference: None),
                judge_documents=lambda documents: [None] * len(documents),
            ),
            new_content=new_content,
        )

    assert refused.value.code == 'invalid_request'
    assert all(store.get(reference).is_current for reference in references)


def test_each_write_gets_a_corpus_resolver_built_for_it():
    """A resolver holds one write's snapshot of its sources, so a second write must never reuse it."""
    from daecore.memory.correction_request import CorrectionRequest

    built = []

    def resolver_for(citations):
        built.append(citations)
        return object()

    request = CorrectionRequest(reason='r', expected_revisions={}, citations=('body',),
                                corpus_resolver_for=resolver_for)

    assert request.corpus_resolver() is not request.corpus_resolver()
    assert built == [('body',), ('body',)]
    assert CorrectionRequest(reason='r', expected_revisions={}).corpus_resolver() is None
