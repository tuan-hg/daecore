"""What the stored rows of corrections, readoptions and undos hold, prove and refuse, and what the derivation
reads from them."""
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.correction_erasure import erase
from daecore.memory.canonical.correction_row_data import RouteEvidence
from daecore.memory.canonical.correction_rows import (
    Position,
    read_history,
    read_operation,
    write_abandonment,
    write_cancellation,
    write_operation,
    write_undo,
)
from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.records.authorship import UNATTRIBUTED
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.derivation import OPEN, compare, derive
from daecore.memory.records.correction_history.operations import Absent, Operation, Participant
from daecore.memory.records.correction_history.recording import (
    prepare_correction,
    prepare_readoption,
)
from daecore.memory.records.correction_history.snapshots import (
    retirement_snapshot,
    retirement_state,
    winner_snapshot,
)
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time
from tests._helpers.evidence_ids import corr_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.stored_corrections import admit_operation, copied_history, tables, timeline

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 15, tzinfo=UTC)
_CORRECTION_ENTRIES = ('superseded', 'canceled_correction', 'correction_reverted', 'readopted')


def test_retirement_columns_supply_the_memory_document_and_bind_the_exact_closing_operation(store):
    target, winner = [store.remember(text, now=NOW).record for text in ('The earlier rule.', 'The later rule.')]
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='The rule changed.', now=NOW, expected_revisions=reviewed_revisions(store, target.id, winner=winner)),
        replacement=Replacement(winner))
    conn = store.database._connection()

    def stored():
        return conn.execute('SELECT r.payload, r.document, r.route_state, r.route_incarnation_id, op.public_id'
                            ' FROM records r LEFT JOIN correction_operations op ON op.operation_key=r.closing_operation_key'
                            ' WHERE r.id=?', (target.id,)).fetchone()

    row = stored()
    assert {'invalid_at', 'closed_by', 'superseded_by', 'succession'}.isdisjoint(json.loads(row['payload']))
    assert (row['public_id'], row['route_state'], row['route_incarnation_id']) == (
        correction['correction_id'], 'successor', winner.incarnation_id)
    assert json.loads(row['document']) == store.get(target.id).to_dict()
    revert_correction(store, correction['correction_id'], now=NOW)
    row = stored()
    assert (row['public_id'], row['route_state'], row['route_incarnation_id']) == (None, None, None)
    assert store.get(target.id).is_current


def _copied(store) -> sqlite3.Connection:
    """A copy of the store's decisions and timeline, for a test to change."""
    return copied_history(store)[1]


def _sealed_undos(store, monkeypatch) -> list:
    """The decision each later undo seals, in order."""
    decisions = []
    commit_cancellation = store.database.commit_cancellation

    def cancellation(prepare, admit, complete):
        captured = []

        def capture():
            captured.append(prepare())
            return captured[-1]

        result = commit_cancellation(capture, admit, complete)
        decisions.append(captured[-1][0])
        return result

    monkeypatch.setattr(store.database, 'commit_cancellation', cancellation)
    return decisions

def _correct(store, target, winner=None, *, created=False, citations=(), at=NOW):
    replacement = (None if winner is None else Replacement(winner, created=True, activate=True) if created
                   else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at, citations=citations,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)


@pytest.mark.parametrize('disposition', list(WinnerDisposition))
def test_an_undo_is_stored_after_its_correction_and_applies_only_once(store, monkeypatch, disposition):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = None
    if disposition is WinnerDisposition.CREATED:
        winner = store.remember('The new policy.', _pending_winner_for=target.id, now=NOW).record
    elif disposition is WinnerDisposition.REUSED_CURRENT:
        winner = store.remember('The current policy.', now=NOW).record
    elif disposition is WinnerDisposition.REOPENED_RETIRED:
        # The earlier policy was replaced; correcting its replacement now reopens it.
        winner, target = target, store.remember('The policy that replaced it.', now=NOW).record
    decisions = _sealed_undos(store, monkeypatch)
    if disposition is WinnerDisposition.REOPENED_RETIRED:
        _correct(store, winner, target)
    correction = _correct(store, target, winner, created=disposition is WinnerDisposition.CREATED,
                          at=NOW + timedelta(seconds=1))['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    conn = _copied(store)
    stored = read_operation(conn, correction)
    # The undo sits after the correction in the one append order, at the time it was decided.
    assert stored.cancellation.position.rowid > stored.position.rowid
    assert stored.cancellation.decided_at == NOW + timedelta(seconds=2)
    # Applying the same undo again with nothing appended, as a settled recovery does, applies nothing new.
    assert write_undo(conn, decisions[-1], ()) is None
    assert read_operation(conn, correction) == stored
    # An undo of the same correction sealed by another decision conflicts with it instead.
    with pytest.raises(ValueError, match='another decision'):
        write_undo(conn, replace(decisions[-1], original_at=format_time(NOW)), ())


def test_the_undo_of_a_merge_owns_the_entry_that_took_back_the_citation_the_merge_added(store):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('Use port 3003.', now=NOW).record
    ids = [target.id for target in targets]
    correction = merge_records(store, ids, CorrectionRequest(
        reason='One port for both.', now=NOW, citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    undo = read_operation(store.database._connection(), correction).cancellation
    # The undo took back the citation the merge added, with an entry of its own that it owns.
    (compensating,) = undo.compensating_ids
    assert next(event for event in store.list_events()
                if event.event_id == compensating).event_type is MemoryEventType.CITATIONS_CHANGED


def test_a_readoption_s_rows_prove_the_whole_path_it_reviewed(store):
    earlier, middle, last = (store.remember(body, now=NOW).record
                             for body in ('The earlier policy.', 'The middle policy.', 'The last policy.'))
    _correct(store, earlier, middle)
    _correct(store, middle, last)
    _correct(store, last)
    review = review_retirement(store.database, earlier.id)
    result = store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                            now=NOW + timedelta(days=1))
    conn = _copied(store)
    adoption = read_operation(conn, result.adoption_event_id).assessment.operation
    assert (adoption.kind, adoption.recorded_on) == ('readopt', earlier.id)
    assert [part.known_id for part in adoption.path] == [item.record.id for item in review.path]
    # The rows prove the whole reviewed path: a member recorded as never retired makes no readoption.
    conn.execute("UPDATE correction_participants SET preimage = json_set(preimage, '$.invalid_at', json('null'),"
                 " '$.closed_by', json('null'), '$.superseded_by', json('null'), '$.succession', json('null'))"
                 " WHERE role = 'path' AND ordinal = 1")
    with pytest.raises(CorrectionHistoryError, match='previously retired record'):
        read_operation(conn, result.adoption_event_id)


def test_rows_answer_without_the_correction_entries_they_produced(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _correct(store, target, winner)['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    conn = _copied(store)
    before = read_operation(conn, correction)
    expected = derive(read_history(conn)).expected
    # The entries are what the rows produce: stripping everything they and the entries the decision owns record
    # about it leaves every answer the rows give unchanged.
    # The correction owns the assertion it made on the replacement.
    assert conn.execute('SELECT COUNT(*) FROM correction_effects').fetchone()[0] == 1
    conn.execute(f"UPDATE events SET payload = json_set(payload, '$.metadata', json('{{}}'), '$.reason', NULL)"
                 f" WHERE event_type IN ({','.join('?' * len(_CORRECTION_ENTRIES))})"
                 ' OR event_id IN (SELECT effect_id FROM correction_effects)', _CORRECTION_ENTRIES)
    assert read_operation(conn, correction) == before
    assert derive(read_history(conn)).expected == expected


def test_a_reopening_opens_the_instance_its_rows_name_not_the_one_its_entry_names(store):
    earlier = store.remember('The earlier policy.', now=NOW).record
    later = store.remember('The policy that replaced it.', now=NOW).record
    _correct(store, earlier, later)
    # Correcting the replacement reopens the earlier policy, with an entry the correction owns on it.
    reopened = _correct(store, later, earlier, at=NOW + timedelta(seconds=1))['correction_id']
    effect, = store.database.correction_history(reopened).operation().ownership.owned_event_ids
    conn = _copied(store)
    altered = conn.execute(
        "UPDATE events SET payload = json_set(payload, '$.metadata.reopened_incarnation_id', ?)"
        " WHERE event_id=?", ('f' * 64, effect)).rowcount
    assert altered == 1
    # That entry only marks where the reopening happened; the instance is the one the decision's rows name.
    derived = derive(read_history(conn))
    assert derived.expected[earlier.id].instance == store.get(earlier.id).incarnation_id
    assert compare(derived, {record.id: record for record in store.list_records(include_inactive=True)}) == set()


def _later_entries(conn, at) -> None:
    """Record a later time on every correction entry, leaving each where it sits in the append order."""
    conn.execute(f"UPDATE events SET created_at = ? WHERE event_type IN ({','.join('?' * len(_CORRECTION_ENTRIES))})",
                 (format_time(at), *_CORRECTION_ENTRIES))


def test_a_retirement_takes_the_time_of_its_decision_not_of_its_entry(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _correct(store, target, winner)['correction_id']
    conn = _copied(store)
    expected = derive(read_history(conn)).expected
    # Where an entry sits in the one append order is all a step takes from it.
    _later_entries(conn, NOW + timedelta(days=9))
    assert derive(read_history(conn)).expected == expected
    # The stored decision time is when the target was retired.
    decided = NOW + timedelta(days=1)
    conn.execute('UPDATE correction_operations SET decision_at = ?', (format_time(decided),))
    derived = derive(read_history(conn))
    assert derived.closings[correction] == ((target.id, decided),) and not derived.faults
    assert derived.expected[target.id].state.invalid_at == format_time(decided)


def _merge(store, count=3, *, label='merge', prepared=False):
    """``count`` claims replaced by one claim that stays current (a merge for more than one), as prepared."""
    targets = [store.remember(f'Use port {3000 + number} ({label}).', now=NOW).record for number in range(count)]
    winner = store.remember(f'Use port 3010 ({label}).', now=NOW).record
    recording = prepare_correction(
        correction_id=corr_ref(label), mode='merge' if count > 1 else 'replace', reason='One port for all.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id for target in targets],
        snapshots={target.id: retirement_snapshot(target) for target in targets}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.REUSED_CURRENT,
        winner_before=winner_snapshot(winner), incoming_before=None, assertions=[], citation_effects=[],
    )
    return targets, winner, recording if prepared else recording.operation


def _described(store, count=1):
    """``_merge``'s decision, and a way to open an empty copy of the tables whose timeline holds its entries."""
    targets, winner, recording = _merge(store, count, prepared=True)
    return targets, winner, recording.operation, lambda: timeline(tables(), recording.entries)


@pytest.mark.parametrize(('basis', 'complete'), [('recorded', True), ('forgotten', False)])
def test_only_a_route_forgetting_recorded_leaves_a_correction_incomplete(store, basis, complete):
    targets, winner, operation, opened = _described(store)
    conn = opened()
    route = SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
    admit_operation(conn, operation, description='kept', position=Position(1),
                    route_evidence={0: RouteEvidence(basis, route)})
    stored = read_operation(conn, operation.public_id)
    assert stored.assessment.complete is complete and stored.route_evidence == {0: RouteEvidence(basis, route)}


@pytest.mark.parametrize('forgotten', [0, 1])
def test_forgetting_a_target_keeps_the_decision_and_the_target_s_place(store, forgotten):
    targets, winner, operation = _merge(store)
    conn = tables()
    write_operation(conn, operation, position=Position(1))
    # The first target's timeline held the entry describing the merge; the rows keep the description either way.
    erase(conn, {targets[forgotten].id}, {(targets[forgotten].id, targets[forgotten].incarnation_id)})
    stored = read_operation(conn, operation.public_id).assessment
    kept = stored.operation
    assert (kept.reason, kept.at, kept.attribution, stored.description) == (
        operation.reason, operation.at, operation.attribution, 'kept')
    assert kept.participants[forgotten].memory_id is Absent.ERASED and kept.forgotten_targets == 1
    assert [part.known_id for part in kept.targets if part.known_id] == [
        target.id for place, target in enumerate(targets) if place != forgotten]
    assert kept.recorded_on == (None if forgotten == 0 else targets[0].id) and not stored.complete


@pytest.mark.parametrize('forgotten', [None, 1])
def test_writing_a_new_operation_requires_its_whole_target_inventory(store, forgotten):
    _targets, _winner, operation = _merge(store, count=1)
    conn = tables()
    with pytest.raises(ValueError, match='account for all its targets'):
        write_operation(conn, replace(operation, forgotten_targets=forgotten), position=Position(1))
    assert read_operation(conn, operation.public_id) is None


def test_a_participant_and_its_captured_state_must_name_one_instance(store):
    targets, winner, operation = _merge(store, count=1)
    other = replace(operation.participants[0], incarnation_id='f' * 64)
    with pytest.raises(CorrectionHistoryError, match='different instances'):
        write_operation(tables(), replace(operation, participants=(other, *operation.participants[1:])),
                        position=Position(1))


def test_undo_entries_without_their_undo_do_not_read(store):
    targets, winner, operation = _merge(store, count=1)
    conn = tables()
    key = write_operation(conn, operation, position=Position(1))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution=UNATTRIBUTED.attribution,
                       position=Position(9), undo_entries={0: f'evt_{"1" * 64}', 1: f'evt_{"2" * 64}'})
    assert read_operation(conn, operation.public_id).assessment.canceled
    # Undo entries are only ever written with their undo, so without it they prove nothing either way.
    conn.execute('DELETE FROM correction_cancellations')
    with pytest.raises(CorrectionHistoryError, match='without their undo'):
        read_operation(conn, operation.public_id)


def test_an_undo_that_leaves_out_a_retained_target_does_not_read(store):
    targets, winner, operation = _merge(store, count=2)
    conn = tables()
    key = write_operation(conn, operation, position=Position(1))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution=UNATTRIBUTED.attribution,
                       position=Position(9), undo_entries={0: f'evt_{"1" * 64}', 2: f'evt_{"2" * 64}'})
    with pytest.raises(CorrectionHistoryError, match='retained target group exactly once'):
        read_operation(conn, operation.public_id)


@pytest.mark.parametrize(('statement', 'rule'), [
    ("INSERT INTO correction_operations(public_id, kind, description, inventory, attribution, disposition)"
     " VALUES (NULL, 'retire', 'kept', 'known', '{}', 'none')", 'public_id IS NOT NULL'),
    # A target may retain the writer. Only the original description carried incoming dependency evidence.
    ("INSERT INTO correction_operations(public_id, kind, description, inventory, attribution, disposition, incoming_before)"
     f" VALUES ('{corr_ref('erased')}', 'retire', 'erased', 'known', '{{}}', 'none', '[]')", "description = 'kept'"),
    ("INSERT INTO correction_operations(public_id, kind, description, inventory, attribution, disposition,"
     f" anchor_event_id) VALUES ('{corr_ref('unknown')}', 'retire', 'kept', 'unknown', '{{}}', 'none', 'evt_{'b' * 64}')",
     "description != 'kept' OR inventory = 'known'"),
    ("INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state, instance_state,"
     " preimage) VALUES (1, 0, 'target', 0, 'erased', 'erased', '{}')", "identity_state != 'erased'"),
    ("INSERT INTO correction_effects(effect_id, operation_key, cancellation_key, ordinal)"
     f" VALUES ('evt_{'a' * 64}', 1, 1, 0)", '(operation_key IS NULL) != (cancellation_key IS NULL)'),
    ("INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state, instance_state,"
     f" entry_id) VALUES (1, 0, 'target', 0, 'unknown', 'unknown', 'evt_{'c' * 64}'),"
     f" (2, 0, 'target', 0, 'unknown', 'unknown', 'evt_{'c' * 64}')", 'UNIQUE constraint failed'),
    ("INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state, instance_state,"
     " route_evidence) VALUES (1, 0, 'winner', 0, 'unknown', 'unknown', '{}')", "role = 'target' OR route_evidence IS NULL"),
    # A correction is named by a correction id, a readoption by its entry's id.
    ("INSERT INTO correction_operations(public_id, kind, description, inventory, attribution, disposition,"
     f" anchor_event_id) VALUES ('evt_{'d' * 64}', 'retire', 'kept', 'known', '{{}}', 'none', 'evt_{'e' * 64}')",
     "WHEN kind = 'readopt'"),
    ("INSERT INTO correction_operations(public_id, kind, description, inventory, attribution, disposition,"
     f" assertion) VALUES ('{corr_ref('readopt')}', 'readopt', 'kept', 'known', '{{}}', 'unknown', '{{}}')",
     "WHEN kind = 'readopt'"),
])
def test_the_tables_refuse_a_row_that_could_mean_two_things(statement, rule):
    with pytest.raises(sqlite3.IntegrityError, match=rule.replace('(', r'\(').replace(')', r'\)')):
        tables().execute(statement)


@pytest.mark.parametrize(('disposition', 'shape', 'rule'), [
    (WinnerDisposition.REUSED_CURRENT, 'none', 'incomplete or unknown prior-state snapshot'),
    (WinnerDisposition.REUSED_CURRENT, 'empty', 'incomplete or unknown prior-state snapshot'),
    (WinnerDisposition.REUSED_CURRENT, 'unknown instance', 'keeps its saved instance'),
    (WinnerDisposition.REOPENED_RETIRED, 'captured', 'disagrees with its prior state'),
    (WinnerDisposition.CREATED, 'captured', 'created winner cannot have a retained prior state'),
    (WinnerDisposition.REUSED_CURRENT, 'merge of one', 'mode disagrees with its target count'),
    (WinnerDisposition.REUSED_CURRENT, 'incoming evidence', 'only a reopening compares references'),
    (WinnerDisposition.REUSED_CURRENT, 'retirement', 'disagrees with the correction mode'),
])
def test_a_described_correction_keeps_what_its_description_established(store, disposition, shape, rule):
    _targets, winner, operation, opened = _described(store, count=1)
    captured = winner_snapshot(winner)
    winner_slot = {
        'none': replace(operation.winner, preimage=None),
        'empty': replace(operation.winner, preimage={}),
        'unknown instance': replace(operation.winner, incarnation_id=Absent.UNKNOWN,
                                    preimage={**captured, 'incarnation_id': None}),
    }.get(shape, operation.winner)
    shaped = replace(operation, disposition=disposition,
                     participants=(operation.targets[0],) if shape == 'retirement' else (operation.targets[0], winner_slot),
                     kind={'merge of one': 'merge', 'retirement': 'retire'}.get(shape, operation.kind),
                     incoming_before=[] if disposition is WinnerDisposition.REOPENED_RETIRED
                     or shape == 'incoming evidence' else None)
    with pytest.raises(CorrectionHistoryError, match=rule):
        admit_operation(opened(), shaped, description='kept', position=Position(1))


@pytest.mark.parametrize(('shape', 'rule'), [
    ('memory twice', 'names one memory in two places'),
    ('target without its entry', 'keeps the entry that retired it'),
    ('replacement unnamed', 'has no winner or erasure fact'),
    ('a path member', 'not a reviewed path'),
    ('a staged member', 'only abandonment holds'),
])
def test_an_operation_refuses_a_shape_its_history_could_not_have_held(store, shape, rule):
    _targets, _winner, operation, opened = _described(store, count=2)
    first, second, replacement = operation.participants
    participants = {
        'memory twice': (first, replace(second, memory_id=first.memory_id, incarnation_id=first.incarnation_id,
                                        preimage=first.preimage), replacement),
        'target without its entry': (first, replace(second, event_id=None), replacement),
        'replacement unnamed': (first, second, replace(replacement, memory_id=Absent.UNKNOWN,
                                                       incarnation_id=Absent.UNKNOWN, preimage=None)),
        'a path member': (first, replace(second, role='path', event_id=None), replacement),
        'a staged member': (first, replace(second, role='staged'), replacement),
    }[shape]
    with pytest.raises(CorrectionHistoryError, match=rule):
        admit_operation(opened(), replace(operation, participants=participants), description='kept',
                        position=Position(1))


def test_a_gap_in_the_stored_participant_order_is_refused(store):
    _, _, operation, opened = _described(store)
    conn = opened()
    key = write_operation(conn, operation, position=Position(1))
    conn.execute("UPDATE correction_participants SET ordinal=ordinal+1 WHERE operation_key=? AND role='winner'", (key,))
    with pytest.raises(CorrectionHistoryError, match='consecutive from the first'):
        read_operation(conn, operation.public_id)


def test_an_undo_accounts_for_the_entry_on_a_reused_replacement(store):
    _targets, _winner, operation = _merge(store, count=1)
    conn = tables()
    key = write_operation(conn, operation, position=Position(1))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution={}, position=Position(9),
                       undo_entries={0: f'evt_{"7" * 64}'})
    with pytest.raises(CorrectionHistoryError, match='retained winner'):
        read_operation(conn, operation.public_id)


def test_an_erased_description_keeps_the_decision_without_its_unestablished_facts(store):
    targets, winner, described, opened = _described(store, count=2)
    # Without its description, the decision's author, inventory and captured replacement are unknown.
    erased = replace(described, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                     forgotten_targets=None, incoming_before=None,
                     participants=(*described.targets, replace(described.winner, preimage=None)))
    conn = opened()
    admit_operation(conn, erased, description='erased', position=None)
    stored = read_operation(conn, erased.public_id).assessment
    assert stored.operation == erased and stored.description is Absent.ERASED and not stored.complete
    # Forgetting a target keeps its place, and how many were forgotten in all stays unknown, in a copy too.
    erase(conn, {targets[0].id}, {(targets[0].id, targets[0].incarnation_id)})
    forgotten = read_operation(conn, erased.public_id).assessment.operation
    assert forgotten.participants[0].memory_id is Absent.ERASED and forgotten.forgotten_targets is None
    copy = opened()
    admit_operation(copy, forgotten, description='erased', position=None)
    assert read_operation(copy, erased.public_id).assessment.operation == forgotten


def test_a_lost_description_can_leave_the_inventory_established(store):
    targets, winner, described, opened = _described(store, count=2)
    # A merge records its targets on the replacement it created, and that record counts a target forgetting removed:
    # the inventory outlives the entry that described the merge.
    erased = replace(described, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                     forgotten_targets=1, incoming_before=None,
                     participants=(described.targets[1], replace(described.winner, preimage=None)))
    conn = opened()
    admit_operation(conn, erased, description='erased', position=None)
    stored = read_operation(conn, erased.public_id).assessment
    assert stored.operation == erased and stored.description is Absent.ERASED and not stored.complete


def test_without_its_description_only_a_reopening_keeps_a_state_for_its_replacement(store):
    targets, winner, described, opened = _described(store)
    erased = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                     incoming_before=None, disposition=WinnerDisposition.REOPENED_RETIRED)

    def keeping(state):
        return replace(erased, participants=(erased.targets[0], replace(erased.winner, preimage=state)))

    # The state an undo restored a reopened replacement to is its retirement before the reopening, a route lost to
    # forgetting included.
    retired = {'superseded_by': None, 'invalid_at': format_time(NOW), 'closed_by': corr_ref('earlier'),
               'succession': TERMINAL_SUCCESSION.to_dict()}
    for state in (retired, {**retired, 'succession': UNAVAILABLE_SUCCESSION.to_dict()}):
        admit_operation(opened(), keeping(state), description='erased', position=None)
    for state, rule in ((retirement_state(winner), 'retired before the reopening'),
                        (winner_snapshot(winner), 'retired before the reopening'),
                        ({}, 'retired before the reopening'),
                        ({**retired, 'succession': SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
                          .to_dict()}, 'disagrees with its retirement')):
        with pytest.raises(CorrectionHistoryError, match=rule):
            admit_operation(opened(), keeping(state), description='erased', position=None)


def test_an_undone_reopening_with_an_erased_description_restores_the_prior_retirement(store):
    winner = store.remember('Retired policy.', now=NOW).record
    earlier = _correct(store, winner)['correction_id']
    conn = _copied(store)
    captured = {'invalid_at': format_time(NOW), 'closed_by': earlier, 'superseded_by': None,
                'succession': TERMINAL_SUCCESSION.to_dict()}
    # The describing target is gone. The winner still holds its reopening and undo entries.
    opened = MemoryEvent(record_id=winner.id, event_type=MemoryEventType.REAFFIRMED, created_at=NOW + timedelta(days=1))
    restored = MemoryEvent(record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED,
                           created_at=NOW + timedelta(days=2))
    timeline(conn, [opened, restored])
    reopening = Operation(public_id=corr_ref('reopening'), kind='replace', at=None, reason=None, attribution={},
                          assertion=None, recorded_on=None, disposition=WinnerDisposition.REOPENED_RETIRED,
                          participants=(Participant('winner', winner.id, winner.incarnation_id, captured, None),),
                          ownership=None, forgotten_targets=None, incoming_before=None)
    key = admit_operation(conn, reopening, description='erased', position=None, effects=(opened.event_id,))
    assert derive(read_history(conn)).expected[winner.id].state == OPEN
    rowid, = conn.execute('SELECT rowid FROM events WHERE event_id=?', (restored.event_id,)).fetchone()
    write_cancellation(conn, key, commitment=None, decided_at=restored.created_at, attribution={},
                       position=Position(rowid), undo_entries={0: restored.event_id})

    assessment = read_operation(conn, reopening.public_id).assessment
    assert assessment.canceled and assessment.description is Absent.ERASED
    assert assessment.operation.winner.preimage == captured
    derived = derive(read_history(conn))
    assert not derived.faults
    winner_after = derived.expected[winner.id]
    assert (winner_after.state.period, winner_after.state.succession, winner_after.instance) == (
        (earlier, format_time(NOW)), TERMINAL_SUCCESSION, winner.incarnation_id)


def test_undoing_a_reused_replacement_leaves_its_later_retirement(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    later = store.remember('The policy after that.', now=NOW).record
    correction = _correct(store, target, winner)['correction_id']
    closing = _correct(store, winner, later, at=NOW + timedelta(seconds=1))['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    # The target is current again; the replacement stays retired by the later correction.
    assert store.get(target.id).is_current
    retired = store.get(winner.id)
    assert (retired.closed_by, retired.superseded_by, retired.invalid_at) == (
        closing, later.id, NOW + timedelta(seconds=1))
    derived = derive(read_history(store.database._connection()))
    assert not derived.faults and derived.expected[target.id].state == OPEN
    assert derived.expected[winner.id].state.closed_by == closing


def test_a_route_recorded_for_an_unknown_replacement_instance_routes_the_closed_period(store):
    target = store.remember('An earlier claim.', now=NOW).record
    winner = store.remember('A later claim.', now=NOW).record
    prepared = prepare_correction(
        correction_id=corr_ref('replace'), mode='replace', reason='Replaced.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.REUSED_CURRENT,
        winner_before=winner_snapshot(winner), incoming_before=None, assertions=[], citation_effects=[],
    )
    # Older history recorded no description, and named the replacement without the saved instance; no current
    # writer records either.
    operation = prepared.operation
    older = replace(operation, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                    incoming_before=None, participants=(
                        operation.targets[0], replace(operation.winner, incarnation_id=Absent.UNKNOWN, preimage=None)))
    conn = timeline(tables(), prepared.entries)
    route = SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
    admit_operation(conn, older, description='unknown', position=Position(1),
                    route_evidence={0: RouteEvidence('recorded', route)})
    # The correction never recorded which saved instance replaced the target; the recorded route says, so the
    # derivation knows the closed period's route instead of leaving it unknown.
    closed = derive(read_history(conn)).expected[target.id].state
    assert (closed.succession, closed.route_known, closed.closed_by) == (route, True, older.public_id)


def test_an_undescribed_correction_keeps_the_reason_and_time_its_entries_recorded(store):
    targets, winner, described, opened = _described(store)
    # Older history recorded no description, but each retired target's own entry kept the reason and time.
    older = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                    incoming_before=None, participants=(described.targets[0], replace(described.winner, preimage=None)))
    conn = opened()
    admit_operation(conn, older, description='unknown', position=Position(1))
    stored = read_operation(conn, older.public_id).assessment
    assert (stored.operation.reason, stored.operation.at) == (described.reason, described.at)
    assert stored.operation == older and stored.description is Absent.UNKNOWN and not stored.complete
    # Only a description captured the replacement.
    with pytest.raises(CorrectionHistoryError, match='only a described correction captures'):
        admit_operation(opened(), replace(older, participants=(older.targets[0], described.winner)),
                        description='unknown', position=Position(1))


def test_an_operation_without_a_description_holds_the_effects_its_older_entries_show(store):
    targets, winner, described, opened = _described(store)
    older = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                    incoming_before=None, participants=(described.targets[0], replace(described.winner, preimage=None)))
    effect = f'evt_{"4" * 64}'
    conn = opened()
    admit_operation(conn, older, description='unknown', position=Position(1), effects=(effect,))
    # No description lists what it owns, but the rows still hold the entry it wrote on its replacement: the work
    # that came after the operation begins after that entry.
    stored = read_operation(conn, older.public_id)
    assert stored.effects == (effect,) and stored.assessment.operation.ownership is None


def test_a_decision_its_rows_do_not_prove_is_a_fault_under_its_own_id(store):
    _targets, _winner, sound = _merge(store, count=1, label='sound', prepared=True)
    conn = timeline(tables(), sound.entries)
    write_operation(conn, sound.operation, position=Position(1))
    _targets, _winner, unproved = _merge(store, count=2, label='unproved')
    key = write_operation(conn, unproved, position=Position(9))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution=UNATTRIBUTED.attribution,
                       position=Position(10), undo_entries={0: f'evt_{"3" * 64}'})
    _targets, _winner, unplaced = _merge(store, count=1, label='unplaced')
    write_operation(conn, unplaced, position=Position(11))
    history = read_history(conn)
    # One undo leaves out a retained target, and another decision's entries are not in the timeline, so each of
    # those decisions is a fault; the other still reads.
    assert history.faults == {unproved.public_id, unplaced.public_id}
    assert set(history.corrections) == {sound.operation.public_id}


def test_a_decision_holding_a_missing_or_unreadable_fact_is_a_fault_beside_a_sound_one(store):
    _targets, _winner, sound = _merge(store, count=1, label='sound', prepared=True)
    _targets, _winner, effect = _merge(store, count=1, label='effect', prepared=True)
    _targets, _winner, undone = _merge(store, count=1, label='undone', prepared=True)
    _targets, _winner, routed = _merge(store, count=1, label='routed', prepared=True)
    _targets, _winner, elsewhere = _merge(store, count=1, label='elsewhere', prepared=True)
    _targets, _winner, minimized = _merge(store, count=1, label='minimized', prepared=True)
    _targets, _winner, untimed = _merge(store, count=1, label='untimed', prepared=True)
    _targets, _winner, undated = _merge(store, count=1, label='undated', prepared=True)
    _targets, _winner, unwritten = _merge(store, count=1, label='unwritten', prepared=True)
    _targets, _winner, misanchored = _merge(store, count=1, label='misanchored', prepared=True)
    _targets, _winner, unanchored = _merge(store, count=1, label='unanchored', prepared=True)
    forgotten_targets, _winner, forgotten = _merge(store, count=2, label='forgotten', prepared=True)
    _targets, _winner, early = _merge(store, count=1, label='early', prepared=True)
    _targets, _winner, timely = _merge(store, count=1, label='timely', prepared=True)
    restored = MemoryEvent(record_id=undone.operation.targets[0].known_id,
                           event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW)
    undos = {prepared.operation.public_id: [
        MemoryEvent(record_id=part.known_id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW)
        for part in prepared.operation.participants] for prepared in (early, timely)}
    conn = timeline(tables(), [*sound.entries, *effect.entries, *undone.entries, restored, *routed.entries,
                                 *elsewhere.entries, *minimized.entries, *untimed.entries, *undated.entries,
                                 *unwritten.entries, *misanchored.entries, *early.entries, *timely.entries,
                                 *(entry for entries in undos.values() for entry in entries),
                                 *unanchored.entries, *forgotten.entries[1:]])
    write_operation(conn, sound.operation, position=Position(1))
    # A decision described by an entry that retired a memory of another decision.
    write_operation(conn, replace(misanchored.operation, ownership=replace(
        misanchored.operation.ownership, anchor_event_id=sound.entries[0].event_id)),
        position=Position(12))
    # A decision whose describing entry is gone though every target it retired is kept; and one whose describing
    # entry went when forgetting removed the target it was on.
    write_operation(conn, replace(unanchored.operation, ownership=replace(
        unanchored.operation.ownership, anchor_event_id=f'evt_{"8" * 64}')), position=Position(15))
    write_operation(conn, forgotten.operation, position=Position(16))
    erase(conn, {forgotten_targets[0].id}, {(forgotten_targets[0].id, forgotten_targets[0].incarnation_id)})
    # Undos decided before, and after, the time of the retirement entry each rewrote as canceled.
    for prepared, decided in ((early, NOW - timedelta(days=1)), (timely, NOW + timedelta(days=1))):
        key = write_operation(conn, prepared.operation, position=Position(13))
        write_cancellation(conn, key, commitment='c' * 64, decided_at=decided, attribution={}, position=Position(14),
                           undo_entries=dict(enumerate(entry.event_id for entry in undos[prepared.operation.public_id])))
        conn.execute("UPDATE events SET event_type = 'canceled_correction' WHERE event_id = ?",
                     (prepared.entries[0].event_id,))
    # A decision time that is not a time is no unknown time.
    key = write_operation(conn, untimed.operation, position=Position(8))
    conn.execute("UPDATE correction_operations SET decision_at = 'not a time' WHERE operation_key = ?", (key,))
    # Older history whose decision time is unknown, and whose entry records no readable time either.
    older = replace(undated.operation, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                    forgotten_targets=None, incoming_before=None,
                    participants=(undated.operation.targets[0], replace(undated.operation.winner, preimage=None)))
    admit_operation(conn, older, description='unknown', position=Position(9))
    conn.execute("UPDATE events SET created_at = 'not a time' WHERE event_id = ?", (undated.entries[0].event_id,))
    # A target whose entry, also the one said to describe the decision, retired another memory.
    target = replace(elsewhere.operation.targets[0], event_id=unwritten.entries[0].event_id)
    write_operation(conn, replace(elsewhere.operation, participants=(target, elsewhere.operation.winner),
                                  ownership=replace(elsewhere.operation.ownership, anchor_event_id=target.event_id)),
                    position=Position(6))
    # A retirement entry rewritten as canceled, for a correction no undo is stored for.
    write_operation(conn, minimized.operation, position=Position(7))
    conn.execute("UPDATE events SET event_type = 'canceled_correction' WHERE event_id = ?",
                 (minimized.entries[0].event_id,))
    # An effect the timeline does not hold.
    missing_effect = replace(effect.operation.ownership, owned_event_ids=(f'evt_{"5" * 64}',))
    write_operation(conn, replace(effect.operation, ownership=missing_effect), position=Position(2))
    # An undo whose entry on the reused replacement, which changes nothing there, the timeline does not hold.
    key = write_operation(conn, undone.operation, position=Position(3))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution={}, position=Position(4),
                       undo_entries={0: restored.event_id, 1: f'evt_{"6" * 64}'})
    # Route evidence of a kind no reader knows.
    described_at = conn.execute('SELECT rowid FROM events WHERE event_id = ?', (routed.entries[0].event_id,)).fetchone()[0]
    key = admit_operation(conn, routed.operation, description='kept', position=Position(described_at),
                          route_evidence={0: RouteEvidence('recorded', SuccessionEndpoint('unavailable'))})
    conn.execute("UPDATE correction_participants SET route_evidence = json_set(route_evidence, '$.basis', 'guessed')"
                 ' WHERE operation_key = ? AND route_evidence IS NOT NULL', (key,))
    # The sound decision's entry records a time that cannot be read, which its own decision time makes unneeded.
    conn.execute("UPDATE events SET created_at = 'not a time' WHERE event_id = ?", (sound.entries[0].event_id,))
    history = read_history(conn)
    assert history.faults == {effect.operation.public_id, undone.operation.public_id, routed.operation.public_id,
                              elsewhere.operation.public_id, minimized.operation.public_id,
                              untimed.operation.public_id, undated.operation.public_id,
                              misanchored.operation.public_id, early.operation.public_id,
                              unanchored.operation.public_id}
    assert set(history.corrections) == {sound.operation.public_id, timely.operation.public_id,
                                        forgotten.operation.public_id}


def test_a_readoption_whose_rows_hold_no_path_is_a_fault_beside_the_rest(store):
    earlier = store.remember('The earlier policy.', now=NOW).record
    correction = _correct(store, earlier)['correction_id']
    review = review_retirement(store.database, earlier.id)
    readoption = store.remember(
        earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
        now=NOW + timedelta(days=1)).adoption_event_id
    conn = _copied(store)
    conn.execute('DELETE FROM correction_participants WHERE operation_key = (SELECT operation_key'
                 ' FROM correction_operations WHERE public_id = ?)', (readoption,))
    history = read_history(conn)
    assert history.faults == {readoption} and set(history.corrections) == {correction}


@pytest.mark.parametrize('removed', [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_rebuild_reads_surviving_routes_after_forgetting_part_of_a_readoption(store, removed):
    records = [store.remember(text, now=NOW).record for text in ('Earlier rule.', 'Middle rule.', 'Last rule.')]
    for position, record in enumerate(records):
        winner = records[position + 1] if position + 1 < len(records) else None
        _correct(store, record, winner, at=NOW + timedelta(minutes=position))
    review = review_retirement(store.database, records[0].id)
    adoption = store.remember(
        records[0].content, readopt=ReadoptionIntent(review.token, 'Use the earlier rule.'),
        now=NOW + timedelta(minutes=3)).adoption_event_id
    # The decisions as they stood before the store forgot anything, to erase from here by the same rule.
    conn = _copied(store)
    erased = {records[n].id: records[n].incarnation_id for n in removed}
    before = [store.get(record.id) for record in records if record.id not in erased]
    with store._locked():
        store.database.commit_erasure(erased)
    routes = {}
    for prior in before:
        current = store.get(prior.id)
        if current.succession != prior.succession:
            slot = conn.execute('SELECT op.operation_key, p.slot_key FROM correction_operations op'
                                ' JOIN correction_participants p USING(operation_key)'
                                " WHERE op.public_id=? AND p.role='target' AND p.memory_id=?",
                                (prior.closed_by, prior.id)).fetchone()
            routes[tuple(slot)] = current.succession
    erase(conn, erased, erased.items(), closing_routes=routes)
    # The store removed the forgotten memories' entries from its timeline.
    kept = [event.event_id for event in store.list_events()]
    conn.execute('DELETE FROM events WHERE event_id NOT IN (SELECT value FROM json_each(?))', (json.dumps(kept),))
    assert (read_operation(conn, adoption) is None) == (0 in removed)
    rebuilt = derive(read_history(conn))
    assert not rebuilt.faults
    for original in records:
        if original.id in erased:
            assert original.id not in rebuilt.expected
        else:
            actual = store.get(original.id)
            state = rebuilt.expected[original.id].state
            assert (state.invalid_at, state.closed_by, state.superseded_by, state.succession) == (
                format_time(actual.invalid_at) if actual.invalid_at else None, actual.closed_by,
                actual.superseded_by, actual.succession)


def test_a_decision_whose_memories_are_all_removed_is_gone(store):
    first = store.remember('The first policy.', now=NOW).record
    second = store.remember('The second policy.', _pending_winner_for=first.id, now=NOW).record
    earlier = _correct(store, first, second, created=True)['correction_id']
    third = store.remember('The third policy.', _pending_winner_for=second.id, now=NOW).record
    later = _correct(store, second, third, created=True, at=NOW + timedelta(seconds=1))['correction_id']
    revert_correction(store, later, now=NOW + timedelta(seconds=2))
    revert_correction(store, earlier, now=NOW + timedelta(seconds=3))
    # Undoing both removed the replacements each had created, so the later decision keeps none of its memories.
    conn = store.database._connection()
    assert read_operation(conn, later) is None and read_operation(conn, earlier) is not None
    derived = derive(read_history(conn))
    assert not derived.faults and derived.expected[first.id].state == OPEN
    assert set(derived.expected) == {first.id}


def test_an_abandonment_without_a_timeline_entry_rebuilds_the_staged_instances_zero_length_period():
    staged = mem_ref('abandoned')
    conn = timeline(tables(), ())
    key = write_abandonment(conn, staged, 'a' * 64, format_time(NOW))
    assert write_abandonment(conn, staged, 'a' * 64, format_time(NOW)) == key
    other = write_abandonment(conn, mem_ref('another'), 'b' * 64, format_time(NOW))
    positions = [tuple(row) for row in conn.execute(
        'SELECT operation_key, anchor_rowid, anchor_step FROM correction_operations ORDER BY anchor_rowid, anchor_step')]
    assert positions == [(key, 0, 1), (other, 0, 2)]
    rebuilt = derive(read_history(conn))
    assert not rebuilt.faults
    assert rebuilt.expected[staged].state.period == (key, format_time(NOW))
    assert rebuilt.expected[staged].state.succession == UNAVAILABLE_SUCCESSION
    assert rebuilt.expected[staged].instance == 'a' * 64
    with pytest.raises(CorrectionHistoryError, match='another creation time'):
        write_abandonment(conn, staged, 'a' * 64, format_time(NOW + timedelta(seconds=1)))
    erase(conn, set(), {(staged, 'b' * 64)})
    assert staged in derive(read_history(conn)).expected
    erase(conn, {staged}, set())
    assert set(derive(read_history(conn)).expected) == {mem_ref('another')}


def test_an_abandoned_staging_cannot_claim_a_replacement_effect():
    from tests._helpers.evidence_ids import evt_ref

    staged = mem_ref('abandoned')
    conn = timeline(tables(), ())
    key = write_abandonment(conn, staged, 'a' * 64, format_time(NOW))
    conn.execute('INSERT INTO correction_effects(effect_id,operation_key,ordinal) VALUES(?,?,0)',
                 (evt_ref('effect'), key))
    with pytest.raises(CorrectionHistoryError, match='names only the replacement it closed'):
        write_abandonment(conn, staged, 'a' * 64, format_time(NOW))


def _retire_without_public_id(conn, record, route):
    entry = MemoryEvent(record_id=record.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW)
    timeline(conn, [entry])
    operation = Operation(public_id=None, kind='unknown', at=NOW, reason=None, attribution={},
                          assertion=None, recorded_on=None, disposition=Absent.UNKNOWN, ownership=None,
                          participants=(Participant('target', record.id, Absent.UNKNOWN, None, entry.event_id),),
                          forgotten_targets=0, incoming_before=None)
    rowid = conn.execute('SELECT rowid FROM events WHERE event_id=?', (entry.event_id,)).fetchone()[0]
    return admit_operation(conn, operation, description='kept', position=Position(rowid),
                           route_evidence={0: RouteEvidence('recorded', route)})


def _readopt_terminal(conn, record):
    record.invalid_at = NOW
    record.succession = TERMINAL_SUCCESSION
    adoption = prepare_readoption(memory_id=record.id, path=[record], at=NOW, reason='Use this rule again.',
                                 attribution=UNATTRIBUTED.attribution, assertion=UNATTRIBUTED.assertion)
    timeline(conn, adoption.entries)
    rowid = conn.execute('SELECT rowid FROM events WHERE event_id=?', (adoption.operation.public_id,)).fetchone()[0]
    write_operation(conn, adoption.operation, position=Position(rowid))


def test_retirements_without_a_public_correction_id_keep_their_own_routes_even_at_identical_times(store):
    subject = store.remember('An earlier wording.', now=NOW).record
    conn = timeline(tables(), ())
    first = _retire_without_public_id(conn, subject, TERMINAL_SUCCESSION)
    _readopt_terminal(conn, subject)
    second = _retire_without_public_id(conn, subject, TERMINAL_SUCCESSION)
    later = SuccessionEndpoint('successor', mem_ref('surviving successor'), 'f' * 64)
    erase(conn, set(), set(), closing_routes={(second, 0): later, (first, 0): TERMINAL_SUCCESSION})
    rebuilt = derive(read_history(conn))
    assert not rebuilt.faults
    assert rebuilt.expected[subject.id].state.period == (second, format_time(NOW))
    assert rebuilt.expected[subject.id].state.succession == later


def test_a_notice_without_evidence_of_a_period_keeps_its_entry_without_closing_the_memory(store):
    subject = store.remember('An older rule with two retirement notices.', now=NOW).record
    conn = timeline(tables(), ())
    first = _retire_without_public_id(conn, subject, TERMINAL_SUCCESSION)
    last = _retire_without_public_id(conn, subject, UNAVAILABLE_SUCCESSION)
    conn.execute('UPDATE correction_participants SET route_evidence=NULL WHERE operation_key=?', (first,))
    conn.execute("UPDATE correction_operations SET reason='Other reason' WHERE operation_key=?", (first,))
    rebuilt = derive(read_history(conn))
    assert not rebuilt.faults and rebuilt.expected[subject.id].state.period == (last, format_time(NOW))
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 2
    assert conn.execute('SELECT reason FROM correction_operations WHERE operation_key=?', (first,)).fetchone()[0] == 'Other reason'


def test_two_retirements_competing_for_the_same_period_are_a_conflict(store):
    subject = store.remember('A single validity period.', now=NOW).record
    conn = timeline(tables(), ())
    _retire_without_public_id(conn, subject, TERMINAL_SUCCESSION)
    second = _retire_without_public_id(conn, subject, TERMINAL_SUCCESSION)
    entry = conn.execute('SELECT entry_id FROM correction_participants WHERE operation_key=?', (second,)).fetchone()[0]
    assert derive(read_history(conn)).faults == {entry}


@pytest.mark.parametrize('action', ['readopt', 'undo_reopening'])
def test_a_public_only_capture_keeps_the_period_it_actually_observed(store, action):
    targets, winner, prepared = _merge(store, count=1, prepared=True)
    conn = timeline(tables(), ())
    _retire_without_public_id(conn, winner, TERMINAL_SUCCESSION)
    _readopt_terminal(conn, winner)
    last = _retire_without_public_id(conn, winner, TERMINAL_SUCCESSION)
    winner.invalid_at = NOW
    winner.succession = TERMINAL_SUCCESSION
    target = targets[0]
    if action == 'readopt':
        target.invalid_at = NOW
        target.superseded_by = winner.id
        target.succession = SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
        _retire_without_public_id(conn, target, target.succession)
        adoption = prepare_readoption(memory_id=target.id, path=[target, winner], at=NOW, reason='Use the first rule.',
                                      attribution=UNATTRIBUTED.attribution, assertion=UNATTRIBUTED.assertion)
        timeline(conn, adoption.entries)
        write_operation(conn, adoption.operation, position=Position(5))
        route = SuccessionEndpoint('successor', target.id, target.incarnation_id)
    else:
        operation = replace(prepared.operation, disposition=WinnerDisposition.REOPENED_RETIRED,
                            incoming_before=[], participants=(prepared.operation.targets[0],
                                replace(prepared.operation.winner, preimage=winner_snapshot(winner))))
        entries = [MemoryEvent(record_id=r.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW)
                   for r in (target, winner)]
        timeline(conn, [*prepared.entries, *entries])
        key = write_operation(conn, operation, position=Position(4))
        write_cancellation(conn, key, commitment=None, decided_at=NOW, attribution={}, position=Position(5),
                           undo_entries={i: entry.event_id for i, entry in enumerate(entries)})
        route = TERMINAL_SUCCESSION
    rebuilt = derive(read_history(conn))
    assert rebuilt.faults == set()
    assert rebuilt.expected[winner.id].state.period == (last, format_time(NOW))
    assert rebuilt.expected[winner.id].state.succession == route
    assert rebuilt.expected[winner.id].instance == winner.incarnation_id
