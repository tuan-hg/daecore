"""The stored record of corrections, readoptions and undos answers exactly as the history it is derived from.

Each test runs real writes, stores what each write boundary prepared through the row writers, and compares the
rows' answers with the answers the same store's history gives: each operation's facts and assessment, and the
state the derivation expects of every memory.
"""
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.correction_erasure import erase
from daecore.memory.canonical.correction_row_data import RouteEvidence, read_rows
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
from daecore.memory.records.correction_history.derivation import compare, derive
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
from tests._helpers.correction_conversion import (
    UNDONE_SHAPES,
    converted,
    tables,
    timeline,
    undone_then_described_memory_forgotten,
)
from tests._helpers.event_correction_replay import decode
from tests._helpers.evidence_ids import corr_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 15, tzinfo=UTC)
_CORRECTION_ENTRIES = ('superseded', 'canceled_correction', 'correction_reverted', 'readopted')


def test_an_undo_that_kept_a_created_replacement_requires_its_exact_unchanged_retired_state(store):
    from hashlib import sha256

    from daecore.memory.canonical.correction_reads import correction_history
    from daecore.memory.records.revisions import semantic_state

    target = store.remember('Earlier wording.', now=NOW).record
    winner = store.remember('Replacement wording.', _pending_winner_for=target.id, now=NOW).record
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='Updated.', now=NOW, expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True)),
        replacement=Replacement(winner, created=True, activate=True))['correction_id']
    winner = store.get(winner.id)
    at = NOW + timedelta(days=1)
    winner = replace(winner, invalid_at=at, updated_at=at, succession=TERMINAL_SUCCESSION)
    undo = [MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=at)
            for record in (target, winner)]
    conn = store.database._connection()
    store.database.commit_record_events([target, winner], undo)
    original = read_operation(conn, correction)
    start = conn.execute('SELECT rowid FROM events WHERE event_id=?', (undo[0].event_id,)).fetchone()[0]
    with conn:
        write_cancellation(conn, original.key, commitment=None, decided_at=at, attribution={}, position=Position(start),
                           undo_entries={i: event.event_id for i, event in enumerate(undo)},
                           retained_winner_digest=sha256(semantic_state(winner.to_dict()).encode()).hexdigest())
    history = correction_history(conn, correction)
    assert history.retained_winner_matches(winner)
    assert not history.retained_winner_matches(replace(winner, incarnation_id='d' * 64))
    assert not history.retained_winner_matches(replace(winner, metadata={'new_review': True}))
    with conn:
        erase(conn, {winner.id}, set())
    assert read_rows(conn, correction).cancellation['retained_winner_digest'] is None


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


class _Rows:
    """A separate copy of the timeline with decision rows rebuilt from the inputs to each store write."""

    def __init__(self, store, monkeypatch) -> None:
        self.store = store
        self.conn = timeline(tables(), ())
        self.public_ids: list[str] = []
        self.earlier_adoptions = {}
        self.decisions: list = []
        database = store.database
        commit_operation, commit_cancellation = database.commit_operation, database.commit_cancellation

        def operation(records, recording, **options):
            if recording.operation.kind == 'readopt':
                # Capture the old representation from the inputs before the store writes anything.
                from copy import copy, deepcopy

                prior = copy(recording.entries[0])
                adoption = recording.operation
                prior.reason = adoption.reason
                prior.metadata = {**adoption.attribution, 'assertion': deepcopy(adoption.assertion),
                                  'path': [{'id': slot.memory_id, 'incarnation_id': slot.incarnation_id,
                                            **deepcopy(slot.preimage)} for slot in adoption.path]}
                self.earlier_adoptions[prior.event_id] = prior
            result = commit_operation(records, recording, **options)
            self.sync()
            write_operation(self.conn, recording.operation, description='kept',
                            position=self.position(recording.entries[0].event_id))
            self.public_ids.append(recording.operation.public_id)
            return result

        def cancellation(prepare, admit, complete):
            captured = []

            def capture():
                prepared = prepare()
                captured.append(prepared)
                return prepared

            result = commit_cancellation(capture, admit, complete)
            self.sync()
            decision, _records, appended, removals, _result = captured[-1]
            erase(self.conn, removals.keys(), removals.items())
            write_undo(self.conn, decision, appended)
            self.decisions.append(decision)
            return result

        monkeypatch.setattr(database, 'commit_operation', operation)
        monkeypatch.setattr(database, 'commit_cancellation', cancellation)

    def sync(self) -> None:
        """Copy the store's timeline: new entries appended in order, removed ones removed."""
        events = self.store.list_events()
        present = {row[0] for row in self.conn.execute('SELECT event_id FROM events')}
        kept = {event.event_id for event in events}
        self.conn.executemany('DELETE FROM events WHERE event_id = ?', [(identity,) for identity in present - kept])
        timeline(self.conn, [event for event in events if event.event_id not in present])

    def position(self, event_id: str) -> Position:
        return Position(self.conn.execute('SELECT rowid FROM events WHERE event_id = ?', (event_id,)).fetchone()[0])

    def agree_with_history(self) -> None:
        """Every operation's facts and assessment, and every memory's expected state, as the history gives them."""
        for public_id in self.public_ids:
            stored = read_operation(self.conn, public_id)
            if stored is None:
                # A decision none of whose memories is kept is gone; its history no longer reads either.
                with pytest.raises(CorrectionHistoryError, match='no retained target events'):
                    self.store.database.correction_history(public_id).assessment()
            elif stored.assessment.operation.kind != 'readopt':
                history = self.store.database.correction_history(public_id).assessment()
                assert stored.assessment == history, {
                    name: (getattr(stored.assessment.operation, name), getattr(history.operation, name))
                    for name in history.operation.__slots__
                    if getattr(stored.assessment.operation, name) != getattr(history.operation, name)
                } | {name: (getattr(stored.assessment, name), getattr(history, name))
                     for name in ('complete', 'canceled', 'description')
                     if getattr(stored.assessment, name) != getattr(history, name)}
        events = self.store.list_events()
        earlier = [self.earlier_adoptions.get(event.event_id, event) for event in events]
        by_rows, by_history = derive(read_history(self.conn)), derive(decode(earlier))
        assert by_rows.expected == by_history.expected and not by_rows.faults
        records = {record.id: record for record in self.store.list_records(include_inactive=True)}
        conflicts = compare(by_rows, records).conflicts
        assert conflicts == compare(by_history, records).conflicts == set(), {
            identity: (records.get(identity) and (records[identity].invalid_at, records[identity].closed_by),
                       by_rows.expected.get(identity), by_rows.closings) for identity in conflicts}


def _correct(store, target, winner=None, *, created=False, citations=(), at=NOW):
    replacement = (None if winner is None else Replacement(winner, created=True, activate=True) if created
                   else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at, citations=citations,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)


@pytest.mark.parametrize('disposition', list(WinnerDisposition))
def test_a_correction_and_its_undo_answer_from_their_rows_as_their_history_does(store, monkeypatch, disposition):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = None
    if disposition is WinnerDisposition.CREATED:
        winner = store.remember('The new policy.', _pending_winner_for=target.id, now=NOW).record
    elif disposition is WinnerDisposition.REUSED_CURRENT:
        winner = store.remember('The current policy.', now=NOW).record
    elif disposition is WinnerDisposition.REOPENED_RETIRED:
        # The earlier policy was replaced; correcting its replacement now reopens it.
        winner, target = target, store.remember('The policy that replaced it.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    if disposition is WinnerDisposition.REOPENED_RETIRED:
        _correct(store, winner, target)
    correction = _correct(store, target, winner, created=disposition is WinnerDisposition.CREATED,
                          at=NOW + timedelta(seconds=1))['correction_id']
    rows.agree_with_history()
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    rows.agree_with_history()
    stored = read_operation(rows.conn, correction)
    # The undo sits after the correction in the one append order, at the time it was decided.
    assert stored.cancellation.position.rowid > stored.position.rowid
    assert stored.cancellation.decided_at == NOW + timedelta(seconds=2)
    # Applying the same undo again with nothing appended, as a settled recovery does, applies nothing new.
    assert write_undo(rows.conn, rows.decisions[-1], ()) is None
    assert read_operation(rows.conn, correction) == stored
    # An undo of the same correction sealed by another decision conflicts with it instead.
    with pytest.raises(ValueError, match='another decision'):
        write_undo(rows.conn, replace(rows.decisions[-1], original_at=format_time(NOW)), ())


def test_a_merge_owning_a_citation_and_its_undo_answer_from_their_rows(store, monkeypatch):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('Use port 3003.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    ids = [target.id for target in targets]
    correction = merge_records(store, ids, CorrectionRequest(
        reason='One port for both.', now=NOW, citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    rows.agree_with_history()
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    rows.agree_with_history()
    undo = read_operation(rows.conn, correction).cancellation
    # The undo took back the citation the merge added, with an entry of its own that it owns.
    (compensating,) = undo.compensating_ids
    assert next(event for event in store.list_events()
                if event.event_id == compensating).event_type is MemoryEventType.CITATIONS_CHANGED


def test_a_readoption_answers_from_its_rows_as_its_history_does(store, monkeypatch):
    earlier, middle, last = (store.remember(body, now=NOW).record
                             for body in ('The earlier policy.', 'The middle policy.', 'The last policy.'))
    rows = _Rows(store, monkeypatch)
    _correct(store, earlier, middle)
    _correct(store, middle, last)
    _correct(store, last)
    review = review_retirement(store.database, earlier.id)
    result = store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                            now=NOW + timedelta(days=1))
    rows.agree_with_history()
    adoption = read_operation(rows.conn, result.adoption_event_id).assessment.operation
    assert (adoption.kind, adoption.recorded_on) == ('readopt', earlier.id)
    assert [part.known_id for part in adoption.path] == [item.record.id for item in review.path]
    # The rows prove the whole reviewed path: a member recorded as never retired makes no readoption.
    rows.conn.execute("UPDATE correction_participants SET preimage = json_set(preimage, '$.invalid_at', json('null'),"
                      " '$.closed_by', json('null'), '$.superseded_by', json('null'), '$.succession', json('null'))"
                      " WHERE role = 'path' AND ordinal = 1")
    with pytest.raises(CorrectionHistoryError, match='previously retired record'):
        read_operation(rows.conn, result.adoption_event_id)


def test_rows_answer_without_the_correction_entries_they_produced(store, monkeypatch):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    correction = _correct(store, target, winner)['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    before = read_operation(rows.conn, correction)
    expected = derive(read_history(rows.conn)).expected
    # The entries are what the rows produce: stripping everything they and the entries the decision owns record
    # about it leaves every answer the rows give unchanged.
    # The correction owns the assertion it made on the replacement.
    assert rows.conn.execute('SELECT COUNT(*) FROM correction_effects').fetchone()[0] == 1
    rows.conn.execute(f"UPDATE events SET payload = json_set(payload, '$.metadata', json('{{}}'), '$.reason', NULL)"
                      f" WHERE event_type IN ({','.join('?' * len(_CORRECTION_ENTRIES))})"
                      ' OR event_id IN (SELECT effect_id FROM correction_effects)', _CORRECTION_ENTRIES)
    assert read_operation(rows.conn, correction) == before
    assert derive(read_history(rows.conn)).expected == expected


def test_a_reopening_opens_the_instance_its_rows_name_not_the_one_its_entry_names(store, monkeypatch):
    earlier = store.remember('The earlier policy.', now=NOW).record
    later = store.remember('The policy that replaced it.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    _correct(store, earlier, later)
    # Correcting the replacement reopens the earlier policy, with an entry the correction owns on it.
    _correct(store, later, earlier, at=NOW + timedelta(seconds=1))
    altered = rows.conn.execute(
        "UPDATE events SET payload = json_set(payload, '$.metadata.reopened_incarnation_id', ?)"
        " WHERE json_extract(payload, '$.metadata.reopened_incarnation_id') IS NOT NULL", ('f' * 64,)).rowcount
    assert altered == 1
    # That entry only marks where the reopening happened; the instance is the one the decision's rows name.
    derived = derive(read_history(rows.conn))
    assert derived.expected[earlier.id].instance == store.get(earlier.id).incarnation_id
    assert compare(derived, {record.id: record for record in store.list_records(include_inactive=True)}).conflicts == set()


def _later_entries(conn, at) -> None:
    """Record a later time on every correction entry, leaving each where it sits in the append order."""
    conn.execute(f"UPDATE events SET created_at = ? WHERE event_type IN ({','.join('?' * len(_CORRECTION_ENTRIES))})",
                 (format_time(at), *_CORRECTION_ENTRIES))


def test_a_retirement_takes_the_time_of_its_decision_not_of_its_entry(store, monkeypatch):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    correction = _correct(store, target, winner)['correction_id']
    expected = derive(read_history(rows.conn)).expected
    # Where an entry sits in the one append order is all a step takes from it.
    _later_entries(rows.conn, NOW + timedelta(days=9))
    assert derive(read_history(rows.conn)).expected == expected
    # The stored decision time is when the target was retired.
    decided = NOW + timedelta(days=1)
    rows.conn.execute('UPDATE correction_operations SET decision_at = ?', (format_time(decided),))
    derived = derive(read_history(rows.conn))
    assert derived.closings[correction] == ((target.id, decided),) and not derived.faults
    assert derived.expected[target.id].state.invalid_at == format_time(decided)


def test_an_undo_takes_the_time_it_was_decided_not_of_its_entries(store):
    targets, winner, described = _merge(store, count=1, prepared=True)
    target = described.operation.targets[0]
    # Older history recorded the correction only on the target. Its undo kept the created replacement retired.
    older = replace(described.operation, disposition=WinnerDisposition.CREATED, attribution={}, recorded_on=None,
                    ownership=None, forgotten_targets=None, incoming_before=None,
                    participants=(target, replace(described.operation.winner, preimage=None, event_id=None)))
    conn = timeline(tables(), described.entries[:1])
    undo = [MemoryEvent(record_id=memory_id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW)
            for memory_id in (target.known_id, winner.id)]
    timeline(conn, undo)
    key = write_operation(conn, older, description='unknown', position=Position(1))
    undone = NOW + timedelta(days=1)
    write_cancellation(conn, key, commitment=None, decided_at=undone, attribution={}, position=Position(2),
                       undo_entries={0: undo[0].event_id, 1: undo[1].event_id})
    _later_entries(conn, NOW + timedelta(days=9))
    derived = derive(read_history(conn))
    assert derived.expected[winner.id].state.invalid_at == format_time(undone) and not derived.faults
    assert derived.expected[target.known_id].state.invalid_at is None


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


@pytest.mark.parametrize(('basis', 'complete'), [('recorded', True), ('forgotten', False)])
def test_only_a_route_forgetting_recorded_leaves_a_correction_incomplete(store, basis, complete):
    targets, winner, operation = _merge(store, count=1)
    conn = tables()
    route = SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
    write_operation(conn, operation, description='kept', position=Position(1),
                    route_evidence={0: RouteEvidence(basis, route)})
    stored = read_operation(conn, operation.public_id)
    assert stored.assessment.complete is complete and stored.route_evidence == {0: RouteEvidence(basis, route)}


def test_route_evidence_must_name_a_target_by_its_place(store):
    targets, winner, operation = _merge(store, count=1)
    route = RouteEvidence('forgotten', SuccessionEndpoint('unavailable'))
    # A place counted from the end, or the replacement's place, would otherwise drop the evidence unseen.
    for place in (-1, 1, 7):
        with pytest.raises(ValueError, match='names no retired target'):
            write_operation(tables(), operation, description='kept', position=Position(1),
                            route_evidence={place: route})


@pytest.mark.parametrize('forgotten', [0, 1])
def test_forgetting_a_target_keeps_the_decision_and_the_target_s_place(store, forgotten):
    targets, winner, operation = _merge(store)
    conn = tables()
    write_operation(conn, operation, description='kept', position=Position(1))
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


def test_a_participant_and_its_captured_state_must_name_one_instance(store):
    targets, winner, operation = _merge(store, count=1)
    other = replace(operation.participants[0], incarnation_id='f' * 64)
    with pytest.raises(CorrectionHistoryError, match='different instances'):
        write_operation(tables(), replace(operation, participants=(other, *operation.participants[1:])),
                        description='kept', position=Position(1))


def test_undo_entries_without_their_undo_do_not_read(store):
    targets, winner, operation = _merge(store, count=1)
    conn = tables()
    key = write_operation(conn, operation, description='kept', position=Position(1))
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
    key = write_operation(conn, operation, description='kept', position=Position(1))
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
    targets, winner, operation = _merge(store, count=1)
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
        write_operation(tables(), shaped, description='kept', position=Position(1))


@pytest.mark.parametrize(('shape', 'rule'), [
    ('memory twice', 'names one memory in two places'),
    ('target without its entry', 'keeps the entry that retired it'),
    ('replacement unnamed', 'has no winner or erasure fact'),
    ('a path member', 'not a reviewed path'),
])
def test_an_operation_refuses_a_shape_its_history_could_not_have_held(store, shape, rule):
    targets, winner, operation = _merge(store, count=2)
    first, second, replacement = operation.participants
    participants = {
        'memory twice': (first, replace(second, memory_id=first.memory_id, incarnation_id=first.incarnation_id,
                                        preimage=first.preimage), replacement),
        'target without its entry': (first, replace(second, event_id=None), replacement),
        'replacement unnamed': (first, second, replace(replacement, memory_id=Absent.UNKNOWN,
                                                       incarnation_id=Absent.UNKNOWN, preimage=None)),
        'a path member': (first, replace(second, role='path', event_id=None), replacement),
    }[shape]
    with pytest.raises(CorrectionHistoryError, match=rule):
        write_operation(tables(), replace(operation, participants=participants), description='kept',
                        position=Position(1))


def test_an_undo_of_a_complete_correction_accounts_for_the_replacement_it_kept(store):
    targets, winner, operation = _merge(store, count=1)
    created = replace(operation, disposition=WinnerDisposition.CREATED,
                      participants=(operation.targets[0], replace(operation.winner, preimage=None)))
    conn = tables()
    key = write_operation(conn, created, description='kept', position=Position(1))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution={}, position=Position(9),
                       undo_entries={0: f'evt_{"7" * 64}'})
    with pytest.raises(CorrectionHistoryError, match='retained winner'):
        read_operation(conn, created.public_id)


def test_an_erased_description_keeps_the_decision_without_its_unestablished_facts(store):
    targets, winner, described = _merge(store, count=2)
    # Without its description, the decision's author, inventory and captured replacement are unknown.
    erased = replace(described, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                     forgotten_targets=None, incoming_before=None,
                     participants=(*described.targets, replace(described.winner, preimage=None)))
    conn = tables()
    write_operation(conn, erased, description='erased', position=None)
    stored = read_operation(conn, erased.public_id).assessment
    assert stored.operation == erased and stored.description is Absent.ERASED and not stored.complete
    # Forgetting a target keeps its place, and how many were forgotten in all stays unknown, in a copy too.
    erase(conn, {targets[0].id}, {(targets[0].id, targets[0].incarnation_id)})
    forgotten = read_operation(conn, erased.public_id).assessment.operation
    assert forgotten.participants[0].memory_id is Absent.ERASED and forgotten.forgotten_targets is None
    copy = tables()
    write_operation(copy, forgotten, description='erased', position=None)
    assert read_operation(copy, erased.public_id).assessment.operation == forgotten


def test_a_lost_description_can_leave_the_inventory_established(store):
    targets, winner, described = _merge(store, count=2)
    # A merge records its targets on the replacement it created, and that record counts a target forgetting removed:
    # the inventory outlives the entry that described the merge.
    erased = replace(described, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                     forgotten_targets=1, incoming_before=None,
                     participants=(described.targets[1], replace(described.winner, preimage=None)))
    conn = tables()
    write_operation(conn, erased, description='erased', position=None)
    stored = read_operation(conn, erased.public_id).assessment
    assert stored.operation == erased and stored.description is Absent.ERASED and not stored.complete


def test_without_its_description_only_a_reopening_keeps_a_state_for_its_replacement(store):
    targets, winner, described = _merge(store, count=1)
    erased = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                     incoming_before=None, disposition=WinnerDisposition.REOPENED_RETIRED)

    def keeping(state):
        return replace(erased, participants=(erased.targets[0], replace(erased.winner, preimage=state)))

    # The state an undo restored a reopened replacement to is its retirement before the reopening, a route lost to
    # forgetting included.
    retired = {'superseded_by': None, 'invalid_at': format_time(NOW), 'closed_by': corr_ref('earlier'),
               'succession': TERMINAL_SUCCESSION.to_dict()}
    for state in (retired, {**retired, 'succession': UNAVAILABLE_SUCCESSION.to_dict()}):
        write_operation(tables(), keeping(state), description='erased', position=None)
    for state, rule in ((retirement_state(winner), 'retired before the reopening'),
                        (winner_snapshot(winner), 'retired before the reopening'),
                        ({}, 'retired before the reopening'),
                        ({**retired, 'succession': SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
                          .to_dict()}, 'disagrees with its retirement')):
        with pytest.raises(CorrectionHistoryError, match=rule):
            write_operation(tables(), keeping(state), description='erased', position=None)


@pytest.mark.parametrize('shape', UNDONE_SHAPES)
def test_an_undone_correction_whose_description_was_forgotten_reads_as_its_history_does(store, shape):
    from tests._helpers.event_correction_reads import correction_history

    correction, winner = undone_then_described_memory_forgotten(store, shape, now=NOW)
    events, conn = converted(store)
    history = correction_history(conn, correction).assessment()
    assert history.description is Absent.ERASED and history.canceled
    active = store.database.correction_history(correction).assessment()
    assert active.description == 'kept' and active.canceled and not active.complete
    stored = read_operation(conn, correction).assessment
    # Converting keeps what the undo restored a reopened replacement to, which its description would have held.
    restored = next(event.metadata['state_after'] for event in events
                    if event.metadata.get('correction_id') == correction and event.metadata.get('role') == 'winner')
    captured = restored if shape != 'reused' else None
    assert stored.operation.winner.preimage == captured
    # A remaining retirement notice still establishes the original decision time.
    original_at = next((event.created_at for event in events if event.metadata.get('correction_id') == correction
                        and event.event_type is MemoryEventType.CANCELED_CORRECTION), history.operation.at)
    expected = replace(history.operation, at=original_at, participants=tuple(
        replace(part, preimage=captured) if part.role == 'winner' else part for part in history.operation.participants))
    assert stored == replace(history, operation=expected)
    by_rows, by_history = derive(read_history(conn)), derive(decode(events))
    assert (by_rows.expected, by_rows.faults) == (by_history.expected, by_history.faults)
    # A reopened replacement returns to the retirement its undo restored.
    assert shape == 'reused' or by_rows.expected[winner.id].state.invalid_at is not None


def test_undoing_a_reused_replacement_leaves_its_later_retirement(store, monkeypatch):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    later = store.remember('The policy after that.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    correction = _correct(store, target, winner)['correction_id']
    _correct(store, winner, later, at=NOW + timedelta(seconds=1))
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    # The target is current again; the replacement stays retired by the later correction.
    rows.agree_with_history()
    assert store.get(target.id).is_current and not store.get(winner.id).is_current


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
    write_operation(conn, older, description='unknown', position=Position(1),
                    route_evidence={0: RouteEvidence('recorded', route)})
    # The correction never recorded which saved instance replaced the target; the recorded route says, so the
    # derivation knows the closed period's route instead of leaving it unknown.
    closed = derive(read_history(conn)).expected[target.id].state
    assert (closed.succession, closed.route_known, closed.closed_by) == (route, True, older.public_id)


def test_an_undescribed_correction_keeps_the_reason_and_time_its_entries_recorded(store):
    targets, winner, described = _merge(store, count=1)
    # Older history recorded no description, but each retired target's own entry kept the reason and time.
    older = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                    incoming_before=None, participants=(described.targets[0], replace(described.winner, preimage=None)))
    conn = tables()
    write_operation(conn, older, description='unknown', position=Position(1))
    stored = read_operation(conn, older.public_id).assessment
    assert (stored.operation.reason, stored.operation.at) == (described.reason, described.at)
    assert stored.operation == older and stored.description is Absent.UNKNOWN and not stored.complete
    # Only a description captured the replacement.
    with pytest.raises(CorrectionHistoryError, match='only a described correction captures'):
        write_operation(tables(), replace(older, participants=(older.targets[0], described.winner)),
                        description='unknown', position=Position(1))


def test_an_operation_without_a_description_holds_the_effects_its_older_entries_show(store):
    targets, winner, described = _merge(store, count=1)
    older = replace(described, attribution={}, recorded_on=None, ownership=None, forgotten_targets=None,
                    incoming_before=None, participants=(described.targets[0], replace(described.winner, preimage=None)))
    effect = f'evt_{"4" * 64}'
    conn = tables()
    write_operation(conn, older, description='unknown', position=Position(1), effects=(effect,))
    # No description lists what it owns, but the rows still hold the entry it wrote on its replacement: the work
    # that came after the operation begins after that entry.
    stored = read_operation(conn, older.public_id)
    assert stored.effects == (effect,) and stored.assessment.operation.ownership is None
    with pytest.raises(ValueError, match='lists what it owns'):
        write_operation(tables(), described, description='kept', position=Position(1), effects=(effect,))


def test_a_decision_its_rows_do_not_prove_is_a_fault_under_its_own_id(store):
    _targets, _winner, sound = _merge(store, count=1, label='sound', prepared=True)
    conn = timeline(tables(), sound.entries)
    write_operation(conn, sound.operation, description='kept', position=Position(1))
    _targets, _winner, unproved = _merge(store, count=2, label='unproved')
    key = write_operation(conn, unproved, description='kept', position=Position(9))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution=UNATTRIBUTED.attribution,
                       position=Position(10), undo_entries={0: f'evt_{"3" * 64}'})
    _targets, _winner, unplaced = _merge(store, count=1, label='unplaced')
    write_operation(conn, unplaced, description='kept', position=Position(11))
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
    write_operation(conn, sound.operation, description='kept', position=Position(1))
    # A decision described by an entry that retired a memory of another decision.
    write_operation(conn, replace(misanchored.operation, ownership=replace(
        misanchored.operation.ownership, anchor_event_id=sound.entries[0].event_id)), description='kept',
        position=Position(12))
    # A decision whose describing entry is gone though every target it retired is kept; and one whose describing
    # entry went when forgetting removed the target it was on.
    write_operation(conn, replace(unanchored.operation, ownership=replace(
        unanchored.operation.ownership, anchor_event_id=f'evt_{"8" * 64}')), description='kept', position=Position(15))
    write_operation(conn, forgotten.operation, description='kept', position=Position(16))
    erase(conn, {forgotten_targets[0].id}, {(forgotten_targets[0].id, forgotten_targets[0].incarnation_id)})
    # Undos decided before, and after, the time of the retirement entry each rewrote as canceled.
    for prepared, decided in ((early, NOW - timedelta(days=1)), (timely, NOW + timedelta(days=1))):
        key = write_operation(conn, prepared.operation, description='kept', position=Position(13))
        write_cancellation(conn, key, commitment='c' * 64, decided_at=decided, attribution={}, position=Position(14),
                           undo_entries=dict(enumerate(entry.event_id for entry in undos[prepared.operation.public_id])))
        conn.execute("UPDATE events SET event_type = 'canceled_correction' WHERE event_id = ?",
                     (prepared.entries[0].event_id,))
    # A decision time that is not a time is no unknown time.
    key = write_operation(conn, untimed.operation, description='kept', position=Position(8))
    conn.execute("UPDATE correction_operations SET decision_at = 'not a time' WHERE operation_key = ?", (key,))
    # Older history whose decision time is unknown, and whose entry records no readable time either.
    older = replace(undated.operation, at=None, reason=None, attribution={}, recorded_on=None, ownership=None,
                    forgotten_targets=None, incoming_before=None,
                    participants=(undated.operation.targets[0], replace(undated.operation.winner, preimage=None)))
    write_operation(conn, older, description='unknown', position=Position(9))
    conn.execute("UPDATE events SET created_at = 'not a time' WHERE event_id = ?", (undated.entries[0].event_id,))
    # A target whose entry, also the one said to describe the decision, retired another memory.
    target = replace(elsewhere.operation.targets[0], event_id=unwritten.entries[0].event_id)
    write_operation(conn, replace(elsewhere.operation, participants=(target, elsewhere.operation.winner),
                                  ownership=replace(elsewhere.operation.ownership, anchor_event_id=target.event_id)),
                    description='kept', position=Position(6))
    # A retirement entry rewritten as canceled, for a correction no undo is stored for.
    write_operation(conn, minimized.operation, description='kept', position=Position(7))
    conn.execute("UPDATE events SET event_type = 'canceled_correction' WHERE event_id = ?",
                 (minimized.entries[0].event_id,))
    # An effect the timeline does not hold.
    missing_effect = replace(effect.operation.ownership, owned_event_ids=(f'evt_{"5" * 64}',))
    write_operation(conn, replace(effect.operation, ownership=missing_effect), description='kept', position=Position(2))
    # An undo whose entry on the reused replacement, which changes nothing there, the timeline does not hold.
    key = write_operation(conn, undone.operation, description='kept', position=Position(3))
    write_cancellation(conn, key, commitment='c' * 64, decided_at=NOW, attribution={}, position=Position(4),
                       undo_entries={0: restored.event_id, 1: f'evt_{"6" * 64}'})
    # Route evidence of a kind no reader knows.
    key = write_operation(conn, routed.operation, description='kept', position=Position(5),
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


def test_a_readoption_whose_rows_hold_no_path_is_a_fault_beside_the_rest(store, monkeypatch):
    earlier = store.remember('The earlier policy.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    correction = _correct(store, earlier)['correction_id']
    review = review_retirement(store.database, earlier.id)
    store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                   now=NOW + timedelta(days=1))
    readoption = rows.public_ids[-1]
    rows.conn.execute('DELETE FROM correction_participants WHERE operation_key = (SELECT operation_key'
                      ' FROM correction_operations WHERE public_id = ?)', (readoption,))
    history = read_history(rows.conn)
    assert history.faults == {readoption} and set(history.corrections) == {correction}


@pytest.mark.parametrize('removed', [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_rebuild_reads_surviving_routes_after_forgetting_part_of_a_readoption(store, monkeypatch, removed):
    records = [store.remember(text, now=NOW).record for text in ('Earlier rule.', 'Middle rule.', 'Last rule.')]
    rows = _Rows(store, monkeypatch)
    for position, record in enumerate(records):
        winner = records[position + 1] if position + 1 < len(records) else None
        _correct(store, record, winner, at=NOW + timedelta(minutes=position))
    review = review_retirement(store.database, records[0].id)
    store.remember(records[0].content, readopt=ReadoptionIntent(review.token, 'Use the earlier rule.'),
                   now=NOW + timedelta(minutes=3))
    adoption = rows.public_ids[-1]
    erased = {records[n].id: records[n].incarnation_id for n in removed}
    before = [store.get(record.id) for record in records if record.id not in erased]
    with store._locked():
        store.database.commit_erasure(erased)
    routes = {}
    for prior in before:
        current = store.get(prior.id)
        if current.succession != prior.succession:
            slot = rows.conn.execute('SELECT op.operation_key, p.slot_key FROM correction_operations op'
                                     ' JOIN correction_participants p USING(operation_key)'
                                     " WHERE op.public_id=? AND p.role='target' AND p.memory_id=?",
                                     (prior.closed_by, prior.id)).fetchone()
            routes[tuple(slot)] = current.succession
    erase(rows.conn, erased, erased.items(), closing_routes=routes)
    rows.sync()
    assert (read_operation(rows.conn, adoption) is None) == (0 in removed)
    rebuilt = derive(read_history(rows.conn))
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


def test_a_decision_whose_memories_are_all_removed_is_gone(store, monkeypatch):
    first = store.remember('The first policy.', now=NOW).record
    rows = _Rows(store, monkeypatch)
    second = store.remember('The second policy.', _pending_winner_for=first.id, now=NOW).record
    earlier = _correct(store, first, second, created=True)['correction_id']
    third = store.remember('The third policy.', _pending_winner_for=second.id, now=NOW).record
    later = _correct(store, second, third, created=True, at=NOW + timedelta(seconds=1))['correction_id']
    revert_correction(store, later, now=NOW + timedelta(seconds=2))
    revert_correction(store, earlier, now=NOW + timedelta(seconds=3))
    # Undoing both removed the replacements each had created, so the later decision keeps none of its memories.
    assert read_operation(rows.conn, later) is None and read_operation(rows.conn, earlier) is not None
    rows.agree_with_history()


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


def _retire_without_public_id(conn, record, route):
    entry = MemoryEvent(record_id=record.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW)
    timeline(conn, [entry])
    operation = Operation(public_id=None, kind='unknown', at=NOW, reason=None, attribution={},
                          assertion=None, recorded_on=None, disposition=Absent.UNKNOWN, ownership=None,
                          participants=(Participant('target', record.id, Absent.UNKNOWN, None, entry.event_id),),
                          forgotten_targets=0, incoming_before=None)
    rowid = conn.execute('SELECT rowid FROM events WHERE event_id=?', (entry.event_id,)).fetchone()[0]
    return write_operation(conn, operation, description='kept', position=Position(rowid),
                           route_evidence={0: RouteEvidence('recorded', route)})


def _readopt_terminal(conn, record):
    record.invalid_at = NOW
    record.succession = TERMINAL_SUCCESSION
    adoption = prepare_readoption(memory_id=record.id, path=[record], at=NOW, reason='Use this rule again.',
                                 attribution=UNATTRIBUTED.attribution, assertion=UNATTRIBUTED.assertion)
    timeline(conn, adoption.entries)
    rowid = conn.execute('SELECT rowid FROM events WHERE event_id=?', (adoption.operation.public_id,)).fetchone()[0]
    write_operation(conn, adoption.operation, description='kept', position=Position(rowid))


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
        write_operation(conn, adoption.operation, description='kept', position=Position(5))
        route = SuccessionEndpoint('successor', target.id, target.incarnation_id)
    else:
        operation = replace(prepared.operation, disposition=WinnerDisposition.REOPENED_RETIRED,
                            incoming_before=[], participants=(prepared.operation.targets[0],
                                replace(prepared.operation.winner, preimage=winner_snapshot(winner))))
        entries = [MemoryEvent(record_id=r.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW)
                   for r in (target, winner)]
        timeline(conn, [*prepared.entries, *entries])
        key = write_operation(conn, operation, description='kept', position=Position(4))
        write_cancellation(conn, key, commitment=None, decided_at=NOW, attribution={}, position=Position(5),
                           undo_entries={i: entry.event_id for i, entry in enumerate(entries)})
        route = TERMINAL_SUCCESSION
    rebuilt = derive(read_history(conn))
    assert rebuilt.faults == set()
    assert rebuilt.expected[winner.id].state.period == (last, format_time(NOW))
    assert rebuilt.expected[winner.id].state.succession == route
    assert rebuilt.expected[winner.id].instance == winner.incarnation_id


@pytest.mark.parametrize('winner_has_entry', [False, True])
def test_a_replacement_closed_by_undo_keeps_its_route_on_its_own_slot(store, winner_has_entry):
    targets, winner, prepared = _merge(store, count=1, prepared=True)
    operation = replace(prepared.operation, disposition=WinnerDisposition.CREATED,
                        participants=(prepared.operation.targets[0], replace(prepared.operation.winner, preimage=None)))
    undone_at = NOW + timedelta(minutes=1)
    restored = MemoryEvent(record_id=targets[0].id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=undone_at)
    closed = MemoryEvent(record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=undone_at)
    conn = timeline(tables(), [*prepared.entries, restored, *([closed] if winner_has_entry else [])])
    key = write_operation(conn, operation, description='kept', position=Position(1))
    undo_entries = {0: restored.event_id, **({1: closed.event_id} if winner_has_entry else {})}
    write_cancellation(conn, key, commitment=None, decided_at=undone_at, attribution={}, position=Position(2),
                       undo_entries=undo_entries)
    route = SuccessionEndpoint('successor', mem_ref('later valid route'), 'd' * 64)
    erase(conn, set(), set(), closing_routes={(key, 1): route})
    rebuilt = derive(read_history(conn))
    assert not rebuilt.faults and rebuilt.expected[winner.id].state.period == (key, format_time(undone_at))
    assert rebuilt.expected[winner.id].state.succession == route
