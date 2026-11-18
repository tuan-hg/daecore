"""Forgetting rewrites only the stored decisions that contain an admitted identity or binding."""
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.correction_erasure import erase
from daecore.memory.canonical.correction_references import index_names
from daecore.memory.canonical.correction_row_data import carried_dates, read_rows
from daecore.memory.canonical.correction_rows import read_operation
from daecore.memory.canonical.reference_cleanup import ERASED_REFERENCE_TEXT
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.succession import SuccessionEndpoint
from daecore.time_utils import format_time
from tests._helpers.correction_conversion import copied_history, tables
from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

NOW = datetime(2026, 11, 17, tzinfo=UTC)


def _decision(conn, number, slots, *, reason=None, incoming=None, readopt=False, described=False):
    public_id = evt_ref(str(number)) if readopt else corr_ref(str(number))
    conn.execute('INSERT INTO correction_operations(operation_key, public_id, kind, description, inventory,'
                 ' attribution, disposition, assertion, reason, incoming_before)'
                 " VALUES (?, ?, ?, ?, 'known', '{}', 'unknown', ?, ?, ?)",
                 (number, public_id, 'readopt' if readopt else 'unknown', 'kept' if readopt or described else 'unknown',
                  '{}' if readopt else None, reason, None if incoming is None else json.dumps(incoming)))
    for ordinal, (role, identity, instance, capture) in enumerate(slots):
        conn.execute('INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state,'
                     ' memory_id, instance_state, incarnation_id, preimage) VALUES (?,?,?,?,?,?,?,?,?)',
                     (number, ordinal, role, ordinal, 'known' if identity else 'unknown', identity,
                      'known' if instance else 'unknown', instance, json.dumps(capture) if capture is not None else None))
    index_names(conn, number)
    return public_id


def _dump(conn):
    return tuple(conn.iterdump())


def test_an_excluded_instance_preserves_bare_references_a_new_instance_and_unknown_bindings():
    conn = tables()
    subject, retained = mem_ref('recreated'), mem_ref('unrelated')
    old, new = 'a' * 64, 'b' * 64
    route = SuccessionEndpoint('successor', subject, old).to_dict()
    records = [(1, old), (2, new), (3, None)]
    for key, instance in records:
        # All three decisions are reached through the old route, including the one whose target is the
        # newer instance and the one whose target never recorded an instance.
        _decision(conn, key, [('target', subject, instance, None),
                              ('winner', retained, new, {'succession': route, 'superseded_by': subject})])
    indirect = _decision(conn, 4, [('path', retained, new, {'superseded_by': subject, 'succession': route})],
                         readopt=True, reason=subject)
    conn.commit()
    erase(conn, set(), {(subject, old)})
    states = dict(conn.execute('SELECT operation_key, identity_state FROM correction_participants WHERE slot_key=0'))
    assert states == {1: 'erased', 2: 'known', 3: 'known', 4: 'known'}
    rows = read_rows(conn, indirect)
    assert rows.operation['reason'] == subject
    assert json.loads(rows.slots[0]['preimage']) == {'superseded_by': None, 'succession': {'state': 'unavailable'}}
    assert not list(conn.execute("SELECT 1 FROM durable_reference_index WHERE owner='succession'"
                                 ' AND target_id=? AND target_incarnation_id=?', (subject, old)))
    once = _dump(conn)
    erase(conn, set(), {(subject, old)})
    assert _dump(conn) == once
    erase(conn, {subject}, set())
    assert not list(conn.execute('SELECT 1 FROM durable_reference_index WHERE target_id=?', (subject,)))
    assert read_rows(conn, indirect).operation['reason'] is None


def test_erasure_follows_indirect_references_in_damaged_captures_and_retains_protected_values():
    conn = tables()
    erased, kept = mem_ref('forgotten'), mem_ref('survivor')
    route = SuccessionEndpoint('successor', erased, 'a' * 64).to_dict()
    capture = {'linked_memory_ids': [erased, kept], 'superseded_by': erased, 'succession': route,
               'authors': [{'model': erased, 'extra': erased}], 'provenance': {'kept_verbatim': erased}}
    witness = {'kind': 'event', 'identity': evt_ref('other'), 'subject': kept, 'signature': 'a' * 64}
    correction = _decision(conn, 1, [('winner', kept, None, capture), ('target', None, None, [erased, kept])],
                           reason=f'Based on {erased}.', described=True, incoming=[{**witness, 'subject': erased}, witness])
    erase(conn, {erased}, set())
    rows = read_rows(conn, correction)
    assert rows.operation['reason'] == f'Based on {ERASED_REFERENCE_TEXT}.'
    assert json.loads(rows.operation['incoming_before']) == [witness]
    assert json.loads(rows.slots[0]['preimage']) == {
        'linked_memory_ids': [kept], 'superseded_by': None, 'succession': {'state': 'unavailable'},
        'erased_references': ['superseded_by'], 'authors': [{'model': erased}], 'provenance': {'kept_verbatim': erased}}
    assert json.loads(rows.slots[1]['preimage']) == [kept]
    assert not list(conn.execute('SELECT 1 FROM durable_reference_index WHERE target_id=?', (erased,)))


def test_subject_removal_forgets_the_readoption_and_unknown_slots_cannot_keep_an_empty_decision():
    conn = tables()
    subject, later = mem_ref('adopted'), mem_ref('rest-of-path')
    adopt = _decision(conn, 1, [('path', subject, 'a' * 64, {}), ('path', later, 'b' * 64, {})], readopt=True)
    old = _decision(conn, 2, [('target', subject, None, None), ('winner', None, None, None)])
    surviving = _decision(conn, 3, [('target', later, None, None)])
    conn.commit()
    before = _dump(conn)
    conn.execute("CREATE TEMP TRIGGER refuse_deletion BEFORE DELETE ON correction_operations"
                 " WHEN OLD.operation_key=2 BEGIN SELECT RAISE(ABORT, 'interrupted'); END")
    with pytest.raises(sqlite3.IntegrityError, match='interrupted'), conn:
        erase(conn, {subject}, {(subject, 'a' * 64)})
    assert _dump(conn) == before
    conn.execute('DROP TRIGGER refuse_deletion')
    with conn:
        erase(conn, {subject}, {(subject, 'a' * 64)})
    assert read_rows(conn, adopt) is None and read_rows(conn, old) is None
    assert read_rows(conn, surviving).slots[0]['memory_id'] == later
    assert {row[0] for row in conn.execute('SELECT owner_id FROM durable_reference_index')} == {'3'}


def test_forgetting_the_winner_drops_its_effects_and_inverse_evidence_while_the_target_keeps_the_decision():
    conn = tables()
    target, winner = mem_ref('target'), mem_ref('winner')
    decision = _decision(conn, 1, [('target', target, 'a' * 64, None), ('winner', winner, 'b' * 64, None)],
                         reason='The policies were combined.', incoming=[{'subject': target}], described=True)
    conn.execute('INSERT INTO correction_cancellations(operation_key, decided_at, attribution, anchor_rowid,'
                 " anchor_step) VALUES (1, ?, '{}', 2, 0)", (format_time(NOW),))
    conn.execute('INSERT INTO correction_effects(effect_id, operation_key, ordinal) VALUES (?, 1, 0)', (evt_ref('add'),))
    conn.execute('INSERT INTO correction_effects(effect_id, cancellation_key, ordinal) VALUES (?, 1, 0)',
                 (evt_ref('undo'),))
    erase(conn, set(), {(winner, 'b' * 64)})
    rows = read_rows(conn, decision)
    assert rows.operation['reason'] == 'The policies were combined.'
    assert json.loads(rows.operation['incoming_before']) == []
    assert rows.slots[1]['identity_state'] == rows.slots[1]['instance_state'] == 'erased'
    assert rows.effects == rows.compensating == () and rows.cancellation is not None
    erase(conn, {target}, set())
    assert read_rows(conn, decision) is None
    assert not list(conn.execute('SELECT 1 FROM correction_cancellations'))


def test_erasing_one_memory_does_the_same_work_beside_unrelated_decisions():
    conn = tables()
    subject, retained = mem_ref('erased'), mem_ref('retained')
    _decision(conn, 1, [('target', subject, 'a' * 64, None), ('winner', retained, 'b' * 64, None)])
    _decision(conn, 2, [('target', retained, 'b' * 64, [subject])], reason=subject)

    def steps():
        count = 0

        def progressed():
            nonlocal count
            count += 1
            return 0

        conn.execute('SAVEPOINT trial')
        conn.set_progress_handler(progressed, 1)
        try:
            erase(conn, {subject}, {(subject, 'a' * 64)})
        finally:
            conn.set_progress_handler(None, 0)
            conn.execute('ROLLBACK TO trial')
            conn.execute('RELEASE trial')
        return count

    measured = []
    for start, end in [(3, 11), (11, 35)]:
        for number in range(start, end):
            _decision(conn, number, [('target', mem_ref(str(number)), None, None)])
        steps()
        measured.append(steps())
    assert measured[0] == measured[1]


def _replace(store, target, winner, at):
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at, expected_revisions=reviewed_revisions(store, target.id, winner=winner)),
        replacement=Replacement(winner))['correction_id']


@pytest.mark.parametrize('undo_first', [False, True])
@pytest.mark.usefixtures('canonical_store_authority')
def test_losing_a_target_keeps_the_date_the_replacement_currently_carries(store, undo_first):
    old, middle, current, last = [
        store.remember(label, now=NOW - timedelta(days=days)).record
        for label, days in [('Older wording.', 60), ('Middle wording.', 10), ('Current wording.', 3), ('Last wording.', 1)]]
    first = _replace(store, old, middle, NOW)
    second = _replace(store, store.get(middle.id), current, NOW + timedelta(minutes=1))
    third = _replace(store, store.get(current.id), last, NOW + timedelta(minutes=2))
    if undo_first:
        revert_correction(store, first, now=NOW + timedelta(minutes=3))
    _events, conn = copied_history(store)
    expected = format_time(middle.created_at if undo_first else old.created_at)
    assert store.get(current.id).correction_dates[second] == expected
    # A correction stores the date it carries, and an undo works out again the dates carried on from it.
    assert read_operation(conn, second).carried_date == expected
    erase(conn, {middle.id}, {(middle.id, middle.incarnation_id)})
    assert read_operation(conn, second).carried_date == expected
    erase(conn, {old.id}, {(old.id, old.incarnation_id)})
    assert read_operation(conn, second).carried_date == expected
    # The last correction kept its own evidence, including a snapshot of the older date.
    # Working its date out again reads the date the middle correction keeps.
    assert read_operation(conn, third).carried_date == expected
    assert format_time(carried_dates(conn, recompute=frozenset({third}))(third, None)) == expected
