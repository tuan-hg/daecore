"""The memories a stored decision names, by its rows, are the ones its timeline entries name.

The tests of every stored read compare each entry's names both ways after every write. These cover what those
stores do not reach: entries as forgetting leaves them, names only the rows hold, and a retirement no recorded
decision explains.
"""
import json
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.correction_references import named_by, reference_rows
from daecore.memory.canonical.correction_rows import (
    OperationRows,
    RouteEvidence,
    erase_instances,
    read_rows,
)
from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.succession import SuccessionEndpoint
from tests._helpers.correction_conversion import (
    UNDONE_SHAPES,
    converted,
    forget,
    tables,
    undone_then_described_memory_forgotten,
)
from tests._helpers.correction_names import names_agree
from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 16, tzinfo=UTC)


def _correct(store, target, winner, *, created=False, at=NOW):
    replacement = (Replacement(winner, created=True, activate=True) if created else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)['correction_id']


@pytest.mark.parametrize('shape', UNDONE_SHAPES)
def test_an_undone_correction_names_the_same_memories_after_its_describing_memory_is_forgotten(store, shape):
    undone_then_described_memory_forgotten(store, shape, now=NOW)
    events, conn = converted(store)
    compared = names_agree(conn, events)
    # The undo's entry on the replacement is left, and for a reopening the assertion that reopened it.
    assert compared[MemoryEventType.CORRECTION_REVERTED.value] >= 1
    assert compared[MemoryEventType.REAFFIRMED.value] == 1


def test_a_route_forgetting_recorded_is_named_by_the_entry_that_still_closes_its_memory(store):
    first, middle, last = (store.remember(body, now=NOW).record
                           for body in ('The first policy.', 'The second policy.', 'The third policy.'))
    earlier = _correct(store, first, middle)
    _correct(store, middle, last, at=NOW + timedelta(seconds=1))
    # The second policy alone leaves; a forget request would take the first with it, as its earlier wording.
    middle = store.get(middle.id)
    store.database.commit_erasure({middle.id: middle.incarnation_id})
    events, conn = converted(store)
    assert names_agree(conn, events)[MemoryEventType.SUPERSEDED.value] == 1
    # The first policy now leads to the third: its closing entry names it, by exact instance too.
    (holder,) = named_by(read_rows(conn, earlier, entries=True))
    assert holder.entry_id is not None and holder.memory_id == first.id
    assert {('structure', last.id, ''), ('succession', last.id, last.incarnation_id)} <= holder.reference_rows()
    assert holder.signatures(last.id) and not holder.signatures(middle.id)


def test_names_no_kept_entry_carries_are_held_by_the_rows_alone(store):
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('Use port 3003.', now=NOW).record
    ids = [target.id for target in targets]
    merged = merge_records(store, ids, CorrectionRequest(
        reason=f'One port for both; see {winner.id}.', now=NOW,
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    events, conn = converted(store)
    described_on = next(event.record_id for event in events if event.event_type is MemoryEventType.SUPERSEDED)
    other = next(target for target in targets if target.id != described_on)
    whole = reference_rows(read_rows(conn, merged, entries=True))
    # The memory whose entry describes the decision leaves; the rows keep the description, as they will.
    gone = next(target for target in targets if target.id == described_on)
    erase_instances(conn, {gone.id: gone.incarnation_id})
    conn.execute('DELETE FROM events WHERE record_id = ?', (gone.id,))
    rows = read_rows(conn, merged, entries=True)
    holders = named_by(rows)
    kept = [holder for holder in holders if holder.entry_id is not None]
    alone = [holder for holder in holders if holder.entry_id is None]
    # The other target's entry and the assertion on the replacement no longer name the describing memory.
    assert {holder.memory_id for holder in kept} == {other.id, winner.id}
    assert not any(holder.signatures(gone.id) for holder in kept)
    # The rows alone hold what the description named: every target left and the replacement, with its instance.
    (described,) = alone
    assert {('structure', other.id, ''), ('structure', winner.id, ''),
            ('succession', winner.id, winner.incarnation_id)} <= described.reference_rows()
    # No entry carries those names, so nothing can have relied on them being there.
    assert described.signatures(winner.id) == described.signatures(other.id) == set()
    assert reference_rows(rows) == {row for row in whole if row[1] != gone.id}
    # A route recorded for a target without an entry carrying it is the rows' own too.
    route = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'a' * 64)
    conn.execute('UPDATE correction_participants SET route_evidence = ? WHERE memory_id = ?',
                 (RouteEvidence('recorded', route).to_json(), other.id))
    recorded = [holder for holder in named_by(read_rows(conn, merged, entries=True))
                if ('succession', mem_ref('elsewhere'), 'a' * 64) in holder.reference_rows()]
    assert [holder.entry_id for holder in recorded] == [None]


def test_rows_that_would_not_prove_still_give_every_name_that_can_be_read(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _correct(store, target, winner)
    _events, conn = converted(store)
    # A stored route that does not read as one: a successor without its instance.
    conn.execute('UPDATE correction_participants SET route_evidence = ? WHERE memory_id = ?',
                 (json.dumps({'basis': 'recorded', 'route': {'state': 'successor', 'target_id': mem_ref('elsewhere')}}),
                  target.id))
    # A captured state naming a memory, on a target whose entry the timeline no longer holds.
    conn.execute("UPDATE correction_participants SET preimage = json_set(preimage, '$.superseded_by', ?)"
                 ' WHERE memory_id = ?', (mem_ref('captured'), target.id))
    conn.execute("DELETE FROM events WHERE record_id = ? AND event_type = 'superseded'", (target.id,))
    holders = named_by(read_rows(conn, correction, entries=True))
    named = {(owner, memory) for holder in holders for owner, memory, _instance in holder.reference_rows()}
    assert {('structure', target.id), ('structure', winner.id), ('structure', mem_ref('elsewhere')),
            ('structure', mem_ref('captured'))} <= named
    # The route gives no exact instance, and what the lost entry carried is the rows' own now.
    assert not any(owner == 'succession' and memory == mem_ref('elsewhere') for owner, memory in named)
    assert all(holder.entry_id is None for holder in holders
               if any(memory == mem_ref('captured') for _owner, memory, _instance in holder.reference_rows()))
    # A readoption whose rows hold no path still names what its reason names.
    emptied = OperationRows(
        operation={'operation_key': 3, 'public_id': evt_ref('adoption'), 'kind': 'readopt', 'reason':
                   f'Applies again; see {winner.id}.'},
        slots=(), cancellation=None, effects=(), compensating=(), entries={})
    assert {memory for _owner, memory, _instance in reference_rows(emptied)} == {winner.id}
    (holder,) = named_by(emptied)
    assert holder.entry_id is None and holder.memory_id is None
    assert ('structure', winner.id, '') in holder.reference_rows()
    assert not holder.signatures(winner.id)


def test_a_participant_the_decision_has_no_place_for_is_still_named():
    def slot(key, role, memory, *, instance=None, captured=None, ordinal=None):
        return {'slot_key': key, 'role': role, 'ordinal': key if ordinal is None else ordinal,
                'identity_state': 'known', 'memory_id': memory,
                'instance_state': 'known' if instance else 'unknown', 'incarnation_id': instance,
                'preimage': json.dumps(captured) if captured is not None else None, 'entry_id': None,
                'undo_entry_id': None, 'route_evidence': None}

    target, first, second, led_to, passed = (mem_ref(name) for name in ('target', 'first', 'second', 'led', 'passed'))
    # Rows no writer makes and no proof accepts: two replacements and a path member on one correction.
    rows = OperationRows(
        operation={'operation_key': 5, 'public_id': None, 'kind': 'replace', 'reason': None, 'anchor_event_id': None,
                   'incoming_before': None, 'disposition': 'reused_current'},
        slots=(slot(0, 'target', target), slot(1, 'winner', first, instance='c' * 64),
               slot(2, 'winner', second, instance='d' * 64, captured={'superseded_by': led_to}),
               slot(3, 'path', passed)),
        cancellation=None, effects=(), compensating=(), entries={})
    named = reference_rows(rows)
    assert {('structure', target, ''), ('structure', first, ''), ('succession', first, 'c' * 64),
            ('structure', second, ''), ('succession', second, 'd' * 64), ('structure', led_to, ''),
            ('structure', passed, '')} <= named
    # No entry carries the names of a participant without a place, so they give no fingerprints.
    assert not any(holder.signatures(second) or holder.signatures(led_to) or holder.signatures(passed)
                   for holder in named_by(rows))
    # A readoption holding a slot without a place in its path still names the rest of the path.
    adoption = OperationRows(
        operation={'operation_key': 6, 'public_id': evt_ref('adoption'), 'kind': 'readopt', 'reason': None},
        slots=(slot(0, 'path', passed), {**slot(1, 'target', None), 'ordinal': None, 'identity_state': 'erased'}),
        cancellation=None, effects=(), compensating=(), entries={})
    assert ('structure', passed, '') in reference_rows(adoption)


def test_the_entry_of_a_retirement_no_decision_explains_names_only_what_its_reason_names():
    memory, named, entry = mem_ref('retired'), mem_ref('named'), evt_ref('notice')
    route = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'b' * 64)
    rows = OperationRows(
        operation={'operation_key': 7, 'public_id': None, 'kind': 'unknown', 'description': 'kept',
                   'inventory': 'known', 'decision_at': '2026-06-11T00:00:00Z', 'reason': f'Replaced by {named}.',
                   'attribution': '{}', 'disposition': 'unknown', 'anchor_event_id': None, 'incoming_before': None,
                   'assertion': None, 'carried_date': None, 'anchor_rowid': 1, 'anchor_step': 0},
        slots=({'slot_key': 0, 'role': 'target', 'ordinal': 0, 'identity_state': 'known', 'memory_id': memory,
                'instance_state': 'unknown', 'incarnation_id': None, 'preimage': None, 'entry_id': entry,
                'undo_entry_id': None, 'route_evidence': RouteEvidence('recorded', route).to_json()},),
        cancellation=None, effects=(), compensating=(),
        entries={entry: {'event_id': entry, 'rowid': 1, 'event_type': 'superseded', 'record_id': memory,
                         'created_at': '2026-06-11T00:00:00Z'}})
    holders = named_by(rows)
    (kept,) = [holder for holder in holders if holder.entry_id == entry]
    # Its entry never named its own memory or a replacement: only the memory its reason spells.
    assert {target for _owner, target, _instance in kept.reference_rows()} == {named}
    assert kept.signatures(named) and not kept.signatures(memory)
    # The recorded route and the memory itself are the rows' own names.
    alone = {row for holder in holders if holder.entry_id is None for row in holder.reference_rows()}
    assert {('succession', route.target_id, 'b' * 64), ('structure', memory, '')} <= alone


@pytest.mark.parametrize('kind,role', [('replace', 'target'), ('readopt', 'path')])
def test_erasure_discovers_captured_names_without_relying_on_a_subject_or_entry(kind, role):
    named, protected = mem_ref('structural'), mem_ref('author')
    capture = ([named] if kind == 'readopt' else
               {'superseded_by': named, 'authors': [{'model': protected}], 'provenance': {'label': protected}})
    conn = tables()
    adoption = kind == 'readopt'
    public_id = evt_ref('readopt') if adoption else corr_ref('replace')
    conn.execute('INSERT INTO correction_operations(operation_key, public_id, kind, description, inventory,'
                 " attribution, disposition, assertion) VALUES (4, ?, ?, ?, 'known', '{}', 'unknown', ?)",
                 (public_id, kind, 'kept' if adoption else 'unknown', '{}' if adoption else None))
    conn.execute('INSERT INTO correction_participants(operation_key, slot_key, ordinal, role, identity_state,'
                 " instance_state, preimage) VALUES (4, 0, 0, ?, 'unknown', 'unknown', ?)", (role, json.dumps(capture)))
    assert reference_rows(read_rows(conn, public_id)) == {('structure', named, '')}


@pytest.mark.parametrize('forgotten', [False, True])
def test_a_reused_replacement_s_undo_does_not_hold_back_the_undo_of_the_correction_that_retired_it(store, forgotten):
    """An undo's entry on a replacement its correction reused records what the replacement had since become, here
    the memory a later correction replaced it with. The earlier correction's rows do not hold that state; this is
    the case that state could matter in, and it does not: the later correction can be undone either way."""
    target = store.remember('The first policy.', now=NOW).record
    reused = store.remember('The second policy.', now=NOW).record
    earlier = _correct(store, target, reused)
    created = store.remember('The third policy.', _pending_winner_for=reused.id, now=NOW).record
    later = _correct(store, reused, created, created=True, at=NOW + timedelta(seconds=1))
    revert_correction(store, earlier, now=NOW + timedelta(seconds=2))
    if forgotten:
        forget(store, target, NOW + timedelta(seconds=3))
    revert_correction(store, later, now=NOW + timedelta(seconds=4))
    assert store.get(reused.id).is_current and store.get(created.id) is None
