"""The memories a stored decision names, by its rows, are the ones its timeline entries name.

These cover entries as forgetting leaves them, names only the rows hold, and a retirement no recorded decision
explains.
"""
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from daecore.memory.canonical import correction_references
from daecore.memory.canonical.correction_erasure import erase
from daecore.memory.canonical.correction_references import index_names, named_by, reference_rows
from daecore.memory.canonical.correction_row_data import OperationRows, RouteEvidence, read_rows
from daecore.memory.correction import (
    CorrectionDependencyError,
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.succession import SuccessionEndpoint
from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.stored_corrections import copied_history, forget, tables

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 16, tzinfo=UTC)


def _correct(store, target, winner, *, created=False, at=NOW):
    replacement = (Replacement(winner, created=True, activate=True) if created else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)['correction_id']


@pytest.mark.parametrize('lose_anchor', [False, True])
def test_forget_scrubs_a_decision_reason_with_or_without_its_describing_entry(store, lose_anchor):
    mentioned, first, second, winner = [store.remember(body, now=NOW).record for body in
                                        ('Reason source.', 'Earlier rule.', 'Another rule.', 'Combined rule.')]
    targets = [first.id, second.id]
    reason = f'Combined on the advice of {mentioned.id}.'
    decision = merge_records(store, targets, CorrectionRequest(
        reason=reason, now=NOW, expected_revisions=reviewed_revisions(store, targets, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    anchor = store.database.correction_history(decision).operation().recorded_on
    if lose_anchor:
        forget(store, store.get(anchor), NOW)
    conn = store.database._connection()
    rows = read_rows(conn, decision, entries=True)
    assert (rows.operation['anchor_event_id'] in rows.entries) is (not lose_anchor)
    assert rows.operation['reason'] == reason
    key = str(rows.operation['operation_key'])

    def indexed():
        return {r[0] for r in conn.execute("SELECT owner FROM durable_reference_index WHERE owner_kind='operation' "
                                          "AND owner_id=? AND target_id=?", (key, mentioned.id))}

    assert indexed() == {'structure', 'written'}
    forget(store, mentioned, NOW)
    assert read_rows(conn, decision).operation['reason'] == 'Combined on the advice of [erased-memory-reference].'
    assert indexed() == set()


def test_forget_finds_a_link_only_the_winner_capture_holds_and_preserves_attribution(store):
    author, origin = mem_ref('author label'), mem_ref('origin label')
    writer = MemoryAuthor(client=author, workspace_id=origin)
    attribution = {'authors': [{'client': author, 'model': None, 'session': None, 'action': 'authored',
                                'at': NOW.isoformat()}]}
    winner = store.remember('Current wording.', now=NOW, metadata=attribution).record
    store.remember(winner.content, now=NOW, author=writer)
    prior, target = [store.remember(body, now=NOW, author=writer, metadata=attribution).record for body in
                     ('Old wording.', 'Separate wording.')]
    _correct(store, prior, winner)
    decision = _correct(store, target, winner)
    conn = store.database._connection()
    rows = read_rows(conn, decision, entries=True)
    assert prior.id not in {slot['memory_id'] for slot in rows.slots}
    assert prior.id not in rows.operation['reason']

    def state():
        return store.database.correction_history(decision).operation().winner.preimage

    before = state()
    assert before['linked_memory_ids'] == [prior.id]
    assert any(item['client'] == author for item in before['authors'])
    assert origin in before['provenance']['corroboration_origins']
    index = {tuple(row) for row in conn.execute(
        "SELECT owner,target_id,target_incarnation_id FROM durable_reference_index WHERE owner_kind='operation' "
        "AND owner_id=?", (str(rows.operation['operation_key']),))}
    assert ('succession', winner.id, winner.incarnation_id) in index
    assert ('structure', prior.id, '') in index
    assert {m for _, m, _ in index}.isdisjoint({author, origin})
    anchor = next(h for h in named_by(rows) if h.entry_id == rows.operation['anchor_event_id'])
    assert ('succession', winner.id, winner.incarnation_id) in anchor.reference_rows()
    assert not anchor.signatures(author) and not anchor.signatures(origin)
    forget(store, prior, NOW)
    after = state()
    assert after['linked_memory_ids'] == []
    assert (after['authors'], after['provenance']) == (before['authors'], before['provenance'])


@pytest.mark.parametrize('later_reference', [False, True])
def test_reopening_saves_the_prior_history_fingerprint_and_undo_names_only_later_work(store, later_reference):
    original, sibling, later, independent = [store.remember(body, now=NOW).record for body in
                                             ('Original.', 'Companion.', 'Successor.', 'Independent.')]
    targets = [original.id, sibling.id]
    earlier = merge_records(store, targets, CorrectionRequest(
        reason='Combine these rules.', now=NOW, expected_revisions=reviewed_revisions(store, targets, winner=later),
    ), replacement=Replacement(later))['correction_id']
    operation = store.database.correction_history(earlier).operation()
    assert operation.recorded_on == original.id
    sibling_entry = next(part.event_id for part in operation.targets if part.memory_id == sibling.id)
    reopening = _correct(store, later, original, at=NOW + timedelta(seconds=1))
    saved = store.database.correction_history(reopening).operation().incoming_before
    signature = sha256(f'metadata\0recorded_on\0{original.id}'.encode()).hexdigest()
    assert {'kind': 'event', 'identity': sibling_entry, 'subject': sibling.id, 'signature': signature} in saved
    if later_reference:
        # Only the written-link parser can resolve this encoded destination.
        link = original.id.replace('mem_', '%6dem_')
        supersede_record(store, independent.id, CorrectionRequest(
            reason=f'Now follows [the original]({link}).', now=NOW + timedelta(seconds=2),
            expected_revisions=reviewed_revisions(store, independent.id)))
        with pytest.raises(CorrectionDependencyError) as refusal:
            revert_correction(store, reopening, now=NOW + timedelta(seconds=3))
        assert refusal.value.dependents == (('history', independent.id),)
        assert store.get(original.id).is_current
    else:
        revert_correction(store, reopening, now=NOW + timedelta(seconds=3))
        assert not store.get(original.id).is_current and store.get(later.id).is_current


def test_saved_dependency_fingerprints_pin_the_decision_field_paths(monkeypatch):
    def endpoint(label, digit):
        return SuccessionEndpoint('successor', mem_ref(label), digit * 64).to_dict()

    def participant(role, prior):
        return dict(role=role, ordinal=0, memory_id=mem_ref(role), incarnation_id='a' * 64,
                    preimage=json.dumps({'succession': prior}), route_evidence=None, entry_id=None, undo_entry_id=None)

    target_route, prior_route, written_route = (endpoint(label, digit) for label, digit in
                                                (('captured', '1'), ('winner prior', '2'), ('recorded', '3')))
    target = {**participant('target', target_route), 'entry_id': 'anchor', 'undo_entry_id': 'undo',
              'route_evidence': json.dumps({'basis': 'forgotten', 'route': written_route})}
    winner = participant('winner', prior_route)
    witness = {'kind': 'event', 'identity': evt_ref('dependency'), 'subject': mem_ref('holder'), 'signature': 'd' * 64}
    row = dict(public_id='anchor', kind='replace', reason=None, anchor_event_id='anchor',
               incoming_before=json.dumps([witness]), disposition='reused_current')
    rows = OperationRows(operation=row, slots=(target, winner), effects=('assertion',), cancellation=None,
                         compensating=(), entries={key: {'event_type': kind} for key, kind in
                                                   [('anchor', 'superseded'), ('undo', 'canceled_correction'),
                                                    ('assertion', 'reaffirmed')]})
    anchor, undo, assertion = named_by(rows)
    adoption, = named_by(replace(rows, operation={**row, 'kind': 'readopt'},
                                 slots=(target, {**winner, 'memory_id': None, 'ordinal': 1})))
    missing_target, separate_route, missing_description = named_by(replace(rows, entries={}))
    unknown, *_ = named_by(replace(rows, operation={**row, 'kind': 'unknown'}))
    raw_views = []
    index_view = correction_references.indexed_reference_rows

    def observe(payload, *, event):
        raw_views.append(payload)
        return index_view(payload, event=event)

    monkeypatch.setattr(correction_references, 'indexed_reference_rows', observe)
    reference_rows(rows)

    def paths(value, path):
        if isinstance(value, dict) and value:
            return {p for key, part in value.items() for p in paths(part, f'{path}.{key}' if path else key)}
        if isinstance(value, list) and value:
            return {p for item in value for p in paths(item, path + '[]')}
        return {path}

    def check(view, expected):
        assert paths(view, '') == {'event_type', 'reason'} | expected, (
            'Saved dependency fingerprints depend on these field paths.')

    def endpoint_paths(prefix):
        return {f'{prefix}.{field}' for field in ('state', 'target_id', 'target_incarnation_id')}

    def description(targets, winner_state):
        incoming = {'metadata.description.incoming_before[].' + key for key in ('kind', 'identity', 'subject', 'signature')}
        return incoming | {targets} | winner_state

    winner_fields = {'metadata.winner_id', 'metadata.winner_incarnation_id'}
    capture = endpoint_paths('metadata.captured_state.succession')
    target_fields = {'metadata.target_id', 'metadata.recorded_on'} | winner_fields | capture
    route_fields = endpoint_paths('metadata.erasure_succession')
    described = description('metadata.description.target_ids[]', endpoint_paths('metadata.description.winner_before.succession'))
    check(anchor.naming, target_fields | route_fields | described)
    check(undo.naming, {'metadata.target_id', 'metadata.recorded_on', 'metadata.winner_id',
                        'metadata.restored_state.invalid_at', 'metadata.restored_state.closed_by',
                        'metadata.restored_state.superseded_by'} | endpoint_paths('metadata.restored_state.succession'))
    check(assertion.naming, {'metadata.recorded_on'})
    check(adoption.naming, {'metadata.path[].id', 'metadata.path[].incarnation_id', 'metadata.path[].erased'}
          | endpoint_paths('metadata.path[].succession'))
    check(missing_target.naming, target_fields)
    check(separate_route.naming, route_fields)
    check(missing_description.naming, winner_fields | described)
    check(unknown.naming, {'metadata'})
    raw_description, raw_target, raw_winner = raw_views
    check(raw_description, description('metadata.description.target_ids', {'metadata.description.winner_before'}))
    check(raw_target, winner_fields | capture | route_fields | {'route_evidence.basis'} | endpoint_paths('route_evidence.route'))
    check(raw_winner, winner_fields | capture)
    for route in (target_route, prior_route, written_route):
        assert ('succession', route['target_id'], route['target_incarnation_id']) in anchor.reference_rows()
    assert ('succession', target_route['target_id'], target_route['target_incarnation_id']) in undo.reference_rows()


def test_a_reason_kept_only_on_a_surviving_replacement_still_explains_an_undo_blocker(store):
    old = store.remember('First rule.', now=NOW).record
    new = store.remember('Revised first rule.', now=NOW, _pending_winner_for=old.id).record
    first = _correct(store, old, new, created=True)
    target, survivor = [store.remember(text, now=NOW).record for text in ('Second rule.', 'Revised second rule.')]
    supersede_record(store, target.id, CorrectionRequest(
        reason='The second rule follows ' + new.id, now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=survivor)), replacement=Replacement(survivor))
    forget(store, target, NOW)
    with pytest.raises(CorrectionDependencyError) as refused:
        revert_correction(store, first, now=NOW + timedelta(days=2))
    assert ('history', survivor.id) in refused.value.dependents
    assert store.get(new.id).is_current


def test_a_conflict_in_a_replacements_earlier_history_refuses_the_whole_new_correction(store):
    old, winner, fresh = [store.remember(text, now=NOW).record for text in ('A rule.', 'Replacement.', 'Other rule.')]
    first = _correct(store, old, winner)
    conn = store.database._connection()
    conn.execute("UPDATE correction_participants SET preimage='{}' WHERE role='target' AND memory_id=?", (old.id,))
    conn.commit()
    before = [row.event_id for row in store.list_events()]
    with pytest.raises(ValueError, match=first):
        _correct(store, fresh, winner)
    assert store.get(fresh.id).is_current and [row.event_id for row in store.list_events()] == before
    unrelated = store.remember('Unrelated policy.', now=NOW).record
    supersede_record(store, unrelated.id, CorrectionRequest(
        reason='Expired.', now=NOW, expected_revisions=reviewed_revisions(store, unrelated.id)))
    assert not store.get(unrelated.id).is_current


def test_a_route_forgetting_recorded_is_named_by_the_entry_that_still_closes_its_memory(store):
    first, middle, last = (store.remember(body, now=NOW).record
                           for body in ('The first policy.', 'The second policy.', 'The third policy.'))
    earlier = _correct(store, first, middle)
    _correct(store, middle, last, at=NOW + timedelta(seconds=1))
    # The second policy alone leaves; a forget request would take the first with it, as its earlier wording.
    middle = store.get(middle.id)
    store.database.commit_erasure({middle.id: middle.incarnation_id})
    events, conn = copied_history(store)
    assert sum(event.event_type is MemoryEventType.SUPERSEDED for event in events) == 1
    assert store.get(first.id).succession == SuccessionEndpoint('successor', last.id, last.incarnation_id)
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
    events, conn = copied_history(store)
    described_on = next(event.record_id for event in events if event.event_type is MemoryEventType.SUPERSEDED)
    other = next(target for target in targets if target.id != described_on)
    whole = reference_rows(read_rows(conn, merged, entries=True))
    # Forget the memory that held the original description. The surviving participants still share the decision.
    gone = next(target for target in targets if target.id == described_on)
    erase(conn, {gone.id}, {(gone.id, gone.incarnation_id)})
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
    _events, conn = copied_history(store)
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


@pytest.mark.parametrize('basis', ['recorded', 'forgotten'])
def test_an_old_retirement_notice_names_only_the_evidence_it_carried(basis):
    memory, named, entry = mem_ref('retired'), mem_ref('named'), evt_ref('notice')
    route = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'b' * 64)
    rows = OperationRows(
        operation={'operation_key': 7, 'public_id': None, 'kind': 'unknown', 'description': 'kept',
                   'inventory': 'known', 'decision_at': '2026-06-11T00:00:00Z', 'reason': f'Replaced by {named}.',
                   'attribution': '{}', 'disposition': 'unknown', 'anchor_event_id': None, 'incoming_before': None,
                   'assertion': None, 'carried_date': None, 'anchor_rowid': 1, 'anchor_step': 0},
        slots=({'slot_key': 0, 'role': 'target', 'ordinal': 0, 'identity_state': 'known', 'memory_id': memory,
                'instance_state': 'unknown', 'incarnation_id': None, 'preimage': None, 'entry_id': entry,
                'undo_entry_id': None, 'route_evidence': RouteEvidence(basis, route).to_json()},),
        cancellation=None, effects=(), compensating=(),
        entries={entry: {'event_id': entry, 'rowid': 1, 'event_type': 'superseded', 'record_id': memory,
                         'created_at': '2026-06-11T00:00:00Z'}})
    holders = named_by(rows)
    (kept,) = [holder for holder in holders if holder.entry_id == entry]
    assert {target for _owner, target, _instance in kept.reference_rows()} == {named}
    assert not kept.signatures(route.target_id)
    assert kept.signatures(named) and not kept.signatures(memory)
    # The route belongs to the stored slot independently of the notice.
    alone = {row for holder in holders if holder.entry_id is None for row in holder.reference_rows()}
    assert ('succession', route.target_id, 'b' * 64) in alone
    assert ('structure', memory, '') in alone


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


def test_the_index_holds_a_decision_s_names_under_its_key_and_nothing_a_decision_cannot_own(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _correct(store, target, winner)
    _events, conn = copied_history(store)
    (key,) = (row[0] for row in conn.execute('SELECT operation_key FROM correction_operations'))
    index_names(conn, key)
    held = {tuple(row) for row in conn.execute(
        'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id FROM durable_reference_index')}
    assert held == {('operation', str(key), *named)
                    for named in reference_rows(read_rows(conn, correction, entries=True))}
    assert ('operation', str(key), 'succession', winner.id, winner.incarnation_id) in held
    # Writing again changes nothing, and a decision the rows no longer hold keeps no names.
    index_names(conn, key)
    assert conn.execute('SELECT COUNT(*) FROM durable_reference_index').fetchone()[0] == len(held)
    for invalid_key in (0, -key):
        with pytest.raises(sqlite3.IntegrityError, match='operation_key > 0'):
            conn.execute('UPDATE correction_operations SET operation_key = ? WHERE operation_key = ?', (invalid_key, key))
    for table in ('correction_effects', 'correction_participants', 'correction_operations'):
        conn.execute(f'DELETE FROM {table}')
    index_names(conn, key)
    assert conn.execute('SELECT COUNT(*) FROM durable_reference_index').fetchone()[0] == 0
    # A decision is named by its key and cites nothing.
    insert = ('INSERT INTO durable_reference_index(owner_kind, owner_id, owner, target_id, target_incarnation_id)'
              " VALUES ('operation', ?, ?, ?, '')")
    # Its key has one spelling, so writing a decision's names again always replaces every row it had.
    other_spellings = [f'0{key}', f'+{key}', f' {key}', f'{key}.0', '0', f'-{key}', '9' * 30, '']
    for owner_id, owner in ((correction, 'structure'), (str(key), 'body'),
                            *((spelling, 'structure') for spelling in other_spellings)):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert, (owner_id, owner, target.id))


def test_writing_one_decision_s_names_again_leaves_every_other_decision_s_as_they_were(store):
    pairs = [[store.remember(f'The {age} policy on {subject}.', now=NOW).record for age in ('earlier', 'current')]
             for subject in ('ports', 'hosts')]
    changed, _other = (_correct(store, target, winner) for target, winner in pairs)
    _events, conn = copied_history(store)
    # A decision without a public id that names one memory, and a readoption that names none.
    conn.execute(
        'INSERT INTO correction_operations(operation_key, kind, description, inventory, reason, attribution,'
        " disposition) VALUES (70, 'unknown', 'unknown', 'unknown', ?, '{}', 'unknown')",
        (f'Replaced by {mem_ref("named")}.',))
    conn.execute(
        'INSERT INTO correction_operations(operation_key, public_id, kind, description, inventory, reason,'
        " attribution, disposition, assertion) VALUES (71, ?, 'readopt', 'kept', 'known', 'Applies again.', '{}',"
        " 'none', '{}')", (evt_ref('adoption'),))
    keys = [row[0] for row in conn.execute('SELECT operation_key FROM correction_operations')]
    for key in keys:
        index_names(conn, key)

    def held():
        return {tuple(row) for row in conn.execute(
            'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id FROM durable_reference_index')}

    before = held()
    assert ('operation', '70', 'written', mem_ref('named'), '') in before
    assert not any(owner_id == '71' for _kind, owner_id, *_named in before)
    # One decision's reason comes to name another memory; only its own rows change.
    (key,) = (row[0] for row in conn.execute(
        'SELECT operation_key FROM correction_operations WHERE public_id = ?', (changed,)))
    conn.execute('UPDATE correction_operations SET reason = ? WHERE operation_key = ?',
                 (f'The policy changed; see {mem_ref("later")}.', key))
    index_names(conn, key)
    after = held()
    assert after - before == {('operation', str(key), owner, mem_ref('later'), '')
                              for owner in ('structure', 'written')}
    assert not before - after
    conn.execute('UPDATE correction_operations SET reason = ? WHERE operation_key = ?', ('The policy changed.', key))
    index_names(conn, key)
    assert held() == before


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
