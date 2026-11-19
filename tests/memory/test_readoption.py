"""Deliberate adoption preserves retained wording and the gap in its use."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
from daecore.memory.canonical.errors import MemoryRetiredError
from daecore.memory.correction import (
    CorrectionError,
    CurrentReplacementRequiredError,
    revert_correction,
    supersede_record,
)
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.remember import ReadoptionIntent, RememberDisposition
from daecore.memory.records.revisions import MemoryRevisionError
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 1, tzinfo=UTC)


def _retire(store, target, *, winner=None, day=1):
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=NOW + timedelta(days=day),
        expected_revisions=reviewed_revisions(store, target.id, winner=winner),
    ), replacement=Replacement(winner) if winner is not None else None)


def _intent(store, target):
    review = review_retirement(store.database, target.id)
    assert review.token is not None, review.facts
    return ReadoptionIntent(review.token, 'The original policy applies again.')


def _consistent(store, current_ids):
    records = store.list_records(include_inactive=True)
    assert {record.id for record in records if record.is_current} == current_ids
    assert store.database.retirement_conflicts({record.id for record in records}) == set()


def test_isolated_readoption_preserves_dated_context_and_records_a_new_adoption(store):
    source = store.remember('The original configuration is retained.', now=NOW).record
    original = store.remember('Use port 3001.', now=NOW, citations=(CitationInput(source.id),)).record
    annotate_record(store, original.id, content='Verified against the original configuration.', now=NOW,
                    expected_revisions=reviewed_revisions(store, original.id))
    original = store.get(original.id)
    correction = _retire(store, original)
    with pytest.raises(MemoryRetiredError):
        store.remember(original.content, now=NOW + timedelta(days=2))
    prior = store.observe(original.id)
    result = store.remember(original.content, readopt=_intent(store, original), now=NOW + timedelta(days=3))

    assert result.disposition is RememberDisposition.READOPTED
    assert result.record.id == original.id and result.record.incarnation_id == original.incarnation_id
    assert result.record.content == original.content and result.record.created_at == NOW
    assert result.record.citations == original.citations
    assert result.record.metadata['annotations'] == original.metadata['annotations']
    assert result.record.is_current and result.record.closed_by is None and result.record.superseded_by is None
    assert result.memory_revision != prior.memory_revision
    assert result.record.dormancy_basis_event_id == result.adoption_event_id
    adoption = next(event for event in store.list_events() if event.event_id == result.adoption_event_id)
    assert adoption.event_type is MemoryEventType.READOPTED
    assert adoption.reason is None and adoption.metadata == {}
    decision = store.database.readoption(adoption.event_id)
    assert decision.reason == 'The original policy applies again.'
    assert decision.path[0].preimage['closed_by'] == correction['correction_id']
    assert adoption.created_at == NOW + timedelta(days=3)
    assert len(decision.path) == 1
    inspected = inspect_evidence(original.id, store=store, options=InspectionOptions(classifier_installed=False))
    assert inspected['adoption']['event_id'] == result.adoption_event_id
    _consistent(store, {source.id, original.id})


def test_readopting_ancestor_keeps_terminal_retired_and_preserves_its_original_retirement(store):
    a, b, c = [store.remember(body, now=NOW).record for body in ('Port 3001.', 'Port 3002.', 'Port 3003.')]
    _retire(store, a, winner=b)
    _retire(store, b, winner=c, day=2)
    terminal_retirement = _retire(store, c, day=3)
    terminal = store.get(c.id)
    result = store.remember(a.content, readopt=_intent(store, a), now=NOW + timedelta(days=7))

    assert store.get(a.id).is_current and store.get(a.id).superseded_by is None
    assert not store.get(b.id).is_current and store.get(b.id).superseded_by == c.id
    assert not store.get(c.id).is_current and store.get(c.id).superseded_by == a.id
    assert store.get(c.id).invalid_at == terminal.invalid_at
    assert store.get(c.id).closed_by == terminal_retirement['correction_id']
    conn = store.database._connection()
    slots = list(conn.execute(
        'SELECT slot.memory_id,slot.incarnation_id,slot.entry_id,e.event_type,e.record_id FROM correction_participants slot'
        ' JOIN correction_operations op USING(operation_key) JOIN events e ON e.event_id=slot.entry_id'
        " WHERE op.public_id=? AND slot.role='path' ORDER BY slot.ordinal", (result.adoption_event_id,)))
    assert [tuple(row) for row in slots] == [
        (a.id, a.incarnation_id, result.adoption_event_id, 'readopted', a.id),
        (b.id, b.incarnation_id, slots[1][2], 'correction_participant', b.id),
        (c.id, c.incarnation_id, slots[2][2], 'correction_participant', c.id),
    ]
    markers = {row[2] for row in slots[1:]}
    assert len(markers) == 2
    assert not conn.execute("SELECT 1 FROM event_activity a JOIN events e ON e.rowid=a.rowid"
                            " WHERE e.event_id IN (?,?)", tuple(markers)).fetchone()
    _consistent(store, {a.id})
    with pytest.raises(CorrectionError):
        revert_correction(store, terminal_retirement['correction_id'], now=NOW + timedelta(days=8))
    _consistent(store, {a.id})
    store.database.commit_erasure({a.id: a.incarnation_id})
    assert not conn.execute('SELECT 1 FROM correction_operations WHERE public_id=?', (result.adoption_event_id,)).fetchone()
    assert not conn.execute('SELECT 1 FROM events WHERE event_id IN (?,?,?)',
                            (result.adoption_event_id, *markers)).fetchone()
    assert store.get(b.id) is not None and store.get(c.id) is not None
    _consistent(store, set())


@pytest.mark.parametrize('adoptions,erased', [(3, (0,)), (5, (1,)), (5, (0, 1)), (5, (2, 3)), (5, (0, 1, 2, 3))])
def test_repeated_readoption_keeps_honest_history_after_intermediate_erasure(store, adoptions, erased):
    records = [store.remember('Policy ' + letter, now=NOW).record for letter in 'ABCD']
    for target, winner in zip(records, records[1:], strict=False):
        _retire(store, target, winner=winner, day=0)
    _retire(store, records[-1], day=0)
    for index in range(adoptions):
        target = records[index % len(records)]
        store.remember(target.content, readopt=_intent(store, target), now=NOW)
        if index < adoptions - 1:
            _retire(store, target, day=0)
    _consistent(store, {target.id})
    with store._locked():
        store.database.commit_erasure({records[index].id: records[index].incarnation_id for index in erased})
    assert all(store.get(records[index].id) is None for index in erased)
    _consistent(store, {target.id} - {records[index].id for index in erased})
    import json

    paths = json.dumps([store.database.readoption(event.event_id).reviewed_path() for event in store.list_events()
                       if event.event_type is MemoryEventType.READOPTED])
    assert all(records[index].id not in paths and records[index].incarnation_id not in paths for index in erased)


@pytest.mark.parametrize(('damage', 'refusal'), [
    ('empty', 'whole reviewed path'),
    ('cycle', 'one memory in two places'),
    ('edge', 'does not match its prior successor edges'),
    ('instance', 'different saved successor instance'),
    ('current', 'requires a previously retired record'),
])
def test_readoption_refuses_damaged_decision_rows(store, damage, refusal):
    import json

    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError

    a, b = [store.remember(body, now=NOW).record for body in ('First policy.', 'Last policy.')]
    _retire(store, a, winner=b)
    _retire(store, b, day=2)
    adopted = store.remember(a.content, readopt=_intent(store, a), now=NOW + timedelta(days=3))
    identity = adopted.adoption_event_id
    assert [part.known_id for part in store.database.readoption(identity).path] == [a.id, b.id]
    conn = store.database._connection()
    key, = conn.execute('SELECT operation_key FROM correction_operations WHERE public_id=?', (identity,)).fetchone()
    with conn:
        if damage == 'empty':
            conn.execute('DELETE FROM correction_participants WHERE operation_key=?', (key,))
        elif damage == 'cycle':
            conn.execute('UPDATE correction_participants SET memory_id=? WHERE operation_key=? AND ordinal=1', (a.id, key))
        elif damage == 'instance':
            conn.execute('UPDATE correction_participants SET incarnation_id=? WHERE operation_key=? AND ordinal=1',
                         ('0' * 64, key))
        else:
            ordinal = 0 if damage == 'edge' else 1
            args = (key, ordinal)
            prior = json.loads(conn.execute('SELECT preimage FROM correction_participants WHERE operation_key=? AND ordinal=?',
                                            args).fetchone()[0])
            if damage == 'edge':
                prior.update(superseded_by=None, succession={'state': 'terminal'})
            else:
                prior.update(invalid_at=None, superseded_by=None, closed_by=None, succession=None)
            conn.execute('UPDATE correction_participants SET preimage=? WHERE operation_key=? AND ordinal=?',
                         (json.dumps(prior), *args))
    with pytest.raises(CorrectionHistoryError, match=refusal):
        store.database.readoption(identity)


@pytest.mark.parametrize('action', ['edit', 'undo', 'readopt', 'forget'])
def test_contradictory_retirement_history_refuses_edits_and_allows_forgetting(store, action):
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from tests._helpers.stored_corrections import forget

    target = store.remember('One policy adopted twice.', now=NOW).record
    note = annotate_record(store, target.id, content='Earlier review.', now=NOW,
                           expected_revisions=reviewed_revisions(store, target.id))
    _retire(store, target)
    adoption = store.remember(target.content, readopt=_intent(store, target), now=NOW + timedelta(days=2))
    last = _retire(store, store.get(target.id), day=3)['correction_id']
    intent = _intent(store, target)
    identity = adoption.adoption_event_id
    conn = store.database._connection()
    # Both decisions still decode. The adoption now claims it reviewed the later retirement.
    with conn:
        conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.closed_by',?) WHERE entry_id=?",
                     (last, identity))
    assert store.database.readoption(identity).path[0].preimage['closed_by'] == last
    assert store.database.retirement_conflicts({target.id}) == {identity}
    at = NOW + timedelta(days=4)
    if action == 'forget':
        forget(store, target, at)
        assert store.get(target.id) is None
        assert not store.subject_events_for_record(target.id)
        return
    before, entries = store.observe(target.id), store.list_events()
    with pytest.raises(CorrectionHistoryError, match=identity):
        if action == 'undo':
            revert_correction(store, last, now=at)
        elif action == 'readopt':
            store.remember(target.content, readopt=intent, now=at)
        else:
            withdraw_annotation(store, target.id, note_id=note['note_id'], now=at,
                                expected_revisions=reviewed_revisions(store, target.id))
    assert store.observe(target.id) == before
    assert store.list_events() == entries


def test_readoption_commit_rolls_back_records_and_events_if_the_successor_instance_disagrees(store, monkeypatch):
    from dataclasses import replace

    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError

    a, b = [store.remember(body, now=NOW).record for body in ('Earlier policy.', 'Later policy.')]
    _retire(store, a, winner=b)
    _retire(store, b, day=2)
    intent = _intent(store, a)
    before, entries = [store.observe(record.id) for record in (a, b)], store.list_events()
    commit = store.database.commit_operation

    def changed_instance(records, recording, **options):
        first, terminal = recording.operation.path
        mismatched = replace(terminal, incarnation_id='0' * 64)
        operation = replace(recording.operation, participants=(first, mismatched))
        return commit(records, replace(recording, operation=operation), **options)

    monkeypatch.setattr(store.database, 'commit_operation', changed_instance)
    with pytest.raises(CorrectionHistoryError, match='different saved successor instance'):
        store.remember(a.content, readopt=intent, now=NOW + timedelta(days=3))
    assert [store.observe(record.id) for record in (a, b)] == before
    assert store.list_events() == entries


def test_a_timeline_entry_cannot_supply_the_readoption_path(store):
    from daecore.memory.records.schema import MemoryEvent

    target = store.remember('First policy.', now=NOW).record
    _retire(store, target)
    adopted = store.remember(target.content, readopt=_intent(store, target), now=NOW + timedelta(days=3))
    event = MemoryEvent(record_id=target.id, event_type=MemoryEventType.READOPTED, created_at=NOW + timedelta(days=4))
    event.metadata = {'path': store.database.readoption(adopted.adoption_event_id).reviewed_path()}
    before = store.observe(target.id)
    entries = store.list_events()
    with pytest.raises(ValueError, match='facts belong'):
        store.database.commit_record_events([before.record], [event])
    assert store.observe(target.id) == before
    assert store.list_events() == entries


@pytest.mark.parametrize('ending', ['current', 'retired', 'erased'])
def test_readoption_respects_the_surviving_route_after_erasure(store, ending):
    a, b, c = [store.remember(body, now=NOW).record for body in ('Earlier A.', 'Removed B.', 'Surviving C.')]
    _retire(store, a, winner=b, day=0)
    _retire(store, b, winner=c, day=0)
    if ending == 'retired':
        _retire(store, c, day=0)
    elif ending == 'erased':
        d = store.remember('Removed final D.', now=NOW).record
        _retire(store, c, winner=d, day=0)
        store.database.commit_erasure({d.id: d.incarnation_id})
    store.database.commit_erasure({b.id: b.incarnation_id})
    assert store.get(a.id).superseded_by == c.id
    review = review_retirement(store.database, a.id)
    if ending == 'current':
        assert review.token is None and review.facts['current_id'] == c.id
    else:
        before = store.get(c.id)
        result = store.remember(a.content, readopt=_intent(store, a), now=NOW)
        assert store.get(a.id).is_current
        after = store.get(c.id)
        assert not after.is_current and after.superseded_by == a.id
        assert (after.invalid_at, after.closed_by) == (before.invalid_at, before.closed_by)
        from daecore.memory.read_facts import MemoryRead, replacement_link

        rows = store.database.correction_relationships(c.id).rows
        assert (c.id, a.id, {'route': True}) in [replacement_link(row) for row in rows]
        facts = MemoryRead(store.database).facts(store.observe(a.id))
        assert facts['adoption']['event_id'] == result.adoption_event_id
    _consistent(store, {c.id} if ending == 'current' else {a.id})


def test_current_successor_requires_explicit_correction_instead_of_readoption(store):
    a, b = [store.remember(body, now=NOW).record for body in ('Original.', 'Replacement.')]
    _retire(store, a, winner=b)
    review = review_retirement(store.database, a.id)
    assert review.token is None and review.facts['current_id'] == b.id
    with pytest.raises(CurrentReplacementRequiredError, match=b.id):
        store.remember(a.content, readopt=ReadoptionIntent('rrv1_' + '0' * 64, 'Use the earlier policy.'),
                       now=NOW + timedelta(days=2))


@pytest.mark.parametrize('change_intermediate', [False, True], ids=['target', 'intermediate'])
def test_retirement_token_refuses_later_authored_work_anywhere_in_the_path(store, change_intermediate):
    a, b, c = [store.remember(body, now=NOW).record for body in ('Original.', 'Middle.', 'Terminal.')]
    changed = b if change_intermediate else a
    note = annotate_record(store, changed.id, content='Earlier context.', now=NOW,
                           expected_revisions=reviewed_revisions(store, changed.id))
    _retire(store, a, winner=b)
    _retire(store, b, winner=c, day=2)
    _retire(store, c, day=3)
    intent = _intent(store, a)
    # Later work on a retired memory: withdrawing a note it kept.
    withdraw_annotation(store, changed.id, note_id=note['note_id'], now=NOW + timedelta(days=4),
                        expected_revisions=reviewed_revisions(store, changed.id))
    records = [record.to_dict() for record in store.list_records(include_inactive=True)]
    events = store.list_events()
    with pytest.raises(MemoryRevisionError, match='retirement changed'):
        store.remember(a.content, readopt=intent, now=NOW + timedelta(days=5))
    assert [record.to_dict() for record in store.list_records(include_inactive=True)] == records
    assert store.list_events() == events


def test_readoption_rejects_new_or_current_wording_and_cannot_be_reverted(store):
    current = store.remember('Currently adopted wording.', now=NOW).record
    placeholder = ReadoptionIntent('rrv1_' + '0' * 64, 'A new adoption.')
    for body in ('Never saved wording.', current.content):
        with pytest.raises(MemoryRevisionError):
            store.remember(body, readopt=placeholder, now=NOW + timedelta(days=1))
    assert len(store.list_records(include_inactive=True)) == 1
    _retire(store, current)
    adopted = store.remember(current.content, readopt=_intent(store, current), now=NOW + timedelta(days=2))
    with pytest.raises(ValueError):
        revert_correction(store, adopted.adoption_event_id, now=NOW + timedelta(days=3))
    assert store.get(current.id).is_current


def test_retirement_token_survives_restart_but_not_a_new_store_publication(store, tmp_path):
    from contextlib import closing

    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    target = store.remember('A policy retained across restarts.', now=NOW).record
    _retire(store, target)
    intent = _intent(store, target)
    config = store_config(tmp_path)
    store.close()
    with closing(MemoryStore(config)) as reopened:
        assert _intent(reopened, target) == intent
        reopened.database.rotate_publication_epoch()
        with pytest.raises(MemoryRevisionError, match='retirement changed'):
            reopened.remember(target.content, readopt=intent, now=NOW + timedelta(days=2))
        assert not reopened.get(target.id).is_current


def test_adoption_checks_the_review_again_at_commit_after_a_note_is_withdrawn(store, monkeypatch):
    import daecore.memory.correction as correction

    target = store.remember('A policy whose review can become stale.', now=NOW).record
    note = annotate_record(store, target.id, content='Written before the retirement.', now=NOW,
                           expected_revisions=reviewed_revisions(store, target.id))
    _retire(store, target)
    intent = _intent(store, target)
    review = correction.review_retirement

    def changed_after_review(*args, **kwargs):
        result = review(*args, **kwargs)
        withdraw_annotation(store, target.id, note_id=note['note_id'], now=NOW + timedelta(days=2),
                            expected_revisions=reviewed_revisions(store, target.id))
        return result

    monkeypatch.setattr(correction, 'review_retirement', changed_after_review)
    with pytest.raises(MemoryRevisionError):
        store.remember(target.content, readopt=intent, now=NOW + timedelta(days=3))
    assert not store.get(target.id).is_current
    assert not any(event.event_type is MemoryEventType.READOPTED for event in store.list_events())
    assert not store.get(target.id).metadata.get('annotations')


def test_incomplete_path_supplies_no_adoption_token(store, monkeypatch):
    import daecore.memory.correction_state as state

    a, b, c = [store.remember(body, now=NOW).record for body in ('First.', 'Second.', 'Third.')]
    _retire(store, a, winner=b)
    _retire(store, b, winner=c, day=2)
    _retire(store, c, day=3)
    monkeypatch.setattr(state, 'READOPTION_MAX_HOPS', 1)
    review = review_retirement(store.database, a.id)
    assert review.resolution.state == 'limit_reached' and review.token is None


def test_invalid_citation_rolls_back_adoption_and_its_terminal_relationship(store):
    from daecore.memory.records.citations import CitationError

    a, b, source = [store.remember(body, now=NOW).record for body in ('Earlier.', 'Later.', 'Exact evidence.')]
    _retire(store, a, winner=b)
    _retire(store, b, day=2)
    intent = _intent(store, a)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)]
    events = store.list_events()
    with pytest.raises(CitationError):
        store.remember(a.content, readopt=intent, citations=(CitationInput(source.id, target_quote='Missing quote.'),),
                       now=NOW + timedelta(days=3))
    assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
    assert store.list_events() == events


def test_later_correction_and_its_undo_preserve_the_adoption_period(store):
    a, b = [store.remember(body, now=NOW).record for body in ('Earlier policy.', 'Later policy.')]
    _retire(store, a, winner=b)
    _retire(store, b, day=2)
    adopted = store.remember(a.content, readopt=_intent(store, a), now=NOW + timedelta(days=3))
    forward = _retire(store, a, winner=store.get(b.id), day=4)
    _consistent(store, {b.id})
    revert_correction(store, forward['correction_id'], now=NOW + timedelta(days=5))
    assert store.get(a.id).is_current and not store.get(b.id).is_current
    assert store.get(b.id).superseded_by == a.id
    assert store.get(a.id).dormancy_basis_event_id == adopted.adoption_event_id
    _consistent(store, {a.id})


def test_readoption_keeps_the_saved_body_when_only_normalized_identity_matches(store):
    original = store.remember('  Keep this spacing.\n', now=NOW).record
    _retire(store, original)
    result = store.remember('\ufeff  Keep this spacing.\r\n', readopt=_intent(store, original),
                            now=NOW + timedelta(days=2))
    assert result.record.id == original.id
    assert result.record.content == original.content
    assert result.record.incarnation_id == original.incarnation_id


def test_readoption_activity_is_counted_separately_from_creation(store):
    from daecore.time_utils import utc_now

    now = utc_now()
    original = store.remember('A retained policy.', now=now).record
    supersede_record(store, original.id, CorrectionRequest(
        reason='No longer applicable.', now=now, expected_revisions=reviewed_revisions(store, original.id),
    ))
    store.remember(original.content, readopt=_intent(store, original), now=now)
    counts = store.database.inventory_counts(consent={}, now=now)
    assert counts['changes_24h'] == {'saved': 1, 'corrected': 1, 'annotated': 0, 'readopted': 1}
    assert counts['saved']['retained'] == counts['saved']['current'] == 1


def test_assurance_refuses_an_adoption_that_names_an_unrelated_retired_terminal(store):
    import json

    from daecore.memory.records.succession import SuccessionEndpoint
    from tests._helpers.stored_corrections import stored_decision

    a, b, unrelated = [store.remember(body, now=NOW).record for body in ('First policy.', 'Last policy.', 'Unrelated.')]
    _retire(store, a, winner=b)
    _retire(store, b, day=2)
    _retire(store, unrelated, day=2)
    adopted = store.remember(a.content, readopt=_intent(store, a), now=NOW + timedelta(days=3))
    identity = adopted.adoption_event_id
    conn = store.database._connection()
    assert not store.database.retirement_conflicts({a.id})
    first, last = store.database.readoption(identity).path
    before = dict(first.preimage)
    before.update(superseded_by=unrelated.id,
                  succession=SuccessionEndpoint('successor', unrelated.id, unrelated.incarnation_id).to_dict())
    retired = store.get(unrelated.id)
    terminal = {**last.preimage, 'closed_by': retired.closed_by}
    assert retired.invalid_at == store.get(b.id).invalid_at
    # Make the slots and their timeline entries agree with the forged path. Only the earlier decisions
    # prove that the adoption actually reviewed B as its terminal.
    key, = conn.execute('SELECT operation_key FROM correction_operations WHERE public_id=?', (identity,)).fetchone()
    with conn:
        conn.execute('UPDATE correction_participants SET preimage=? WHERE operation_key=? AND ordinal=0',
                     (json.dumps(before), key))
        conn.execute('UPDATE correction_participants SET memory_id=?,incarnation_id=?,preimage=? '
                     'WHERE operation_key=? AND ordinal=1', (unrelated.id, unrelated.incarnation_id, json.dumps(terminal), key))
        conn.execute("UPDATE events SET record_id=?,payload=json_set(payload,'$.record_id',?) WHERE event_id=?",
                     (unrelated.id, unrelated.id, last.event_id))
    forged = stored_decision(store.database, identity)
    assert [slot['memory_id'] for slot in forged['participants']] == [a.id, unrelated.id]
    assert identity in store.database.retirement_conflicts({a.id})


def test_ordinary_remember_retry_survives_the_new_optional_readoption_default(store):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation

    original_arguments = {'content': 'A previously committed save.', 'model': None, 'citations': []}
    with MutationInvocation(store, 'remember', original_arguments) as first:
        saved = store.remember(original_arguments['content'])
        first.complete({'tool': 'remember', 'ok': True, 'outcome': 'created',
                        'id': saved.record.id, 'memory_revision': saved.memory_revision}, {saved.record.id})
    events = store.list_events()
    with MutationInvocation(store, 'remember', {**original_arguments, 'readopt': None}) as retry:
        assert retry.replay['outcome'] == 'created' and retry.replay['id'] == saved.record.id
    with MutationInvocation(store, 'remember', {**original_arguments, 'readopt': {
        'retirement_revision': 'rrv1_' + '0' * 64, 'correction_reason': 'A distinct intent.',
    }}) as distinct:
        assert distinct.replay is None
    assert store.list_events() == events
    assert 'readopt' not in original_arguments
