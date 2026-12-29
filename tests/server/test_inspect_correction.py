"""Inspecting a correction by its id shows what it did and whether it can be undone now."""
from __future__ import annotations

from datetime import timedelta
from typing import get_type_hints

import pytest
from jsonschema import Draft202012Validator

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.records.citations import CitationInput
from daecore.memory.reference import resolve_correction_reference
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.result_catalog import public_result_schema
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import correction_arguments, reviewed_revisions
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
MODEL = 'test-model'


def _correct(tools, operation, targets, reason, **arguments):
    reviewed = correction_arguments(targets, arguments.get('new_content'))
    if 'replacement' in reviewed:
        del arguments['new_content']  # A memory already holds this wording: it is named to take over.
    result = rendered(tools['correct_memory'](
        operation=operation, correction_reason=reason, model=MODEL, **reviewed, **arguments))
    assert result['outcome'] in ('replaced', 'retired', 'merged'), result
    return result


def _view(tools, correction_id, **arguments):
    """One reply of the tool, which must be a reply the published contract accepts."""
    inspect = tools['inspect']
    reply = rendered(inspect(id=correction_id, **arguments))
    schema = public_result_schema('inspect', get_type_hints(inspect)['return'])
    Draft202012Validator(schema).validate(reply)
    return reply


def _revert(tools, correction_id):
    return rendered(tools['revert_correction'](correction_id=correction_id, model=MODEL))


def _hold(store, identity):
    """Make one memory unreadable, as a payload this runtime cannot decode is."""
    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (identity,)).fetchone()[0]
    create_hold(conn, record_id=identity, raw_payload=raw,
                failure=PayloadFailure('payload_schema_invalid', store.get(identity).schema_version),
                current_runtime_identity='inspect-correction-test')
    conn.commit()


def _whole(store, short):
    """The whole id of the correction a reply named in its short form."""
    return resolve_correction_reference(store, short, operation='test read')


def _same_reply(first, second):
    """Two replies that differ in nothing but how long they took."""
    return {**first, 'duration_ms': 0} == {**second, 'duration_ms': 0}


def test_a_replacement_shows_what_it_did_and_whether_anything_relies_on_it(served, monkeypatch):
    from datetime import UTC, datetime, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    calendar = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr('daecore.time_utils.calendar', lambda: calendar)
    tools, _base, store = served
    at = datetime(2020, 1, 2, tzinfo=UTC)
    source = store.remember('The configuration documents port 3001.', now=at).record
    old = store.remember('Use port 3001.', citations=(CitationInput(source.id),), now=at).record
    annotate_record(store, old.id, content='Confirmed against the configuration.', now=at,
                    expected_revisions=reviewed_revisions(store, old.id))
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')

    view = _view(tools, done['correction_id'])

    assert view['outcome'] == 'served' and view['correction_id'] == done['correction_id']
    assert (view['operation'], view['reason'], view['created_by']) == (
        'replace', 'The port policy changed.', {'model': MODEL})
    # Who must act next is a refusal's field, never a served view's.
    assert 'action_by' not in view
    assert view['retired'] == [{'id': shown(old.id), 'state': 'retired'}]
    assert view['replacement'] == {'id': done['id'], 'disposition': 'created', 'state': 'current'}
    assert view['citations_added'] == [shown(source.id)] == done['citations_carried']
    assert _same_reply(_view(tools, _whole(store, done['correction_id'])), view)
    (block,) = view['notes_left'].values()
    assert list(view['notes_left']) == [shown(old.id)] and block['total'] == 1
    item, = block['items']
    assert (item['content'], item['at']) == ('Confirmed against the configuration.', '2020-01-01T19:00:00-05:00')
    # Undoing would remove the replacement; the undo's own check finds nothing relying on it.
    assert view['undo'] == {'state': 'possible'}
    assert 'undone' not in view


def test_a_retirement_with_nothing_in_its_way_can_be_undone(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'retire', old.id, 'No port is fixed any more.')

    view = _view(tools, done['correction_id'])

    assert view['operation'] == 'retire' and 'replacement' not in view and 'citations_added' not in view
    assert view['undo'] == {'state': 'possible'}
    assert _revert(tools, done['correction_id'])['outcome'] == 'reverted'


def test_reusing_a_current_memory_can_be_undone_without_the_reference_check(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    kept = store.remember('Use port 3002.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')

    view = _view(tools, done['correction_id'])

    assert view['replacement'] == {'id': shown(kept.id), 'disposition': 'reused', 'state': 'current'}
    # The undo leaves a replacement that was already current as it is, so nothing more needs proof.
    assert view['undo'] == {'state': 'possible'}
    assert _revert(tools, done['correction_id'])['outcome'] == 'reverted'
    assert store.get(kept.id).is_current and store.get(old.id).is_current


def test_citations_named_in_the_request_are_shown_as_added_not_as_carried(served):
    tools, _base, store = served
    source = store.remember('The configuration documents port 3002.').record
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.',
                    citations=[{'target_id': source.id}])

    view = _view(tools, done['correction_id'])

    # The retired memory cited nothing: the store keeps what was added, not where it came from.
    assert view['citations_added'] == [shown(source.id)] and 'citations_carried' not in view


def test_a_merge_names_every_memory_it_retired(served):
    tools, _base, store = served
    first = store.remember('The installer runs twice.').record
    second = store.remember('The installer is run two times.').record
    done = _correct(tools, 'merge', [first.id, second.id], 'One fact, saved twice.',
                    new_content='The installer runs two times in a row.')

    view = _view(tools, done['correction_id'])

    assert view['operation'] == 'merge'
    assert sorted(view['retired'], key=lambda item: item['id']) == sorted(
        ({'id': shown(identity), 'state': 'retired'} for identity in (first.id, second.id)), key=lambda item: item['id'])
    assert view['replacement']['disposition'] == 'created'


def test_an_undone_correction_keeps_its_dates_and_restored_memories_only(served, monkeypatch):
    from datetime import timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr('daecore.time_utils.calendar', lambda: local)
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'A reason that the undo removes.', new_content='Use port 3002.')
    assert rendered(tools['revert_correction'](correction_id=done['correction_id'], model=MODEL))['outcome'] == 'reverted'

    view = _view(tools, done['correction_id'])

    assert view['undone'] is True and view['undone_at'] >= view['at']
    assert view['at'].endswith('-05:00') and view['undone_at'].endswith('-05:00')
    assert view['retired'] == [{'id': shown(old.id), 'state': 'current'}]
    # The reason and the removed replacement are gone, and nothing is left to undo.
    assert not {'reason', 'created_by', 'replacement', 'undo', 'citations_added'} & view.keys()
    assert done['id'] not in str(view)


def test_the_view_names_the_blockers_the_undo_refuses_with(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    first = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    second = _correct(tools, 'retire', first['id'], 'No port is fixed any more.')

    view = _view(tools, first['correction_id'])
    refusal = _revert(tools, first['correction_id'])

    assert view['undo']['state'] == 'blocked' and view['undo']['blockers_total'] == 1
    (blocker,) = view['undo']['blockers']
    assert (blocker['kind'], blocker['id']) == ('later_correction', second['correction_id'])
    # The undo refuses for the same correction, named in the order to revert.
    assert refusal['error']['code'] == 'correction_has_dependents'
    assert f"Revert these first, in order: {blocker['id']}" in refusal['error']['message']
    # Once the later correction is undone, nothing blocks the first.
    assert _revert(tools, second['correction_id'])['outcome'] == 'reverted'
    assert _view(tools, first['correction_id'])['undo'] == {'state': 'possible'}
    assert _revert(tools, first['correction_id'])['outcome'] == 'reverted'


def test_saved_work_relying_on_a_replacement_is_named_in_the_view_and_the_refusal(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    replacement = stored(store, done['id'])
    # Text names it in its shown form or any spelling at least eight hexadecimal digits long, a citation
    # cites it, a note names it, and a later correction's reason names it.
    memories = [store.remember(f'Deployment step {step} follows {done["id"]}.').record.id for step in range(4)]
    memories.append(store.remember('The runbook cites the port policy.',
                                   citations=(CitationInput(replacement),)).record.id)
    memories.append(store.remember(f'The firewall rule uses {replacement[:12]} too.').record.id)
    holder = store.remember('The release checklist.').record
    annotate_record(store, holder.id, content=f'Port as in {done["id"]}.',
                    expected_revisions=reviewed_revisions(store, holder.id))
    retired = store.remember('Use whichever port is free.').record
    _correct(tools, 'retire', retired.id, f'The port is fixed by {done["id"]} now.')
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()

    undo = _view(tools, done['correction_id'])['undo']
    refusal = _revert(tools, done['correction_id'])

    assert (undo['state'], undo['blockers_total'], len(undo['blockers'])) == ('blocked', 8, 5)
    # Memories naming or citing it come first, by id; the note and the history follow.
    assert [blocker['id'] for blocker in undo['blockers']] == sorted(shown(identity) for identity in memories)[:5]
    assert {blocker['kind'] for blocker in undo['blockers']} == {'relies_on_replacement'}
    assert refusal['error']['code'] == 'correction_has_dependents'
    assert '8 pieces of saved work' in refusal['error']['message']
    assert (refusal['blockers'], refusal['blockers_total']) == (undo['blockers'], 8)
    # Instead of the undo, the replacement can be corrected forward; the work relying on it stays.
    (step,) = refusal['next']
    assert (step['tool'], step['arguments']) == ('correct_memory', {'operation': 'replace', 'targets': [
        {'id': done['id'], 'memory_revision': store.observe(replacement).memory_revision}]})
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


def test_later_work_on_the_replacement_itself_is_named_in_the_refusal(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    replacement = stored(store, done['id'])
    annotate_record(store, replacement, content='Checked on the staging host.',
                    expected_revisions=reviewed_revisions(store, replacement))

    refusal = _revert(tools, done['correction_id'])

    assert refusal['error']['code'] == 'correction_has_dependents'
    assert refusal['blockers'] == [{'kind': 'relies_on_replacement', 'id': done['id'],
                                    'message': 'The replacement holds later work of its own, such as a note or a '
                                               'citation.'}]
    assert refusal['next'][0]['tool'] == 'correct_memory'
    assert _view(tools, done['correction_id'])['undo']['blockers'] == refusal['blockers']


@pytest.mark.parametrize('refusal', ['busy', 'clock', 'citation', 'authority'])
def test_a_check_the_undo_could_not_finish_leaves_the_view_unchecked(served, monkeypatch, refusal):
    import daecore.memory.correction as correction
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
    from daecore.memory.canonical.errors import MemoryWriteTimeError
    from daecore.memory.correction_dependencies import CorrectionIsolationError
    from daecore.memory.records.citations import CitationError

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    raised = {'busy': CorrectionIsolationError('An earlier undo is still being recovered; check again shortly.',
                                               unavailable=True, retryable=True),
              'clock': MemoryWriteTimeError('The clock reads earlier than the correction.'),
              'citation': CitationError('stale', 'A citation could not be read.', retryable=True),
              'authority': ErasureAuthorityError('Erasure state could not be read.')}[refusal]

    def stops(*_arguments, **_keywords):
        raise raised

    monkeypatch.setattr(correction, 'undo_dependents', stops)

    assert _view(tools, done['correction_id'])['undo'] == {'state': 'unchecked', 'note': str(raised)}


def test_an_undo_that_cannot_check_every_file_in_time_changes_nothing(served, monkeypatch):
    """The call's own deadline stops the check, wherever it is reading, before the service would end itself."""
    import time

    from daecore.request_deadline import REPLY_RESERVE
    from daecore.server.tool_runtime import request_deadline
    from daecore.storage.index import document_reads

    def endless(conn, *_arguments, **_keywords):
        conn.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) SELECT SUM(v) FROM n').fetchone()

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    read = document_reads.read_document_by_id
    monkeypatch.setattr(document_reads, 'read_document_by_id', endless)
    with request_deadline(time.perf_counter(), REPLY_RESERVE + 1.5):
        stopped = _revert(tools, done['correction_id'])
    assert stopped['error']['code'] == 'correction_isolation_unavailable' and stopped['error']['retryable']
    assert 'nothing was changed' in stopped['error']['message'] and not store.get(old.id).is_current
    with request_deadline(time.perf_counter(), REPLY_RESERVE + 1.5):
        assert _view(tools, done['correction_id'])['undo'] == {'state': 'unchecked', 'note': stopped['error']['message']}

    # With time to read every file, the same call undoes it.
    monkeypatch.setattr(document_reads, 'read_document_by_id', read)
    assert _revert(tools, done['correction_id'])['outcome'] == 'reverted' and store.get(old.id).is_current


def test_frozen_update_reads_leave_the_reference_check_open(served):
    from types import SimpleNamespace

    from daecore import read_posture
    from daecore.memory.evidence_inspection import FROZEN_NOTE, inspect_correction

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')

    with read_posture.bind(SimpleNamespace(frozen_at=utc_now())):
        shown = inspect_correction(store, _whole(store, done['correction_id']))['correction']

    assert shown['undo'] == {'state': 'unchecked', 'note': FROZEN_NOTE}


def test_a_refused_undo_makes_no_write_wait(served, monkeypatch):
    import daecore.memory.publication as publication

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    relying = store.remember(f'The deployment follows {done["id"]}.').record

    def no_lock(**_arguments):
        raise AssertionError('a refused undo made writes wait')

    monkeypatch.setattr(publication, 'exclusive_publication', no_lock)
    refusal = _revert(tools, done['correction_id'])

    assert refusal['error']['code'] == 'correction_has_dependents'
    assert [blocker['id'] for blocker in refusal['blockers']] == [shown(relying.id)]


def test_work_saved_after_the_unlocked_check_still_refuses_the_undo(served, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    import daecore.memory.publication as publication

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    held, late = publication.exclusive_publication, []

    @contextmanager
    def then_saved(**arguments):
        # Another caller saves work naming the replacement after the check that takes no lock,
        # before the undo makes writes wait.
        with ThreadPoolExecutor(max_workers=1) as other:
            late.append(other.submit(
                lambda: store.remember(f'A later step follows {done["id"]}.').record.id).result(timeout=60))
        with held(**arguments):
            yield

    monkeypatch.setattr(publication, 'exclusive_publication', then_saved)
    refusal = _revert(tools, done['correction_id'])

    assert refusal['error']['code'] == 'correction_has_dependents'
    assert [blocker['id'] for blocker in refusal['blockers']] == [shown(late[0])]
    assert store.get(stored(store, done['id'])).is_current and not store.get(old.id).is_current


def test_five_blockers_are_named_in_the_order_to_undo_them_and_the_rest_counted(served):
    tools, _base, store = served
    current = store.remember('Use port 3000.').record.id
    corrections = []
    for port in range(3001, 3008):
        done = _correct(tools, 'replace', current, f'The port moved to {port}.', new_content=f'Use port {port}.')
        corrections.append(done['correction_id'])
        current = done['id']

    undo = _view(tools, corrections[0])['undo']
    refusal = rendered(tools['revert_correction'](correction_id=corrections[0], model=MODEL))

    assert (undo['state'], undo['blockers_total'], len(undo['blockers'])) == ('blocked', 6, 5)
    # Newest first: each later correction relies on the one before it.
    named = [blocker['id'] for blocker in undo['blockers']]
    assert named == corrections[:1:-1][:5]
    # The undo's refusal names all six in the same order, by their full ids.
    positions = [refusal['error']['message'].index(identity) for identity in corrections[:0:-1]]
    assert refusal['error']['code'] == 'correction_has_dependents' and positions == sorted(positions)


def test_a_target_made_current_again_blocks_the_undo(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'retire', old.id, 'No port is fixed any more.')
    retired = rendered(tools['inspect'](id=old.id))
    readopted = rendered(tools['remember'](content='Use port 3001.', model=MODEL, readopt={
        'retirement_revision': retired['retirement']['retirement_revision'],
        'correction_reason': 'The port is fixed again.'}))
    assert readopted['outcome'] == 'readopted', readopted

    view = _view(tools, done['correction_id'])
    refusal = rendered(tools['revert_correction'](correction_id=done['correction_id'], model=MODEL))

    (blocker,) = view['undo']['blockers']
    assert (view['undo']['state'], blocker['kind'], blocker['id']) == ('blocked', 'target_current', shown(old.id))
    assert refusal['error']['code'] == 'correction_inactive'


def test_a_target_retired_again_by_other_work_blocks_the_undo(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    first = _correct(tools, 'retire', old.id, 'No port is fixed any more.')
    retired = rendered(tools['inspect'](id=old.id))
    assert rendered(tools['remember'](content='Use port 3001.', model=MODEL, readopt={
        'retirement_revision': retired['retirement']['retirement_revision'],
        'correction_reason': 'The port is fixed again.'}))['outcome'] == 'readopted'
    second = _correct(tools, 'retire', old.id, 'The port is free again.')

    view = _view(tools, first['correction_id'])
    refusal = _revert(tools, first['correction_id'])

    # The memory is retired, but by the second correction: the first no longer has a retirement to take back.
    (blocker,) = view['undo']['blockers']
    assert (view['undo']['state'], blocker['kind'], blocker['id']) == ('blocked', 'target_changed', shown(old.id))
    assert (refusal['error']['code'], refusal['error']['message']) == ('correction_has_dependents', blocker['message'])
    assert _view(tools, second['correction_id'])['undo'] == {'state': 'possible'}
    assert _revert(tools, second['correction_id'])['outcome'] == 'reverted'


def test_a_replacement_that_cannot_be_read_blocks_the_undo_without_being_named(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    kept = store.remember('Use port 3002.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    _hold(store, kept.id)

    view = _view(tools, done['correction_id'])
    refusal = _revert(tools, done['correction_id'])

    assert 'replacement' not in view and shown(kept.id) not in str(view)
    (blocker,) = view['undo']['blockers']
    assert (view['undo']['state'], blocker['kind'], 'id' in blocker) == ('blocked', 'replacement_unavailable', False)
    assert (refusal['outcome'], refusal['error']['message']) == ('refused', blocker['message'])


@pytest.mark.parametrize('held_index', [0, 1])
def test_a_retired_memory_that_cannot_be_read_is_counted_and_never_named(served, held_index):
    tools, _base, store = served
    targets = [store.remember(text).record for text in ('The installer runs twice.', 'The installer is run two times.')]
    done = _correct(tools, 'merge', [target.id for target in targets], 'One fact, saved twice.',
                    new_content='The installer runs two times in a row.')
    held, open_ = targets[held_index], targets[1 - held_index]
    _hold(store, held.id)

    view = _view(tools, done['correction_id'])
    refusal = _revert(tools, done['correction_id'])

    assert view['retired'] == [{'id': shown(open_.id), 'state': 'retired'}] and view['retired_unavailable'] == 1
    assert shown(held.id) not in str(view) and held.id not in str(view)
    (blocker,) = view['undo']['blockers']
    assert (view['undo']['state'], blocker['kind'], 'id' in blocker) == ('blocked', 'target_unavailable', False)
    # The correction is still in force: the refusal says it cannot be undone, not that nothing is left to undo.
    assert (refusal['error']['code'], refusal['error']['message']) == ('correction_unrecoverable', blocker['message'])
    assert refusal['error']['action'].startswith('This correction cannot be undone')
    assert held.id not in str(refusal) and shown(held.id) not in str(refusal)
    assert (view['reason'], view['created_by']) == ('One fact, saved twice.', {'model': MODEL})
    assert 'forgotten_participants' not in view
    assert _same_reply(_view(tools, _whole(store, done['correction_id'])), view)


def test_a_correction_none_of_whose_memories_opens_is_not_found_by_any_form_of_its_id(served):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'retire', old.id, 'A reason that names what the memory said.')
    identity = _whole(store, done['correction_id'])
    _hold(store, old.id)

    whole, short = _view(tools, identity), _view(tools, done['correction_id'])

    assert (whole['outcome'], whole['error']['code']) == (short['outcome'], short['error']['code']) == (
        'refused', 'not_found')
    assert 'A reason' not in str(whole) and old.id not in str(whole)


def test_forgetting_the_only_target_keeps_the_decision_on_its_visible_replacement(served):
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )

    tools, _base, store = served
    old = store.remember('Use port 4001.').record
    kept = store.remember('Use port 4002.').record
    done = _correct(tools, 'replace', old.id, 'The old port was reassigned.', new_content=kept.content)
    identity = _whole(store, done['correction_id'])
    before = _view(tools, identity)
    config, at = store.authority_config, utc_now()
    schedule_forget(config, plan_forget(config, reference=old.id), now=at)
    assert execute_due_forgets(config, now=at + FORGET_DELAY + timedelta(seconds=1), store=store)
    after = _view(tools, done['correction_id'])
    assert (after['reason'], after['at'], after['created_by']) == (before['reason'], before['at'], before['created_by'])
    assert after['forgotten_participants'] == 1 and after['retired'] == []
    assert after['replacement']['id'] == shown(kept.id) and shown(old.id) not in str(after)
    assert after['undo']['state'] == 'blocked' and _same_reply(_view(tools, identity), after)
    _hold(store, kept.id)
    assert _view(tools, identity)['error']['code'] == 'not_found'


def test_an_undone_correction_that_kept_only_its_undo_reads_the_same_by_any_form_of_its_id(served):
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )

    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    kept = store.remember('Use port 3002.').record
    done = _correct(tools, 'replace', old.id, 'The port policy changed.', new_content='Use port 3002.')
    recorded = _view(tools, done['correction_id'])['at']
    assert _revert(tools, done['correction_id'])['outcome'] == 'reverted'
    config, at = store.authority_config, utc_now()
    schedule_forget(config, plan_forget(config, reference=old.id), now=at)
    assert execute_due_forgets(config, now=at + FORGET_DELAY + timedelta(seconds=1), store=store)
    assert store.get(old.id) is None

    identity = _whole(store, done['correction_id'])
    whole, short = _view(tools, identity), _view(tools, done['correction_id'])

    # The surviving replacement keeps the dates of both the original decision and its undo.
    assert _same_reply(whole, short) and whole['outcome'] == 'served'
    assert (whole['undone'], whole['retired'], whole['at'], 'undo' in whole) == (True, [], recorded, False)
    assert whole['forgotten_participants'] == 1 and 'reason' not in whole
    # The undo left the replacement it reused in place, so it is still named; the forgotten memory is not.
    assert whole['replacement'] == {'id': shown(kept.id), 'disposition': 'reused', 'state': 'current'}
    assert shown(old.id) not in str(whole)
    # Another abbreviation than the one the undo was called with, which would replay that call's result.
    for reference in (identity, identity[:30]):
        refusal = _revert(tools, reference)
        assert (refusal['error']['code'], 'already reverted' in refusal['error']['message']) == (
            'correction_inactive', True)


def test_a_store_that_was_never_set_up_has_no_correction(served, monkeypatch):
    tools, _base, _store = served
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_arguments: None)

    refusal = _view(tools, 'corr_' + '0' * 64)
    malformed = _view(tools, 'corr_nothex')

    assert (refusal['outcome'], refusal['error']['code']) == ('refused', 'not_found')
    assert (malformed['outcome'], malformed['error']['code']) == ('refused', 'invalid_id')


@pytest.mark.parametrize('arguments, field', [
    ({'include': ['events']}, 'include'), ({'body': False}, 'body'), ({'links': True}, 'links'),
    ({'cursor': 'x'}, 'cursor'), ({'memory_revision': 'mrv2_' + '0' * 32}, 'memory_revision'),
    ({'workspaces': 'all'}, 'workspaces'),
])
def test_arguments_of_other_views_are_refused_for_a_correction(served, arguments, field):
    tools, _base, store = served
    old = store.remember('Use port 3001.').record
    done = _correct(tools, 'retire', old.id, 'No port is fixed any more.')

    refusal = _view(tools, done['correction_id'], **arguments)

    assert (refusal['outcome'], refusal['error']['code'], refusal['error']['field']) == (
        'refused', 'invalid_request', field)


def test_an_unknown_correction_is_not_found(served):
    tools, _base, _store = served

    refusal = _view(tools, 'corr_' + '0' * 32)

    assert (refusal['outcome'], refusal['error']['code']) == ('refused', 'not_found')
