"""The six registered mutation tools share one durable retry boundary."""
import errno
import json
import os
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore._exclusive_lock import LockHolder
from daecore.memory.canonical.access_lock import StoreAccessBusyError
from daecore.memory.canonical.errors import (
    MemoryStoreLockError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.retry_outcomes import MUTATION_TOOLS, RETRY_WINDOW_MS, TOOL_OPERATIONS
from daecore.memory.store import MemoryStore
from daecore.server.lifecycle import get_context
from daecore.server.refusals import next_step
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import reviewed_targets
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import _BASIC_TOML, close_server, configured_server
from tests.memory.test_mutation_invocations import BODY, NOW_MS


@pytest.fixture
def harness(monkeypatch):
    server, _ = configured_server(_BASIC_TOML)
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS) * 1_000_000)
    with closing(MemoryStore(get_context().config())) as store:
        monkeypatch.setattr(get_context(), 'memory_store', lambda **_kw: store)
        yield server.mcp._tool_manager, store
    close_server()


def call(manager, name, **arguments):
    function = manager.get_tool(name).fn
    result = function(**arguments)
    packet = shown_packet(result)
    assert len(result.content) == 1 and result.structured_content is None
    assert list(packet)[:2] == ['tool', 'duration_ms']
    assert TypeAdapter(get_type_hints(function)['return']).validate_python(packet, strict=True) == packet
    return packet


def counts(store):
    return tuple(store.database._connection().execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                 for table in ('records', 'events', 'stamp_ledger', 'projection_outbox'))


# Each mutation tool once, and correct_memory's merge besides its replace.
CASES = sorted([*MUTATION_TOOLS, 'correct_memory merge'])


def mutation_arguments(manager, store, case):
    first = store.remember(BODY).record
    second = store.remember('A distinct retained fact supplies another correction target.').record
    parameters = {
        'remember': {'content': 'A separately authored durable constraint.'},
        'annotate_memory': {'id': first.id, 'memory_revision': store.observe(first.id).memory_revision,
                            'content': 'Applies to background workers too.'},
        'correct_memory': {'operation': 'replace', 'targets': reviewed_targets(store, [first.id]),
                           'correction_reason': 'The limit changed.',
                           'new_content': 'The corrected retry budget is bounded by elapsed time.'},
        'correct_memory merge': {'operation': 'merge', 'targets': reviewed_targets(store, [first.id, second.id]),
                                 'correction_reason': 'One coherent constraint.',
                                 'new_content': 'Both retry count and elapsed time constrain background workers.'},
        'update_citations': {'id': first.id,
                             'memory_revision': store.observe(first.id).memory_revision,
                             'add': [{'target_id': second.id}]},
    }
    if case == 'revert_correction':
        retired = call(manager, 'correct_memory', operation='retire', targets=reviewed_targets(store, [first.id]),
                       correction_reason='Retirement will be reversed.', model=None)
        assert retired['ok'], retired
        parameters[case] = {'correction_id': retired['correction_id']}
    return dict(parameters[case], model=None)


@pytest.mark.parametrize('case', CASES)
def test_every_mutator_replays_its_committed_outcome_without_domain_effects(harness, case):
    manager, store = harness
    arguments = mutation_arguments(manager, store, case)
    operation = case.split()[0]
    original = call(manager, operation, **arguments)
    assert original['ok'] and not original['retry']['replayed'], original
    saved_rows = store.database._connection().execute(
        'SELECT result_json FROM mutation_invocations WHERE operation=?', (TOOL_OPERATIONS[operation],)).fetchall()
    (saved,) = [json.loads(row[0]) for row in saved_rows]
    # The replay ledger keeps full identities; only the delivered response is compact.
    reference_fields = ('id', 'correction_id', 'annotation_event_id', 'added', 'removed',
                        'reasserted', 'retired', 'restored', 'citations_removed')
    for field in reference_fields:
        if field in saved:
            references = saved[field] if isinstance(saved[field], list) else [saved[field]]
            displayed = original[field] if isinstance(original[field], list) else [original[field]]
            assert all(len(reference.rsplit('_', 1)[1]) == 64 for reference in references)
            assert displayed == [shown(reference) for reference in references]
    before = counts(store)

    replay = call(manager, operation, **arguments)

    assert replay['ok'] and replay['retry']['replayed'], replay
    ignored = {'duration_ms', 'notices', 'retry'}
    assert {k: v for k, v in replay.items() if k not in ignored} == {
        k: v for k, v in original.items() if k not in ignored}
    assert counts(store) == before


def test_an_undo_finished_by_recovery_replays_the_citations_it_removed(harness, monkeypatch):
    """An undo interrupted after its intent finishes when the store reopens; the identical retry then
    reports what that finish removed, as the uninterrupted undo would have."""
    from tests._helpers.memory_revisions import correction_arguments

    manager, store = harness
    evidence = store.remember('The measured retry budget is three.').record
    kept = store.remember('the retry budget is three').record
    stale = store.remember('the retry budget is two').record
    reused = call(manager, 'correct_memory', operation='replace', correction_reason='three now',
                  new_content=kept.content, citations=[{'target_id': shown(evidence.id)}], model=None,
                  **correction_arguments(stale.id, kept.content))
    assert reused['ok'] and reused['id'] == shown(kept.id), reused
    (edge,) = [entry['edge_id'] for entry in store.get(kept.id).citations]
    arguments = {'correction_id': reused['correction_id'], 'model': None}

    def interrupt(name):
        if name == 'correction-cancel-intent-committed':
            raise OSError('interrupted after the durable intent')

    with monkeypatch.context() as interrupted:
        interrupted.setattr('daecore.testing.crashpoints.crashpoint', interrupt)
        pending = call(manager, 'revert_correction', **arguments)
    assert pending['code'] == 'correction_recovery_pending', pending
    config = store.authority_config
    store.close()
    with closing(MemoryStore(config)) as reopened:
        monkeypatch.setattr(get_context(), 'memory_store', lambda **_kw: reopened)
        replay = call(manager, 'revert_correction', **arguments)
        assert reopened.get(kept.id).is_current and reopened.get(kept.id).citations == []
    assert replay['retry']['replayed'] and replay['citations_removed'] == [shown(edge)], replay


def domain_rows(store):
    return {table: [tuple(row) for row in store.database._connection().execute(f'SELECT * FROM {table} ORDER BY rowid')]
            for table in ('records', 'events', 'stamp_ledger', 'projection_outbox')}


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('failure_type', [StoreAccessBusyError, MemoryStoreLockTimeout, MemoryStoreLockError])
@pytest.mark.parametrize('acquisition', [1, 2], ids=['reservation', 'body'])
def test_an_unacquired_store_changes_nothing_and_identical_retry_runs_once(
        harness, monkeypatch, case, failure_type, acquisition):
    manager, store = harness
    # Keep the outbox pending: this test observes the mutation, not its independent publisher.
    monkeypatch.setattr(get_context(), 'notify_projection', lambda: True)
    arguments = mutation_arguments(manager, store, case)
    operation = case.split()[0]
    before = domain_rows(store)
    locked = store._locked
    attempts = 0

    # Only the store-access lease records who holds it; a lock fault is no holder at all.
    holder = LockHolder(4242, datetime(2026, 10, 22, 12, 0, 3, 500, tzinfo=UTC), 'memory receive')
    named = failure_type is StoreAccessBusyError
    faulted = failure_type is MemoryStoreLockError

    @contextmanager
    def busy(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == acquisition:
            if faulted:
                raise MemoryStoreLockError(errno.EIO, 'the memory store lock failed')
            raise failure_type('the store lock could not be acquired', **({'holder': holder} if named else {}))
        with locked(*args, **kwargs):
            yield

    with monkeypatch.context() as contention:
        contention.setattr(store, '_locked', busy)
        reply = manager.get_tool(operation).fn(**arguments)
    assert attempts == acquisition
    assert domain_rows(store) == before
    wire = json.loads(reply.content[0].text)
    assert wire['outcome'] == 'error'
    assert wire['error']['code'] == ('memory_store_lock_failed' if faulted else 'memory_store_busy')
    assert (wire['error']['retryable'], wire['error']['action_by']) == ((False, 'operator') if faulted else (True, 'agent'))
    assert 'This attempt did not apply the requested change' in wire['error']['message']
    # The request calendar shows the holder's start; the tests pin it to UTC.
    recorded = 'last recorded holder: memory receive in process 4242 since 2026-10-22T12:00:03+00:00'
    assert (recorded in wire['error']['message']) is named
    assert ('(EIO)' in wire['error']['message']) is faulted
    assert 'identical call' in wire['error']['action']

    applied = call(manager, operation, **arguments)
    assert applied['ok'] and applied['retry']['replayed'] is False, applied
    committed = domain_rows(store)
    assert committed != before
    replay = call(manager, operation, **arguments)
    assert replay['ok'] and replay['retry']['replayed'] is True, replay
    assert replay['outcome'] == applied['outcome']
    assert domain_rows(store) == committed


@pytest.mark.parametrize('obstruction', ['requests', 'slots'])
def test_a_retry_slot_that_cannot_be_taken_applies_nothing(harness, monkeypatch, obstruction):
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.retry_outcomes import _LEASE_STRIPES

    manager, store = harness
    monkeypatch.setattr(get_context(), 'notify_projection', lambda: True)
    arguments = mutation_arguments(manager, store, 'remember')
    before = domain_rows(store)
    requests = resolve_memory_store_location(get_context().config()).home / '.mutation-requests'
    # A file where the slots' directory belongs, or a directory at every slot's lease file.
    slots = [requests / f'{stripe:02x}.lock' for stripe in range(_LEASE_STRIPES)]
    if obstruction == 'requests':
        requests.write_bytes(b'')
        kind = 'EEXIST'
    else:
        for slot in slots:
            slot.mkdir(parents=True)
        kind = 'EACCES' if os.name == 'nt' else 'EISDIR'

    reply = manager.get_tool('remember').fn(**arguments)
    wire = json.loads(reply.content[0].text)
    assert (wire['error']['code'], wire['error']['retryable']) == ('memory_store_lock_failed', False)
    assert f'The memory store lock failed ({kind}).' in wire['error']['message']
    assert domain_rows(store) == before
    if obstruction == 'requests':
        requests.unlink()
    else:
        for slot in slots:
            slot.rmdir()
    assert call(manager, 'remember', **arguments)['retry']['replayed'] is False


def test_no_tool_asks_for_a_retry_key(harness):
    from daecore.server.tool_inventory import write_audit_tools

    manager, _ = harness
    assert write_audit_tools() == MUTATION_TOOLS
    assert not [tool.name for tool in manager.list_tools() if 'idempotency_key' in tool.parameters['properties']]


def test_a_citation_edit_reports_and_replays_each_change(harness):
    from daecore.memory.records.citations import CitationInput

    manager, store = harness
    old = store.remember('A measured latency bound.').record
    new = store.remember('A newer measured latency bound.').record
    record = store.remember('A supported claim.', citations=(CitationInput(old.id),)).record
    edge = record.citations[0]['edge_id']
    arguments = dict(id=record.id,
                     memory_revision=store.observe(record.id).memory_revision, model=None,
                     edit=[{'edge_id': edge, 'target_id': new.id}])
    changed = call(manager, 'update_citations', **arguments)
    (now,) = store.get(record.id).citations
    assert now['target_id'] == new.id
    assert changed['ok'] and changed['edited'] == [{'from': shown(edge), 'to': shown(now['edge_id'])}], changed
    # The identical retry replays the same mapping.
    replayed = call(manager, 'update_citations', **arguments)
    assert replayed['retry']['replayed'] and replayed['edited'] == changed['edited'], replayed


@pytest.mark.parametrize('short', [False, True], ids=['full-id', 'displayed-id'])
def test_citation_removal_retried_after_the_response_cache_expires_needs_a_new_read(harness, monkeypatch, short):
    from daecore.memory.records.citations import CitationInput

    manager, store = harness
    evidence = store.remember('A measured latency bound.').record
    record = store.remember('A supported claim.', citations=(CitationInput(evidence.id),)).record
    edge = record.citations[0]['edge_id']
    arguments = dict(id=shown(record.id),
                     memory_revision=store.observe(record.id).memory_revision,
                     remove=[shown(edge) if short else edge], model=None)
    changed = call(manager, 'update_citations', **arguments)
    assert changed['ok'] and changed['removed'] == [shown(edge)], changed
    before = counts(store)
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + RETRY_WINDOW_MS + 1) * 1_000_000)
    refused = call(manager, 'update_citations', **arguments)
    assert (refused['outcome'], refused['code']) == ('refused', 'memory_changed')
    # The earlier identical call did change the memory, so the refusal speaks for this attempt only.
    assert refused['error'].endswith('This attempt changed no memory.')
    assert counts(store) == before
    # A fresh read shows the removal in force: repeating it names a citation
    # the memory no longer holds, and nothing is written.
    reviewed = store.observe(record.id)
    assert reviewed.record.citations == []
    again = call(manager, 'update_citations', **dict(arguments, memory_revision=reviewed.memory_revision))
    assert (again['outcome'], again['code']) == ('refused', 'citation_edge_unknown'), again
    assert counts(store) == before


def test_a_reply_saved_with_a_since_retired_field_replays_without_it(harness):
    """A saved reply outlives an update by up to an hour; its replay returns what the ledger discloses now."""
    manager, store = harness
    arguments = dict(content='A decision saved just before an update.', model=None)
    saved = call(manager, 'remember', **arguments)
    connection = store.database._connection()
    ((digest, result_json),) = connection.execute(
        'SELECT request_digest, result_json FROM mutation_invocations').fetchall()
    # Replies to a save carried this field before the one-token change.
    earlier = {**json.loads(result_json), 'citations_revision': '0' * 32}
    connection.execute('UPDATE mutation_invocations SET result_json=? WHERE request_digest=?',
                       (json.dumps(earlier), digest))
    connection.commit()
    replayed = call(manager, 'remember', **arguments)
    assert replayed['retry']['replayed'] and replayed['id'] == saved['id']
    assert 'citations_revision' not in replayed


@pytest.mark.parametrize('content', ['\ud800', float('nan')])
def test_invalid_json_values_refuse_without_reserving_a_request(harness, content):
    manager, store = harness
    before = counts(store)
    result = call(manager, 'remember', content=content, model=None)
    assert not result['ok'] and result['code'] == 'invalid_request'
    assert counts(store) == before
    assert store.database._connection().execute('SELECT count(*) FROM mutation_invocations').fetchone()[0] == 0


def test_retry_matches_the_same_agent_across_sessions_and_nothing_else(harness, monkeypatch):
    from types import SimpleNamespace

    from daecore.server import mutations
    from tests._helpers.mcp_context import request_context

    manager, store = harness
    first_session, _ = request_context('codex')
    reconnected, _ = request_context('codex')
    other_agent, _ = request_context('claude-code')

    def workspace(name):
        monkeypatch.setattr(mutations, 'resolve_request_workspace',
                            lambda **_kwargs: SimpleNamespace(resolved=True, workspace_id=name))

    workspace('first-origin')
    original = call(manager, 'remember', content=BODY, model='declared-model', ctx=first_session)
    record_id = stored(store, original['id'])
    record_before = store.get(record_id).to_dict()
    events_before = [event.to_dict() for event in store.subject_events_for_record(record_id)]
    assert record_before['workspace_id'] == 'first-origin'

    replay = call(manager, 'remember', content=BODY, model='declared-model', ctx=reconnected)

    assert replay['retry']['replayed'] and replay['id'] == original['id']
    assert store.get(record_id).to_dict() == record_before
    assert [event.to_dict() for event in store.subject_events_for_record(record_id)] == events_before
    for changed in ({'ctx': other_agent}, {'model': 'a-different-declaration'}):
        arguments = {'content': BODY, 'model': 'declared-model', 'ctx': first_session, **changed}
        result = call(manager, 'remember', **arguments)
        assert not result['retry']['replayed'] and result['outcome'] == 'reaffirmed', result
    workspace('second-origin')
    moved = call(manager, 'remember', content=BODY, model='declared-model', ctx=first_session)
    assert not moved['retry']['replayed'] and moved['outcome'] == 'reaffirmed'


def test_lost_serialization_after_commit_does_not_repeat_memory_write(harness, monkeypatch):
    from daecore.server.packets import PendingToolResult

    manager, store = harness
    with monkeypatch.context() as lost:
        def unavailable(_self, _started):
            raise OSError('the response was lost after commit')

        lost.setattr(PendingToolResult, 'serialize', unavailable)
        with pytest.raises(OSError, match='response was lost'):
            call(manager, 'remember', content=BODY, model=None)
    before = counts(store)
    replay = call(manager, 'remember', content=BODY, model=None)
    assert replay['retry']['replayed'] and replay['outcome'] == 'created'
    assert counts(store) == before


def test_a_timed_out_write_commits_once_and_its_retry_reports_that_commit(harness, monkeypatch):
    import os
    import threading
    import time

    from daecore.relay_support import protocol
    from daecore.server import tool_runtime
    from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE

    manager, store = harness
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    # The containment watchdog for an overdue body must not end the test process.
    monkeypatch.setattr(os, '_exit', lambda _code: None)
    release, remember = threading.Event(), store.remember

    def held(*args, **kwargs):
        release.wait(10)
        return remember(*args, **kwargs)

    monkeypatch.setattr(store, 'remember', held)
    with pytest.raises(tool_runtime.MCPError) as timed_out:
        call(manager, 'remember', content=BODY, model=None)
    assert timed_out.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert 'identical retry within the hour is safe' in timed_out.value.message
    assert timed_out.value.data['action_by'] == 'agent'
    release.set()
    settle = time.monotonic() + 10
    while tool_runtime._active_worker_count() and time.monotonic() < settle:
        time.sleep(0.02)
    monkeypatch.setattr(store, 'remember', remember)
    before = counts(store)
    replay = call(manager, 'remember', content=BODY, model=None)
    assert replay['retry']['replayed'] and replay['outcome'] == 'created'
    assert counts(store) == before


def test_invalid_packet_rolls_back_domain_writes_before_commit(harness, monkeypatch):
    from daecore.server.tools import memory

    manager, store = harness
    original = memory.remember_packet

    def invalid(**options):
        result = original(**options)
        result['unapproved_result_field'] = 'must not commit'
        return result

    monkeypatch.setattr(memory, 'remember_packet', invalid)
    before = counts(store)
    with pytest.raises(ValueError, match='outside its declared contract'):
        call(manager, 'remember', content=BODY, model=None)
    assert counts(store) == before


def test_notification_failure_is_after_commit_and_does_not_change_the_outcome(harness, monkeypatch):
    manager, store = harness
    observed = []

    def unavailable():
        observed.append(counts(store))
        raise OSError('notification unavailable')

    monkeypatch.setattr(get_context(), 'notify_projection', unavailable)
    result = call(manager, 'remember', content=BODY, model=None)
    assert result['ok'] and result['outcome'] == 'created'
    assert observed == [counts(store)] and observed[0][0] == observed[0][1] == 1
    assert any(notice['code'] == 'projection_wakeup_deferred' for notice in result['notices'])
    replay = call(manager, 'remember', content=BODY, model=None)
    assert replay['ok'] and replay['retry']['replayed']
    assert len(observed) == 1, 'a replay must not repeat background notifications'


@pytest.mark.parametrize('failure_type', [OSError, MemoryStoreWriteError])
def test_uncertain_commit_error_guides_an_identical_retry_without_claiming_failure(harness, monkeypatch, failure_type):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation

    manager, store = harness
    complete = MutationInvocation.complete

    def committed_then_lost(self, *args, **kwargs):
        complete(self, *args, **kwargs)
        raise failure_type('commit confirmation unavailable')

    with monkeypatch.context() as uncertainty:
        uncertainty.setattr(MutationInvocation, 'complete', committed_then_lost)
        uncertain = call(manager, 'remember', content=BODY, model=None)
    assert not uncertain['ok'] and uncertain['code'] == 'mutation_outcome_unconfirmed'
    assert uncertain['retryable'] and 'may or may not have committed' in uncertain['error']
    # A fault that persists, such as a full disk, ends with the operator rather than repeated retries.
    assert uncertain['action'] == next_step('mutation_outcome_unconfirmed').action
    assert 'fails again' in uncertain['action'] and 'daecore doctor' in uncertain['action']
    before = counts(store)
    replay = call(manager, 'remember', content=BODY, model=None)
    assert replay['ok'] and replay['retry']['replayed'] and replay['outcome'] == 'created'
    assert counts(store) == before


def test_a_cancellation_interrupted_after_its_decision_is_saved_asks_for_the_identical_call(harness, monkeypatch):
    manager, store = harness
    first = store.remember(BODY).record
    replaced = call(manager, 'correct_memory', operation='replace', targets=reviewed_targets(store, [first.id]),
                    correction_reason='The limit changed.', model=None,
                    new_content='The corrected retry budget is bounded by elapsed time.')
    arguments = dict(correction_id=replaced['correction_id'], model=None)

    def interrupt(name):
        if name == 'correction-cancel-intent-committed':
            raise OSError('interrupted after the decision was saved')

    with monkeypatch.context() as interruption:
        interruption.setattr('daecore.testing.crashpoints.crashpoint', interrupt)
        pending = call(manager, 'revert_correction', **arguments)
    assert not pending['ok'] and (pending['code'], pending['by']) == ('correction_recovery_pending', 'agent')
    # The decision is kept and finishes on its own, so the agent repeats the call; nothing asks the operator yet.
    assert pending['retryable'] and pending['action'].startswith('Retry the identical call')
    finished = call(manager, 'revert_correction', **arguments)
    assert finished['ok'] and finished['outcome'] == 'reverted', finished
    assert store.get(first.id).is_current


def test_a_write_that_finds_erasure_recovery_owed_changes_nothing_and_asks_for_the_identical_call(
        harness, monkeypatch):
    from daecore.memory import publication

    manager, store = harness
    before = counts(store)
    current_generation, checks = publication.exclusion_generation, 0

    def owed_once_the_call_began(*args, **kwargs):
        # The call's own first check passes; an erasure decided since then meets the write at the store.
        nonlocal checks
        checks += 1
        if checks > 1:
            raise RuntimeError('the canonical view and exclusion authority need recovery')
        return current_generation(*args, **kwargs)

    with monkeypatch.context() as owed:
        owed.setattr(publication, 'exclusion_generation', owed_once_the_call_began)
        refused = call(manager, 'remember', content=BODY, model=None)
    assert checks == 2
    # The write never started, so the reply must not read as a commit whose outcome is unknown.
    assert not refused['ok'] and refused['code'] == 'memory_recovery_required', refused
    assert refused['retryable'] and 'this attempt changed no memory' in refused['error']
    assert refused['action'].startswith('Retry the identical call after recovery')
    assert counts(store) == before
    saved = call(manager, 'remember', content=BODY, model=None)
    assert saved['ok'] and saved['outcome'] == 'created' and not saved['retry']['replayed']


def test_a_call_still_running_when_its_hour_ends_asks_for_the_identical_call_again(harness, monkeypatch):
    manager, store = harness
    remember = store.remember

    def remember_as_the_hour_ends(*args, **kwargs):
        monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + RETRY_WINDOW_MS) * 1_000_000)
        return remember(*args, **kwargs)

    before = counts(store)
    with monkeypatch.context() as slow:
        slow.setattr(store, 'remember', remember_as_the_hour_ends)
        ended = call(manager, 'remember', content=BODY, model=None)
    # Nothing was wrong with the request, so the agent retries it unchanged.
    assert not ended['ok'] and (ended['outcome'], ended['by']) == ('error', 'agent')
    assert ended['code'] == 'retry_window_closed' and ended['retryable']
    assert counts(store) == before
    rerun = call(manager, 'remember', content=BODY, model=None)  # the identical call is a new action
    assert rerun['ok'] and not rerun['retry']['replayed'] and rerun['outcome'] == 'created'


def test_erasure_cleans_saved_identifiers_and_recreation_cannot_revive_them(harness, canonical_store_authority):
    manager, store = harness
    original = call(manager, 'remember', content=BODY, model=None)
    record = store.get(stored(store, original['id']))
    with store._locked():
        store.database.commit_erasure({record.id: record.incarnation_id})
    saved = store.database._connection().execute('SELECT result_json FROM mutation_invocations').fetchall()
    assert [row[0] for row in saved] == [None]
    assert store.database._connection().execute('SELECT count(*) FROM mutation_invocation_references').fetchone()[0] == 0
    recreated = store.remember(BODY).record
    assert recreated.incarnation_id != record.incarnation_id
    before = counts(store)

    replay = call(manager, 'remember', content=BODY, model=None)

    assert replay['outcome'] == 'created' and replay['retry']['replayed']
    assert replay['retry']['result_availability'] == 'unavailable'
    assert shown(record.id) not in json.dumps(replay) and 'id' not in replay
    assert counts(store) == before


@pytest.mark.parametrize('damaged', [True, False], ids=['disputed-history', 'over-budget'])
def test_a_checked_edit_refuses_an_unverifiable_component_and_allows_an_independent_one(harness, monkeypatch, damaged):
    from daecore.memory.canonical import correction_rows
    from daecore.memory.records.contracts import memory_id

    manager, store = harness
    old, independent = [store.remember(text).record for text in ('An old rule.', 'A separate rule.')]
    answer = call(manager, 'correct_memory', operation='replace', targets=reviewed_targets(store, [old.id]),
                  correction_reason='A revised rule.', new_content='A new rule.', model=None)
    assert answer['ok'], answer
    new = store.get(memory_id('A new rule.'))
    conn = store.database._connection()
    revision = store.observe(new.id).memory_revision
    if damaged:
        with conn:
            conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.invalid_at',?) "
                         "WHERE role='target' AND memory_id=?", ('2026-01-01T00:00:00Z', old.id))
    else:
        budget = correction_rows.WriteHistoryBudget
        monkeypatch.setattr(correction_rows, 'WriteHistoryBudget', lambda: budget(operations=0))
    before = counts(store)
    refused = call(manager, 'annotate_memory', id=new.id, memory_revision=revision, content='An annotation.', model=None)
    assert refused['code'] == ('correction_history_conflict' if damaged else 'correction_history_limit')
    assert not refused['ok'] and refused['outcome'] == 'refused'
    assert counts(store) == before and store.observe(new.id).memory_revision == revision
    allowed = call(manager, 'annotate_memory', id=independent.id, memory_revision=store.observe(independent.id).memory_revision,
                   content='An independent annotation.', model=None)
    assert allowed['ok'], allowed


def test_a_reviewed_repair_discards_the_replacement_and_requires_fresh_review(harness):
    manager, store = harness
    target = store.remember('The documented limit is five.').record
    retired = call(manager, 'correct_memory', operation='retire', targets=reviewed_targets(store, [target.id]),
                   correction_reason='Check this limit.', model=None)
    assert retired['ok'], retired
    undone = call(manager, 'revert_correction', correction_id=retired['correction_id'], model=None)
    assert undone['ok'], undone
    conn = store.database._connection()
    with conn:
        conn.execute('UPDATE records SET closing_operation_key=(SELECT operation_key FROM correction_operations) WHERE id=?',
                     (target.id,))
    reviewed = reviewed_targets(store, [target.id])
    arguments = dict(operation='replace', correction_reason='Adopt the confirmed limit.',
                     new_content='The documented limit is eight.', model=None)
    before = counts(store)
    receipts = conn.execute('SELECT count(*) FROM mutation_invocations WHERE outcome IS NOT NULL').fetchone()[0]
    refused = call(manager, 'correct_memory', targets=reviewed, **arguments)
    assert not refused['ok'] and refused['code'] == 'memory_changed', refused
    assert 'repaired' in refused['error'].lower()
    assert conn.execute('SELECT closing_operation_key FROM records WHERE id=?', (target.id,)).fetchone()[0] is None
    assert conn.execute('SELECT count(*) FROM mutation_invocations WHERE outcome IS NOT NULL').fetchone()[0] == receipts
    assert counts(store) == before
    refreshed = reviewed_targets(store, [target.id])
    assert refreshed != reviewed
    applied = call(manager, 'correct_memory', targets=refreshed, **arguments)
    assert applied['ok'] and applied['outcome'] == 'replaced', applied


def test_an_edit_reports_repair_of_a_connected_memory(harness):
    from daecore.memory.records.contracts import memory_id

    manager, store = harness
    old = store.remember('The old time limit.').record
    new_text = 'The revised time limit.'
    answer = call(manager, 'correct_memory', operation='replace', targets=reviewed_targets(store, [old.id]),
                  correction_reason='The limit changed.', new_content=new_text, model=None)
    assert answer['ok'], answer
    conn = store.database._connection()
    with conn:
        conn.execute('UPDATE records SET closing_operation_key=NULL WHERE id=?', (old.id,))
    current = store.observe(memory_id(new_text))
    args = dict(id=current.record.id, memory_revision=current.memory_revision, content='Applies to retries.', model=None)
    annotated = call(manager, 'annotate_memory', **args)
    assert annotated['ok'], annotated
    assert 'retirement_state_repaired' in {notice['code'] for notice in annotated['notices']}
    replay = call(manager, 'annotate_memory', **args)
    assert replay['retry']['replayed']
    assert 'retirement_state_repaired' in {notice['code'] for notice in replay['notices']}
    assert not store.database.retirement_conflicts({old.id})
    assert conn.execute("SELECT value FROM runtime_state WHERE key='retirement_repairs'").fetchone()[0] == '1'
