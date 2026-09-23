"""The six registered mutation tools share one durable retry boundary."""
import json
from contextlib import closing
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore.memory.citations import citations_revision_for
from daecore.memory.store import MemoryStore
from daecore.server.lifecycle import get_context
from daecore.storage.invocation_schema import MUTATION_TOOLS
from tests._server_test_helpers import _BASIC_TOML, close_server, configured_server
from tests.memory.test_mutation_invocations import BODY, NOW_MS, key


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
    packet = json.loads(result.content[0].text)
    assert len(result.content) == 1 and result.structured_content is None
    assert list(packet)[:2] == ['tool', 'duration_ms']
    assert TypeAdapter(get_type_hints(function)['return']).validate_python(packet, strict=True) == packet
    return packet


def counts(store):
    return tuple(store.backend._connection().execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                 for table in ('records', 'events', 'stamp_ledger', 'projection_outbox'))


@pytest.mark.parametrize('operation', sorted(MUTATION_TOOLS))
def test_every_mutator_replays_its_committed_outcome_without_domain_effects(harness, operation):
    manager, store = harness
    first = store.remember(BODY).record
    second = store.remember('A distinct retained fact supplies another correction target.').record
    parameters = {
        'remember': {'content': 'A separately authored durable constraint.'},
        'annotate_memory': {'target_memory_id': first.id, 'content': 'Applies to background workers too.'},
        'supersede_memory': {'target_memory_id': first.id, 'correction_reason': 'The limit changed.',
                             'new_content': 'The corrected retry budget is bounded by elapsed time.'},
        'merge_memories': {'target_memory_ids': [first.id, second.id], 'correction_reason': 'One coherent constraint.',
                           'new_content': 'Both retry count and elapsed time constrain background workers.'},
        'update_citations': {'id': first.id, 'citations_revision': citations_revision_for(first),
                             'add': [{'target_id': second.id}]},
    }
    if operation == 'revert_correction':
        retired = call(manager, 'supersede_memory', target_memory_id=first.id,
                       correction_reason='Retirement will be reversed.', model=None, idempotency_key=key(91))
        assert retired['ok'], retired
        parameters[operation] = {'correction_id': retired['correction_id']}
    arguments = dict(parameters[operation], model=None, idempotency_key=key())
    original = call(manager, operation, **arguments)
    assert original['ok'] and not original['retry']['replayed'], original
    before = counts(store)

    replay = call(manager, operation, **arguments)

    assert replay['ok'] and replay['retry']['replayed'], replay
    assert original['retry']['expires_at'] == replay['retry']['expires_at'] == '2027-01-18T08:00:00Z'
    ignored = {'duration_ms', 'notices', 'retry'}
    assert {k: v for k, v in replay.items() if k not in ignored} == {
        k: v for k, v in original.items() if k not in ignored}
    assert counts(store) == before


def test_tool_schema_requires_caller_key_on_exactly_the_mutation_tools(harness):
    from daecore.server.tool_runtime import write_audit_tools

    manager, _ = harness
    assert write_audit_tools() == MUTATION_TOOLS
    for tool in manager.list_tools():
        assert ('idempotency_key' in tool.parameters.get('required', [])) is (tool.name in MUTATION_TOOLS)


@pytest.mark.parametrize('content', ['\ud800', float('nan')])
def test_invalid_json_values_refuse_without_reserving_a_request(harness, content):
    manager, store = harness
    before = counts(store)
    result = call(manager, 'remember', content=content, model=None, idempotency_key=key())
    assert not result['ok'] and result['code'] == 'invalid_request'
    assert counts(store) == before
    assert store.backend._connection().execute('SELECT count(*) FROM mutation_invocations').fetchone()[0] == 0


def test_retry_preserves_the_original_author_across_client_and_session_changes(harness, monkeypatch):
    from types import SimpleNamespace

    from daecore.server import mutations
    from tests._helpers.mcp_context import request_context

    manager, store = harness
    original_host, _ = request_context('codex')
    another_host, _ = request_context('claude-code')
    monkeypatch.setattr(mutations, 'resolve_request_workspace',
                        lambda **_kwargs: SimpleNamespace(resolved=True, workspace_id='first-origin'))
    original = call(manager, 'remember', content=BODY, model='declared-model', idempotency_key=key(), ctx=original_host)
    record_before = store.get(original['id']).to_dict()
    events_before = [event.to_dict() for event in store.subject_events_for_record(original['id'])]
    assert record_before['workspace_id'] == 'first-origin'
    def changed_context(**_kwargs):
        raise AssertionError('a replay must not re-resolve mutable workspace attribution')
    monkeypatch.setattr(mutations, 'resolve_request_workspace', changed_context)

    replay = call(manager, 'remember', content=BODY, model='declared-model', idempotency_key=key(), ctx=another_host)

    assert replay['retry']['replayed'] and replay['id'] == original['id']
    assert store.get(original['id']).to_dict() == record_before
    assert [event.to_dict() for event in store.subject_events_for_record(original['id'])] == events_before
    changed = call(manager, 'remember', content=BODY, model='a-different-declaration', idempotency_key=key(), ctx=another_host)
    assert changed['code'] == 'idempotency_key_conflict' and not changed['ok']


def test_lost_serialization_after_commit_does_not_repeat_memory_write(harness, monkeypatch):
    from daecore.server.packets import PendingToolResult

    manager, store = harness
    with monkeypatch.context() as lost:
        def unavailable(_self, _started):
            raise OSError('the response was lost after commit')

        lost.setattr(PendingToolResult, 'serialize', unavailable)
        with pytest.raises(OSError, match='response was lost'):
            call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    before = counts(store)
    replay = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert replay['retry']['replayed'] and replay['outcome'] == 'created'
    assert counts(store) == before


def test_invalid_packet_rolls_back_domain_writes_before_commit(harness, monkeypatch):
    from daecore.server.tools import memory

    manager, store = harness
    original = memory._remember_result

    def invalid(outcome):
        result = original(outcome)
        result.packet['unapproved_result_field'] = 'must not commit'
        return result

    monkeypatch.setattr(memory, '_remember_result', invalid)
    before = counts(store)
    with pytest.raises(ValueError, match='outside its declared contract'):
        call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert counts(store) == before


def test_notification_failure_is_after_commit_and_does_not_change_the_outcome(harness, monkeypatch):
    manager, store = harness
    observed = []

    def unavailable():
        observed.append(counts(store))
        raise OSError('notification unavailable')

    monkeypatch.setattr(get_context(), 'notify_projection', unavailable)
    result = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert result['ok'] and result['outcome'] == 'created'
    assert observed == [counts(store)] and observed[0][0] == observed[0][1] == 1
    assert any(notice['code'] == 'projection_wakeup_deferred' for notice in result['notices'])
    replay = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert replay['ok'] and replay['retry']['replayed']
    assert len(observed) == 1, 'a replay must not repeat background notifications'


def test_uncertain_commit_error_guides_same_key_retry_without_claiming_failure(harness, monkeypatch):
    from daecore.memory.invocations import MutationInvocation

    manager, store = harness
    complete = MutationInvocation.complete

    def committed_then_lost(self, *args, **kwargs):
        complete(self, *args, **kwargs)
        raise OSError('commit confirmation unavailable')

    with monkeypatch.context() as uncertainty:
        uncertainty.setattr(MutationInvocation, 'complete', committed_then_lost)
        uncertain = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert not uncertain['ok'] and uncertain['code'] == 'mutation_outcome_unconfirmed'
    assert uncertain['retryable'] and 'same idempotency_key' in uncertain['error']
    before = counts(store)
    replay = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    assert replay['ok'] and replay['retry']['replayed'] and replay['outcome'] == 'created'
    assert counts(store) == before


def test_erasure_cleans_saved_identifiers_and_recreation_cannot_revive_them(harness, canonical_store_authority):
    manager, store = harness
    original = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())
    record = store.get(original['id'])
    with store._locked():
        store.backend.commit_erasure({record.id: record.incarnation_id})
    saved = store.backend._connection().execute('SELECT result_json FROM mutation_invocations').fetchall()
    assert [row[0] for row in saved] == [None]
    assert store.backend._connection().execute('SELECT count(*) FROM mutation_invocation_references').fetchone()[0] == 0
    recreated = store.remember(BODY).record
    assert recreated.incarnation_id != record.incarnation_id
    before = counts(store)

    replay = call(manager, 'remember', content=BODY, model=None, idempotency_key=key())

    assert replay['outcome'] == 'created' and replay['retry']['replayed']
    assert replay['retry']['result_availability'] == 'unavailable'
    assert record.id not in json.dumps(replay) and 'id' not in replay
    assert counts(store) == before
