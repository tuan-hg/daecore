"""Every mutating MCP tool records who wrote: the observed client and the declared model."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from daecore.evidence_identity import UnknownEvidenceReference
from daecore.memory.records.contracts import memory_id
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
)
from daecore.server.lifecycle import get_context as serving_context
from tests._helpers.evidence_ids import stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server

MUTATORS = ('remember', 'annotate_memory', 'correct_memory', 'revert_correction', 'update_citations')
READS = ('recall', 'browse', 'recent_context', 'inspect', 'health')


def _codex_ctx():
    return SimpleNamespace(session=SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name='Codex')),
        _connection=SimpleNamespace(protocol_version='2025-06-18', state={}),
    ))


@pytest.fixture
def tools(manual_memory_projection):
    server, _ = configured_server(_BASIC_TOML)
    serving_context().memory_store().list_events()
    return {tool.name: tool for tool in server.mcp._tool_manager.list_tools()}


def _packet(result) -> dict:
    return shown_packet(result)


def _events(store, record_id: str, event_type: str):
    # Tool responses name records by their short form; storage keys them canonically.
    return [event for event in store.subject_events_for_record(stored(store, record_id))
            if event.event_type.value == event_type]


@pytest.mark.parametrize('value,expected', [
    (None, None), ('claude-test', 'claude-test'), ('  gpt-5 ', 'gpt-5'), ('Claude-Test', 'Claude-Test'),
])
def test_declared_model_keeps_exact_spelling_after_trimming(value, expected) -> None:
    assert declared_model(value) == expected


@pytest.mark.parametrize('value', ['', '   ', 'gpt\x00', 'a\tb', '\tgpt', 'gpt\n', 'x' * 201, 7, True, ['claude']])
def test_declared_model_refuses_blank_control_overlong_and_non_text(value) -> None:
    with pytest.raises(InvalidModelDeclaration):
        declared_model(value)


@pytest.mark.parametrize('runtime,expected', [
    (None, None), ('', None), ('   ', None), ('unknown', None), ('codex', 'codex'), ('claude-code', 'claude-code'),
])
def test_declared_client_never_records_the_missing_client_sentinel(runtime, expected) -> None:
    assert declared_client(runtime) == expected


def test_every_mutator_requires_the_model_key_and_admits_null(tools) -> None:
    for name in MUTATORS:
        schema = tools[name].parameters
        assert 'model' in schema['required'], name
        declared = schema['properties']['model']
        assert {'type': 'string'} in declared['anyOf'] and {'type': 'null'} in declared['anyOf'], name
        assert 'default' not in declared, name
        arg_model = tools[name].fn_metadata.arg_model
        # Every other required argument valid, so only the missing model refuses.
        valid = {'operation': 'retire', 'targets': [{'id': 'x', 'memory_revision': 'x'}]}
        with pytest.raises(ValidationError, match='model'):
            arg_model.model_validate({
                field: valid.get(field, 'x') for field in schema['required'] if field != 'model'})
    for name in READS:
        assert 'model' not in tools[name].parameters['properties'], name


@pytest.mark.parametrize('bad', ['', '   ', 'gpt\x00', '\tgpt', 'gpt\n', 'x' * 201, 7])
def test_an_invalid_model_declaration_refuses_before_any_write(tools, bad) -> None:
    store = serving_context().memory_store()
    target = store.remember('a target the refused calls must leave untouched').record
    second = store.remember('a second target the refused merge must leave untouched').record
    events_before = len(store.list_events())
    calls = {
        'remember': dict(content='an unrecorded write'),
        'annotate_memory': dict(id=target.id, content='an unrecorded note', **tool_revision_arguments(target.id)),
        'correct_memory': dict(operation='merge', new_content='x', correction_reason='y',
                               **correction_arguments([target.id, second.id])),
        'revert_correction': dict(correction_id='corr_' + 'f' * 64),
    }
    for name, kwargs in calls.items():
        packet = _packet(tools[name].fn(model=bad, ctx=None, **kwargs))
        assert packet['ok'] is False and packet['outcome'] == 'refused', (name, packet)
        assert packet['code'] == 'invalid_model' and packet['error'], (name, packet)
    assert len(store.list_events()) == events_before
    assert store.get(memory_id('an unrecorded write')) is None
    assert store.get(target.id).is_current and 'annotations' not in store.get(target.id).metadata
    assert store.get(second.id).is_current


def _decision_writer(store, entry):
    from tests._helpers.stored_corrections import stored_decision

    participant = store.database.timeline_participants([entry])[entry.event_id]
    decision = stored_decision(store.database, participant['operation_id'])
    if entry.event_type.value == 'correction_reverted':
        assert entry.event_id in {slot['undo_entry_id'] for slot in decision['participants']}
        return decision['undo']['attribution']
    assert entry.event_id in {slot['entry_id'] for slot in decision['participants'] if slot['role'] == 'target'}
    return decision['operation']['attribution']


def test_writes_record_the_observed_client_and_the_declared_model(tools) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()

    created = _packet(tools['remember'].fn(content='the pool size is eight', model='claude-test', ctx=ctx))
    record_id = created['id']
    creation = _events(store, record_id, 'created')[-1].metadata
    assert creation['client'] == 'codex' and creation['model'] == 'claude-test'
    assert isinstance(creation['session'], str) and creation['session']

    # An exact duplicate reaffirms; the contributor is recorded, the creator kept.
    _packet(tools['remember'].fn(content='the pool size is eight', model='gpt-test', ctx=ctx))
    reaffirmed = _events(store, record_id, 'reaffirmed')[-1].metadata
    assert reaffirmed == {
        'client': 'codex', 'model': 'gpt-test', 'session': creation['session'],
        'model_attribution': {'source': 'caller_declared', 'declared_model': 'gpt-test'},
        'assertion': {'origin': 'authored', 'origin_subtype': 'codex', 'workspace_id': None},
    }
    assert _events(store, record_id, 'created')[-1].metadata['model'] == 'claude-test'

    # A caller without a client and with an unknown model stores null, not a placeholder.
    noted = _packet(tools['annotate_memory'].fn(
        **tool_revision_arguments(record_id),
        id=record_id, content='Checked on the cluster.', model=None, ctx=None,
    ))
    assert noted['ok'] and noted['id'] == record_id
    # A note records no event; it names its writer itself.
    note = store.get(stored(store, record_id)).metadata['annotations'][-1]
    assert set(note) == {'note_id', 'revision', 'content', 'client', 'model', 'at'}
    assert note['client'] is None and note['model'] is None
    assert 'unknown' not in json.dumps(note) and 'host-agent' not in json.dumps(note)

    replaced = _packet(tools['correct_memory'].fn(
        **correction_arguments(record_id),
        operation='replace', correction_reason='the pool grew',
        new_content='the pool size is ten', model='claude-test', ctx=ctx,
    ))
    assert replaced['ok']
    superseded = _decision_writer(store, _events(store, record_id, 'superseded')[-1])
    assert superseded['client'] == 'codex' and superseded['model'] == 'claude-test'
    winner = store.get(stored(store, replaced['id']))
    assert _events(store, winner.id, 'created')[-1].metadata['model'] == 'claude-test'
    authored = winner.metadata['authors'][-1]
    assert authored['action'] == 'authored' and authored['client'] == 'codex' and authored['model'] == 'claude-test'
    assert 'runtime' not in authored
    superseded_entry = store.get(stored(store, record_id)).metadata['authors'][-1]
    assert superseded_entry['action'] == 'superseded' and superseded_entry['client'] == 'codex'

    reverted = _packet(tools['revert_correction'].fn(
        correction_id=replaced['correction_id'], model='claude-test', ctx=None,
    ))
    assert reverted['ok']
    undo = _decision_writer(store, _events(store, record_id, 'correction_reverted')[-1])
    assert undo['client'] is None and undo['model'] == 'claude-test'
    assert store.get(stored(store, record_id)).metadata['authors'][-1]['client'] is None


def test_non_mcp_writes_keep_unknown_attribution_null(tools) -> None:
    store = serving_context().memory_store()
    record = store.remember('an operator write with no declared model').record
    creation = _events(store, record.id, 'created')[-1].metadata
    assert creation['client'] is None and creation['model'] is None and creation['session'] is None


def test_similarity_hint_keeps_authorship_on_the_new_memory(tools, monkeypatch) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()
    created = _packet(tools['remember'].fn(content='The connection pool has eight slots.', model='creator', ctx=ctx))
    record_id = stored(store, created['id'])
    monkeypatch.setattr(serving_context(), 'probe_similar_memory', lambda _content, *, limit, on_ready: [(record_id, 0.99)])

    repeated = _packet(tools['remember'].fn(content='Eight slots are available in the pool.', model='contributor', ctx=ctx))

    assert repeated['outcome'] == 'created' and repeated['id'] != created['id']
    new_id = stored(store, repeated['id'])
    event = _events(store, new_id, 'created')[-1]
    assert event.metadata['client'] == 'codex' and event.metadata['model'] == 'contributor'
    assert _events(store, record_id, 'created')[-1].metadata['model'] == 'creator'
    assert _events(store, record_id, 'reinforced') == []
    assert store.get(memory_id('Eight slots are available in the pool.')).id == new_id


def test_merge_and_revert_keep_their_own_attribution_on_every_target(tools) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()
    ids = [_packet(tools['remember'].fn(content=body, model='creator', ctx=ctx))['id']
           for body in ('Pool size is eight.', 'Pool maximum is eight.')]

    merged = _packet(tools['correct_memory'].fn(
        **correction_arguments(ids),
        operation='merge', new_content='The pool allows eight connections.',
        correction_reason='Combine duplicate facts.', model='merger', ctx=ctx,
    ))

    assert merged['ok'], merged
    assert _events(store, merged['id'], 'created')[-1].metadata['model'] == 'merger'
    for record_id in ids:
        event = _events(store, record_id, 'superseded')[-1]
        writer = _decision_writer(store, event)
        assert writer['client'] == 'codex' and writer['model'] == 'merger'
        assert _events(store, record_id, 'created')[-1].metadata['model'] == 'creator'

    reverted = _packet(tools['revert_correction'].fn(
        correction_id=merged['correction_id'], model='reviewer', ctx=None,
    ))

    assert reverted['ok'], reverted
    for record_id in ids:
        event = _events(store, record_id, 'correction_reverted')[-1]
        writer = _decision_writer(store, event)
        assert writer['client'] is None and writer['model'] == 'reviewer'
        assert store.get(stored(store, record_id)).metadata['authors'][-1]['model'] == 'reviewer'
    # The replacement the merge created is removed; only its targets carry the undo's author.
    with pytest.raises(UnknownEvidenceReference):
        stored(store, merged['id'])


EPISODE = '7f8c2f0e-6a6b-4c5e-9d3f-2b7a1c9e4d10'


def _codex_meta(*, model='gpt-6-astra', turn='turn-1'):
    """The metadata Codex sends with every tool call (captured from Codex 0.160.1)."""
    return {'progressToken': 0, 'callId': 'call-' + turn,
            'x-codex-turn-metadata': {'session_id': 'host-thread', 'thread_id': 'host-thread', 'turn_id': turn,
                                      'model': model, 'reasoning_effort': 'medium', 'codex_version': '0.160.1'}}


def _host_ctx(*, meta=None, **report):
    ctx = _codex_ctx()
    ctx.request_context = SimpleNamespace(meta={**(meta if meta is not None else _codex_meta(**report)),
                                                'daecore/episode': EPISODE})
    return ctx


@pytest.mark.parametrize('operation', [*MUTATORS, 'correct_memory merge'])
@pytest.mark.parametrize('host_evidence', [False, True])
def test_each_mutator_persists_resolved_evidence_and_unknown_notices(tools, operation, host_evidence):
    from daecore.memory.records.schema import MemoryEvent

    store = serving_context().memory_store()
    first = store.remember('A reusable constraint for the background queue.').record
    second = store.remember('Measured capacity of that background queue.').record
    arguments = {
        'remember': {'content': 'A new limit for the queue.'},
        'annotate_memory': {'id': first.id, 'content': 'Also applies on weekends.',
                            **tool_revision_arguments(first.id)},
        'correct_memory': {'operation': 'replace', 'correction_reason': 'Measured again.',
                           **correction_arguments(first.id),
                           'new_content': 'The queue now permits twelve jobs.'},
        'correct_memory merge': {'operation': 'merge', 'new_content': 'One queue constraint.',
                                 **correction_arguments([first.id, second.id]),
                                 'correction_reason': 'Combine supporting observations.'},
        'update_citations': {'id': first.id,
                             **tool_revision_arguments(first.id),
                             'add': [{'target_id': second.id}]},
    }
    if operation == 'revert_correction':
        retired = _packet(tools['correct_memory'].fn(
            **correction_arguments(first.id),
            operation='retire', correction_reason='Retire then restore.', model=None))
        arguments[operation] = {'correction_id': retired['correction_id']}
    kwargs = {**arguments[operation], 'model': None}
    ctx = _host_ctx() if host_evidence else _codex_ctx()
    before = {e.event_id for e in store.list_events()}
    packet = _packet(tools[operation.split()[0]].fn(**kwargs, ctx=ctx))
    assert packet['ok'], packet
    codes = {notice['code'] for notice in packet.get('notices', [])}
    assert ('authoring_model_unknown' in codes) is (not host_evidence)
    if operation == 'annotate_memory':
        # A note records no event: the resolved model is stored on the note itself.
        (note,) = store.get(first.id).metadata['annotations']
        assert note['model'] == ('gpt-6-astra' if host_evidence else None)
        assert not [e for e in store.list_events() if e.event_id not in before]
        return
    if operation.startswith('correct_memory') or operation == 'revert_correction':
        from tests._helpers.stored_corrections import stored_decision

        (correction_id,) = store.database.matching_correction_ids(packet['correction_id'], limit=2)
        decision = stored_decision(store.database, correction_id)
        writer = decision['undo' if operation == 'revert_correction' else 'operation']['attribution']
        assert writer['model'] == ('gpt-6-astra' if host_evidence else None)
        assert writer['model_attribution']['source'] == ('host_reported' if host_evidence else 'unknown')
    events = [event for event in store.list_events() if event.event_id not in before and (
        'model' in event.metadata or event.event_type.value in ('superseded', 'correction_reverted'))]
    assert events
    for event in events:
        writer = (_decision_writer(store, event) if event.event_type.value in ('superseded', 'correction_reverted')
                  else event.metadata)
        evidence = writer['model_attribution']
        assert evidence['source'] == ('host_reported' if host_evidence else 'unknown')
        assert evidence['declared_model'] is None
        assert writer['model'] == ('gpt-6-astra' if host_evidence else None)
        assert MemoryEvent.from_dict(event.to_dict()).to_dict() == event.to_dict()
        if host_evidence:
            assert evidence['host_report'] == {
                'host': 'codex', 'basis': 'execution_step', 'model': 'gpt-6-astra', 'session_id': 'host-thread',
                'turn_id': 'turn-1', 'agent_id': None, 'tool_call_id': 'call-turn-1'}
            assert writer['session'] == EPISODE


def test_switch_does_not_relabel_a_retried_write_but_next_write_uses_new_model(tools):
    store = serving_context().memory_store()
    kwargs = {'content': 'A call whose response may be lost.', 'model': None}
    original = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx()))
    before = [e.to_dict() for e in store.list_events()]
    replay = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx(model='gpt-6-sol', turn='turn-2')))
    assert replay['retry']['replayed'] and replay['id'] == original['id']
    assert [e.to_dict() for e in store.list_events()] == before
    kwargs['content'] = 'A different write after the model changed.'
    new = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx(model='gpt-6-sol', turn='turn-3')))
    event = _events(store, new['id'], 'created')[-1]
    assert event.metadata['model'] == 'gpt-6-sol'
    assert event.metadata['model_attribution']['host_report']['turn_id'] == 'turn-3'
    # Evidence belongs to its own call: a later call without it is not relabeled.
    kwargs['content'] = 'A write whose call carried no host metadata.'
    bare = _packet(tools['remember'].fn(**kwargs, ctx=_codex_ctx()))
    assert _events(store, bare['id'], 'created')[-1].metadata['model'] is None


def test_unknown_retry_keeps_unknown_even_when_host_evidence_becomes_available(tools):
    kwargs = {'content': 'Do not rewrite the first committed attribution.', 'model': None}
    _packet(tools['remember'].fn(**kwargs, ctx=_codex_ctx()))
    replay = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx()))
    assert replay['retry']['replayed']
    assert 'authoring_model_unknown' in {n['code'] for n in replay['notices']}
    event = _events(serving_context().memory_store(), replay['id'], 'created')[-1]
    assert event.metadata['model'] is None


def test_conflicting_model_evidence_is_visible_and_retains_both_values(tools):
    kwargs = {'content': 'A contribution with conflicting model labels.', 'model': 'caller-model'}
    packet = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx()))
    assert packet['ok']
    assert 'authoring_model_conflict' in {n['code'] for n in packet['notices']}
    event = _events(serving_context().memory_store(), packet['id'], 'created')[-1]
    assert event.metadata['model'] == 'gpt-6-astra'
    assert event.metadata['model_attribution']['declared_model'] == 'caller-model'
    # Exact inspection carries this evidence in the events it reads on request;
    # annotations' materialized views keep their existing shape and effective model.
    inspected = _packet(tools['inspect'].fn(id=packet['id'], include=['events']))
    assert 'caller-model' in json.dumps(inspected) and 'host_reported' in json.dumps(inspected)


@pytest.mark.parametrize('declared', ['GPT 6 Astra', 'gpt_6.astra', 'gpt-6-astra', 'GPT-6', 'GPT6', 'gpt'])
def test_the_reported_model_in_another_spelling_or_by_its_family_is_no_conflict(tools, declared):
    # Instructions often name only the family, such as GPT-6, while the host reports the exact model.
    kwargs = {'content': f'A contribution whose caller names the model as {declared}.', 'model': declared}
    packet = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx()))
    assert packet['ok']
    assert 'authoring_model_conflict' not in {n['code'] for n in packet.get('notices', ())}
    event = _events(serving_context().memory_store(), packet['id'], 'created')[-1]
    assert event.metadata['model'] == 'gpt-6-astra'
    assert event.metadata['model_attribution']['declared_model'] == declared


@pytest.mark.parametrize(('declared', 'reported'), [
    pytest.param('GPT-6.2', 'gpt-6.3-astra', id='another-version'),
    pytest.param('gpt-6', 'gpt-60', id='a-name-that-only-starts-alike'),
    pytest.param('gpt-6.3-astra-pro', 'gpt-6.3-astra', id='more-than-the-host-reports'),
    pytest.param('astra', 'gpt-6.3-astra', id='words-from-the-middle'),
])
def test_another_model_or_version_is_still_a_conflict(tools, declared, reported):
    kwargs = {'content': f'A contribution declared as {declared}.', 'model': declared}
    packet = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx(model=reported)))
    assert packet['ok']
    assert 'authoring_model_conflict' in {n['code'] for n in packet['notices']}
    event = _events(serving_context().memory_store(), packet['id'], 'created')[-1]
    assert event.metadata['model'] == reported


def _malformed(change):
    meta = _codex_meta()
    change(meta)
    return meta


@pytest.mark.parametrize('meta', [
    _malformed(lambda meta: meta.update({'x-codex-turn-metadata': 'gpt-6-astra'})),
    _malformed(lambda meta: meta['x-codex-turn-metadata'].pop('model')),
    _malformed(lambda meta: meta['x-codex-turn-metadata'].update(model=7)),
    _malformed(lambda meta: meta['x-codex-turn-metadata'].update(turn_id=None)),
    _malformed(lambda meta: meta['x-codex-turn-metadata'].update(session_id='')),
    _malformed(lambda meta: meta.pop('callId')),
    _malformed(lambda meta: meta.update(callId=['call-1'])),
], ids=['not-an-object', 'no-model', 'model-not-text', 'no-turn', 'empty-session', 'no-call-id',
        'call-id-not-text'])
def test_malformed_host_evidence_retains_the_declared_model(tools, meta):
    ctx = _host_ctx(meta=meta)
    packet = _packet(tools['remember'].fn(content='Keep valid declared provenance.', model='declared', ctx=ctx))
    assert packet['ok']
    assert 'authoring_model_evidence_unavailable' in {n['code'] for n in packet['notices']}
    event = _events(serving_context().memory_store(), packet['id'], 'created')[-1]
    assert event.metadata['model'] == 'declared'


def test_host_evidence_cannot_repair_an_invalid_required_declaration(tools):
    kwargs = {'content': 'Must not write this invalid request.', 'model': ''}
    packet = _packet(tools['remember'].fn(**kwargs, ctx=_host_ctx()))
    assert packet['code'] == 'invalid_model' and not packet['ok']
    assert serving_context().memory_store().get(memory_id(kwargs['content'])) is None


def test_model_spellings_meet_in_filters_and_groups_but_stay_as_declared(tools):
    # A display name from an agent's instructions and the API's dashed ID are one model.
    spellings = ('Claude Opus 5.5', 'claude-opus-5.5', 'claude_opus 5.5', 'claude-opus-5-5')
    for index, model in enumerate((*spellings, 'gpt-6.1-sol')):
        packet = _packet(tools['remember'].fn(content=f'Settled decision number {index} for the queue.',
                                              model=model, ctx=_codex_ctx()))
        assert packet['ok'], packet
    found = _packet(tools['browse'].fn(query={'where': {'id_prefix': ['mem_'], 'created_by': {'model': 'CLAUDE-OPUS 5.5'}}},
                                       workspaces='all'))
    assert sorted(item['created_by']['model'] for item in found['items']) == sorted(spellings)
    stats = _packet(tools['fetch_stats'].fn(query={'where': {'id_prefix': ['mem_']}, 'group': ['creator_model']},
                                            workspaces='all'))
    buckets = {bucket['key']['creator_model']: bucket['records'] for bucket in stats['groups']['buckets']}
    # One model in several spellings is one group, shown in its first-sorting
    # spelling when no spelling is the most frequent.
    assert buckets == {'Claude Opus 5.5': 4, 'gpt-6.1-sol': 1}
