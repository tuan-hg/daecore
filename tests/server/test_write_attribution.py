"""Every mutating MCP tool records who wrote: the observed client and the declared model."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from daecore.memory.invocations import new_mutation_key
from daecore.memory.schema import memory_id
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
)
from daecore.server.lifecycle import get_context as serving_context
from tests._server_test_helpers import _BASIC_TOML, configured_server

MUTATORS = ('remember', 'annotate_memory', 'supersede_memory', 'merge_memories', 'revert_correction',
            'update_citations')
READS = ('recall', 'timeline', 'recent_context', 'inspect', 'health')


def _codex_ctx():
    return SimpleNamespace(session=SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name='Codex')),
        _connection=SimpleNamespace(protocol_version='2025-06-18', state={}),
    ))


@pytest.fixture
def tools():
    server, _ = configured_server(_BASIC_TOML)
    serving_context().memory_store().list_events()
    return {tool.name: tool for tool in server.mcp._tool_manager.list_tools()}


def _packet(result) -> dict:
    return json.loads(result.content[0].text)


def _events(store, record_id: str, event_type: str):
    return [event for event in store.subject_events_for_record(record_id)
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
        with pytest.raises(ValidationError):
            arg_model.model_validate({
                field: 'x' for field in schema['required'] if field != 'model'
            } | {field: ['x'] for field in ('target_memory_ids',) if field in schema['required']})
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
        'annotate_memory': dict(target_memory_id=target.id, content='an unrecorded note'),
        'supersede_memory': dict(target_memory_id=target.id, correction_reason='unrecorded'),
        'merge_memories': dict(target_memory_ids=[target.id, second.id], new_content='x', correction_reason='y'),
        'revert_correction': dict(correction_id='corr_' + 'f' * 64),
    }
    for name, kwargs in calls.items():
        packet = _packet(tools[name].fn(idempotency_key=new_mutation_key(), model=bad, ctx=None, **kwargs))
        assert packet['ok'] is False and packet['outcome'] == 'refused', (name, packet)
        assert packet['code'] == 'invalid_model' and packet['error'], (name, packet)
    assert len(store.list_events()) == events_before
    assert store.get(memory_id('an unrecorded write')) is None
    assert store.get(target.id).is_current and 'annotations' not in store.get(target.id).metadata
    assert store.get(second.id).is_current


def test_writes_record_the_observed_client_and_the_declared_model(tools) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()

    created = _packet(tools['remember'].fn(idempotency_key=new_mutation_key(), content='the pool size is eight', model='claude-test', ctx=ctx))
    record_id = created['id']
    creation = _events(store, record_id, 'created')[-1].metadata
    assert creation['client'] == 'codex' and creation['model'] == 'claude-test'
    assert isinstance(creation['session'], str) and creation['session']

    # An exact duplicate reaffirms; the contributor is recorded, the creator kept.
    _packet(tools['remember'].fn(idempotency_key=new_mutation_key(), content='the pool size is eight', model='gpt-test', ctx=ctx))
    reaffirmed = _events(store, record_id, 'reaffirmed')[-1].metadata
    assert reaffirmed == {'client': 'codex', 'model': 'gpt-test', 'session': creation['session']}
    assert _events(store, record_id, 'created')[-1].metadata['model'] == 'claude-test'

    # A caller without a client and with an unknown model stores null, not a placeholder.
    noted = _packet(tools['annotate_memory'].fn(
        idempotency_key=new_mutation_key(), target_memory_id=record_id, content='Checked on the cluster.', model=None, ctx=None,
    ))
    assert noted['ok'] and noted['id'] == record_id
    annotated = _events(store, record_id, 'annotated')[-1].metadata
    assert annotated['client'] is None and annotated['model'] is None
    note = store.get(record_id).metadata['annotations'][-1]
    assert set(note) == {'event_id', 'revision', 'content', 'citations', 'client', 'model', 'at'}
    assert note['client'] is None and note['model'] is None
    assert 'unknown' not in json.dumps(note) and 'host-agent' not in json.dumps(note)

    replaced = _packet(tools['supersede_memory'].fn(
        idempotency_key=new_mutation_key(), target_memory_id=record_id, correction_reason='the pool grew',
        new_content='the pool size is ten', model='claude-test', ctx=ctx,
    ))
    assert replaced['ok']
    superseded = _events(store, record_id, 'superseded')[-1].metadata
    assert superseded['client'] == 'codex' and superseded['model'] == 'claude-test'
    winner = store.get(replaced['id'])
    assert _events(store, winner.id, 'created')[-1].metadata['model'] == 'claude-test'
    authored = winner.metadata['authors'][-1]
    assert authored['action'] == 'authored' and authored['client'] == 'codex' and authored['model'] == 'claude-test'
    assert 'runtime' not in authored
    superseded_entry = store.get(record_id).metadata['authors'][-1]
    assert superseded_entry['action'] == 'superseded' and superseded_entry['client'] == 'codex'

    reverted = _packet(tools['revert_correction'].fn(
        idempotency_key=new_mutation_key(), correction_id=replaced['correction_id'], model='claude-test', ctx=None,
    ))
    assert reverted['ok']
    undo = _events(store, record_id, 'correction_reverted')[-1].metadata
    assert undo['client'] is None and undo['model'] == 'claude-test'
    assert store.get(record_id).metadata['authors'][-1]['client'] is None


def test_non_mcp_writes_keep_unknown_attribution_null(tools) -> None:
    store = serving_context().memory_store()
    record = store.remember('an operator write with no declared model').record
    creation = _events(store, record.id, 'created')[-1].metadata
    assert creation['client'] is None and creation['model'] is None and creation['session'] is None


def test_near_duplicate_records_the_contributor_on_the_retained_memory(tools) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()
    created = _packet(tools['remember'].fn(idempotency_key=new_mutation_key(), content='The connection pool has eight slots.', model='creator', ctx=ctx))
    record_id = created['id']
    store.configure_near_duplicate_probe(threshold=0.94, probe=lambda _content: (record_id, 0.99))

    repeated = _packet(tools['remember'].fn(idempotency_key=new_mutation_key(), content='Eight slots are available in the pool.', model='contributor', ctx=ctx))

    assert repeated['outcome'] == 'near_duplicate' and repeated['id'] == record_id
    event = _events(store, record_id, 'reinforced')[-1]
    assert event.metadata['client'] == 'codex' and event.metadata['model'] == 'contributor'
    assert event.metadata['lifecycle_credit'] is False
    assert _events(store, record_id, 'created')[-1].metadata['model'] == 'creator'
    assert store.get(memory_id('Eight slots are available in the pool.')) is None


def test_merge_and_revert_keep_their_own_attribution_on_every_target(tools) -> None:
    store = serving_context().memory_store()
    ctx = _codex_ctx()
    ids = [_packet(tools['remember'].fn(idempotency_key=new_mutation_key(), content=body, model='creator', ctx=ctx))['id']
           for body in ('Pool size is eight.', 'Pool maximum is eight.')]

    merged = _packet(tools['merge_memories'].fn(
        idempotency_key=new_mutation_key(), target_memory_ids=ids, new_content='The pool allows eight connections.',
        correction_reason='Combine duplicate facts.', model='merger', ctx=ctx,
    ))

    assert merged['ok'], merged
    assert _events(store, merged['id'], 'created')[-1].metadata['model'] == 'merger'
    for record_id in ids:
        event = _events(store, record_id, 'superseded')[-1]
        assert event.metadata['client'] == 'codex' and event.metadata['model'] == 'merger'
        assert _events(store, record_id, 'created')[-1].metadata['model'] == 'creator'

    reverted = _packet(tools['revert_correction'].fn(
        idempotency_key=new_mutation_key(), correction_id=merged['correction_id'], model='reviewer', ctx=None,
    ))

    assert reverted['ok'], reverted
    for record_id in ids:
        event = _events(store, record_id, 'correction_reverted')[-1]
        assert event.metadata['client'] is None and event.metadata['model'] == 'reviewer'
        assert store.get(record_id).metadata['authors'][-1]['model'] == 'reviewer'
    assert store.get(merged['id']).metadata['authors'][-1]['model'] == 'reviewer'
