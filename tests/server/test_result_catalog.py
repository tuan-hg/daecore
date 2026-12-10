"""Code consumers discover and validate the actual public reply contract."""
from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from typing import get_type_hints

import pytest
from jsonschema import Draft202012Validator, ValidationError
from mcp.client import Client

from daecore.agent_use.capabilities import RESULT_CONTRACTS_URI
from daecore.agent_use.features import AgentFeatures, bind_features
from daecore.server.application import create_application
from daecore.server.packets import envelope, reply_body
from daecore.server.rendering import ReplyView
from daecore.server.result_catalog import public_result_schema, result_catalog
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._helpers.memory_revisions import revision_token
from tests.server.test_recall_support import served as served


def test_document_reply_contracts_describe_workspace_counts_other_files_and_reader_notes():
    from daecore.server.tools.admin import health
    from daecore.server.tools.inspect import inspect
    from daecore.server.tools.recall import recall

    schemas = {fn.__name__: public_result_schema(fn.__name__, get_type_hints(fn)['return'],
                                                 AgentFeatures(classifier_installed=False))
               for fn in (health, recall, inspect)}
    definitions = schemas['health']['anyOf'][0]['$defs']
    # A workspace row names its workspace; each count appears only when it reports something.
    assert set(definitions['WorkspaceFiles']['required']) == {'workspace'}
    assert set(definitions['WorkspaceFiles']['properties']) == {
        'workspace', 'out_of_date', 'not_indexed_yet', 'left_out', 'flagged_files', 'offer_cleanup'}
    assert definitions['WorkspaceFiles']['properties']['offer_cleanup']['const'] is True
    locations = schemas['recall']['anyOf'][0]['$defs']['FileLocation']
    assert set(locations['required']) == {'workspace', 'source_path'}
    other = schemas['recall']['anyOf'][0]['$defs']['OtherLocations']
    validator = Draft202012Validator({**other, '$defs': schemas['recall']['anyOf'][0]['$defs']})
    files = [{'workspace': 'test', 'source_path': f'{i}.md'} for i in range(4)]
    for count, examples in [(0, []), (1, []), (1, files[:2]), (4, files), (4, files[:1]), (2, [files[0]] * 2)]:
        assert not validator.is_valid({'count': count, 'files': examples})
    assert validator.is_valid({'count': 5, 'files': files[:3]})
    definitions = schemas['inspect']['anyOf'][1]['$defs']
    assert 'section' in definitions['PassageContext']['properties']
    assert 'parent' not in definitions['PassageContext']['properties']
    assert {'level', 'policy_revision', 'omission_notes'} <= definitions['NativeSource']['properties'].keys()


@pytest.mark.parametrize('installed', [False, True])
@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_catalog_and_per_tool_resources_work_through_the_actual_sdk(installed, mode):
    features = AgentFeatures(classifier_installed=installed)
    app = create_application(features)
    functions = {tool.name: tool.fn for tool in app._tool_manager.list_tools()}

    async def read():
        async with Client(app, mode=mode) as client:
            async def resource(uri):
                result = await client.read_resource(uri)
                return json.loads(result.contents[0].text)

            capabilities = await resource('daecore://capabilities')
            catalog = await resource(capabilities['result_contracts']['uri'])
            assert catalog == result_catalog(functions, features)
            assert 'tool_contract_version' not in catalog and 'tool_contract_version' not in capabilities
            assert set(catalog['tools']) == PUBLIC_MCP_TOOL_NAMES
            assert len(json.dumps(catalog).encode()) < 4096
            for name, entry in catalog['tools'].items():
                schema = await resource(entry['uri'])
                assert schema == public_result_schema(name, get_type_hints(functions[name])['return'], features)
                Draft202012Validator.check_schema(schema)
                validator = Draft202012Validator(schema)
                for outcome in ('refused', 'error'):
                    failure = json.loads(reply_body(envelope(name, outcome=outcome, ok=False,
                        code='memory_changed', error='Recheck the saved state.', duration_ms=0), ReplyView(features=features)))
                    validator.validate(failure)
                    broken = deepcopy(failure)
                    broken['error']['retryable'] = 'yes'
                    with pytest.raises(ValidationError):
                        validator.validate(broken)
            listed = await client.list_tools()
            assert all(tool.output_schema is None for tool in listed.tools)

    asyncio.run(read())


def test_schemas_do_not_publish_internal_packet_fields_or_share_mutable_state():
    from daecore.server.packets import RecallPacket

    features = AgentFeatures(classifier_installed=False)
    schema = public_result_schema('recall', RecallPacket, features)
    original = deepcopy(schema)
    text = json.dumps(schema)
    for hidden in ('workspace_id', 'origin_workspace_ids', 'MemoryReadDetails', 'focus_strength'):
        assert hidden not in text
    schema['anyOf'].clear()
    assert public_result_schema('recall', RecallPacket, features) == original
    assert original['$id'].startswith(RESULT_CONTRACTS_URI)


def test_catalog_refuses_an_incomplete_tool_inventory():
    with pytest.raises(ValueError, match='public inventory'):
        result_catalog({}, AgentFeatures(classifier_installed=False))


@pytest.mark.parametrize('installed', [False, True])
def test_read_schemas_reject_incomplete_success_without_rejecting_explicit_unknowns(installed):
    features = AgentFeatures(classifier_installed=installed)
    app = create_application(features)
    functions = {tool.name: tool.fn for tool in app._tool_manager.list_tools()}
    validators = {name: Draft202012Validator(public_result_schema(name, get_type_hints(fn)['return'], features))
                  for name, fn in functions.items()}
    empty = {'duration_ms': 0, 'outcome': 'served'}
    for name in ('browse', 'inspect', 'explore_link', 'fetch_stats', 'recall', 'recent_context', 'health'):
        assert not validators[name].is_valid(empty), name
    for field in ('items', 'record_facts', 'full_text'):
        assert not validators['browse'].is_valid({**empty, 'count': 1, field: [{}]}), field
    fact = {'id': 'mem_0123456789abcdef', 'last_returned_by_recall': None, 'times_returned_by_recall': 0,
            'distinct_returns': 0}
    validators['browse'].validate({**empty, 'count': 1, 'record_facts': [fact]})
    assert not validators['browse'].is_valid({**empty, 'count': 1, 'record_facts': [{**fact, 'distinct_returns': '0'}]})
    incomplete = {**empty, 'outcome': 'degraded', 'complete': False, 'reason': 'The counting deadline expired.'}
    validators['fetch_stats'].validate(incomplete)
    assert not validators['fetch_stats'].is_valid({key: value for key, value in incomplete.items() if key != 'reason'})
    assert not validators['fetch_stats'].is_valid({**incomplete, 'totals': {'records': 3}})
    inspected = {**empty, 'root': {'id': 'mem_0123456789abcdef', 'kind': 'memory',
                                   'recorded_at': None, 'time_basis': 'unknown'}, 'items': []}
    validators['inspect'].validate(inspected)
    # A cursor appears only while more links remain.
    validators['inspect'].validate({**inspected, 'cursor': 'next-page'})
    for field in ('root', 'items'):
        broken = deepcopy(inspected)
        del broken[field]
        assert not validators['inspect'].is_valid(broken), field
    for field in ('id', 'kind', 'recorded_at', 'time_basis'):
        broken = deepcopy(inspected)
        del broken['root'][field]
        assert not validators['inspect'].is_valid(broken), field
    memory = {**empty, 'id': 'mem_0123456789abcdef', 'content': 'Exact saved wording.',
              'recorded_at': '2026-01-01T00:00:00Z', 'time_basis': 'recorded',
              'state': 'current', 'created_at': '2026-01-01T00:00:00Z', 'memory_revision': revision_token('a'),
              **({'labels': None} if installed else {})}
    validators['inspect'].validate(memory)
    for field in ('state', 'created_at', 'memory_revision', 'recorded_at', 'time_basis'):
        assert not validators['inspect'].is_valid({key: value for key, value in memory.items() if key != field}), field
    # A stripped memory cannot be mistaken for a valid corpus inspection.
    assert not validators['inspect'].is_valid({key: value for key, value in memory.items()
                                              if key not in {'state', 'created_at', 'memory_revision'}})


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('installed', [False, True])
def test_real_read_replies_match_the_selected_public_contract(served, installed):
    from contextlib import closing

    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.replies import rendered
    from tests.server.test_recall_support import GUIDE_ID, _remember

    _tools, base, store = served
    identity = _remember(store, base, 'The installer requires a recorded decision.')
    with closing(connections.open_db(base)) as writer:
        (chunk,) = project_chunks([make_chunk('An exact source passage.', source_path='docs/lessons.md')])
        rowid = chunk_projection.insert_chunk(writer, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
        passage = writer.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        writer.commit()
    features = AgentFeatures(classifier_installed=installed)
    app = create_application(features)
    functions = {tool.name: tool.fn for tool in app._tool_manager.list_tools()}
    for name, arguments in (
        ('recall', {'query': 'installer', 'workspaces': 'all'}),
        ('recent_context', {}),
        ('browse', {'workspaces': 'all'}),
        ('browse', {'workspaces': 'all', 'query': {'include': ['record_facts', 'full_text', 'totals']}}),
        ('fetch_stats', {'workspaces': 'all'}),
        ('fetch_stats', {'workspaces': 'all',
                         'query': {'reports': ['attribution', 'citations', 'links', 'snapshot']}}),
        ('explore_link', {'root': identity, 'workspaces': 'all'}),
        ('inspect', {'id': identity}),
        ('inspect', {'id': identity, 'include': ['events', 'lineage', 'bodies', 'hashes', 'provenance']}),
        ('inspect', {'id': identity, 'links': True, 'workspaces': 'all'}),
        ('inspect', {'id': passage}),
        ('inspect', {'id': GUIDE_ID}),
    ):
        # Direct function calls supply the application choice that the real
        # request middleware binds during SDK dispatch.
        with bind_features(features):
            result = functions[name](**arguments)
        body = rendered(result)
        assert body['outcome'] in {'served', 'empty', 'degraded'}, (name, arguments, body)
        schema = public_result_schema(name, get_type_hints(functions[name])['return'], features)
        Draft202012Validator(schema).validate(body)
