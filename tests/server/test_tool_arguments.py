"""Served argument schemas restate what the code reading the arguments accepts.

Every closed value set a tool publishes, and every closed object's keys, must
equal the constants and key sets of the code that reads the argument; that
code still checks what a schema cannot say. A served schema is what hosts
receive, so it leaves no reference to resolve and repeats no titles.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import NotRequired, TypedDict

import pytest
from mcp.server.mcpserver import MCPServer
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config

from daecore import read_vocabulary as vocabulary
from daecore.classifier.labels import FOCUS_VALUES
from daecore.memory import filtering
from daecore.memory.records.citations import _CITATION_INPUT_FIELDS
from daecore.server import reply_contracts, tool_requests
from daecore.server.reads import exact
from daecore.server.tools._arguments import Workspaces
from tests._helpers.memory_revisions import ABSENT_REVISION


@with_config(ConfigDict(extra='forbid'))
class Part(TypedDict):
    name: str
    label: NotRequired[str | None]


@with_config(ConfigDict(extra='forbid'))
class Node(TypedDict):
    children: list[Node]


@pytest.fixture(scope='module')
def served() -> dict[str, dict]:
    import daecore.server.application as srv

    return {tool.name: tool.input_schema for tool in asyncio.run(srv.create_application(srv.AgentFeatures(classifier_installed=True)).list_tools())}


def _branch(schema: dict, kind: str) -> dict:
    """The branch of a possibly nullable schema that has this JSON type."""
    for branch in schema.get('anyOf', [schema]):
        if branch.get('type') == kind:
            return branch
    raise AssertionError((kind, schema))


def _values(schema: dict) -> tuple:
    """The enum a schema, or the items of its array, accepts; a single value is published as its const."""
    for branch in schema.get('anyOf', [schema]):
        if 'enum' in branch:
            return tuple(branch['enum'])
        if 'const' in branch:
            return (branch['const'],)
        if branch.get('type') == 'array':
            return _values(branch['items'])
    raise AssertionError(schema)


def _query(served, tool) -> dict:
    """The keys of the one query an exact read takes."""
    return _branch(served[tool]['properties']['query'], 'object')['properties']


def test_a_published_value_set_is_the_one_its_reader_accepts(served):
    listed, counted = _query(served, 'browse'), _query(served, 'fetch_stats')
    # Each read takes exactly the request keys the vocabulary gives it.
    assert {tool: set(_query(served, tool)) for tool in vocabulary.REQUEST} == {
        tool: set(keys) for tool, keys in vocabulary.REQUEST.items()}
    assert counted['group']['maxItems'] == vocabulary.GROUP_MAX
    filters = _branch(listed['where'], 'object')['properties']
    links = _branch(_branch(filters['links'], 'array')['items'], 'object')['properties']
    contribution = _branch(filters['contributed_by'], 'object')['properties']
    for schema, owner in (
        (served['recall']['properties']['focus'], FOCUS_VALUES),
        (served['recall']['properties']['id_prefix'], vocabulary.RECORDS),
        (listed['order'], vocabulary.ORDERS),
        (_branch(listed['order'], 'object')['properties']['by'], vocabulary.NUMBERS),
        (counted['measure']['properties']['of'], vocabulary.NUMBERS),
        (listed['include'], reply_contracts.include_sections('browse')),
        (counted['reports'], reply_contracts.include_sections('fetch_stats')),
        (counted['group'], exact.GROUP_DIMENSIONS),
        (contribution['action'], vocabulary.CONTRIBUTION_ACTIONS),
        # Every closed field of the vocabulary, the classifier's included, is served with its own values.
        *((filters[row.name], row.values) for row in filtering.FIELDS if row.values),
        *((links[row.name], row.values) for row in vocabulary.LINK if row.values),
    ):
        assert _values(schema) == tuple(owner), schema
    assert list(filters) == [row.name for row in filtering.FIELDS if row.agents]
    # Inspect publishes both lanes' sections and refuses a name from the other one.
    lanes = {*reply_contracts.include_sections('inspect', 'mem_'), *reply_contracts.include_sections('inspect', 'corp_')}
    assert set(_values(served['inspect']['properties']['include'])) == lanes


def test_a_closed_object_takes_exactly_the_keys_its_reader_reads(served):
    assert all(_branch(served[tool]['properties']['query'], 'object')['additionalProperties'] is False
               for tool in vocabulary.REQUEST)
    filters = _branch(_query(served, 'browse')['where'], 'object')
    assert filters['additionalProperties'] is False
    assert set(filters['properties']) == {row.name for row in filtering.FIELDS if row.agents}
    for name, owner in (('created_by', [row.name for row in vocabulary.AUTHOR]),
                        ('contributed_by', [row.name for row in vocabulary.CONTRIBUTION]),
                        *((name, [row.name for row in parts]) for name, parts in vocabulary.RETURN_WINDOWS.items())):
        nested = _branch(filters['properties'][name], 'object')
        assert nested['additionalProperties'] is False and set(nested['properties']) == set(owner), name
    # Links are a list, each condition a closed object of its own.
    condition = _branch(_branch(filters['properties']['links'], 'array')['items'], 'object')
    assert condition['additionalProperties'] is False
    assert set(condition['properties']) == {row.name for row in vocabulary.LINK}
    # A count selects with the same closed object as a list.
    assert _branch(_query(served, 'fetch_stats')['where'], 'object') == filters
    # A correction's reason is prose: correct_memory cites only for the replacement's body.
    assert 'reason_citations' not in served['correct_memory']['properties']
    for tool, argument in (('remember', 'citations'), ('correct_memory', 'citations'), ('update_citations', 'add')):
        citation = _branch(served[tool]['properties'][argument], 'array')['items']
        assert citation['additionalProperties'] is False, (tool, argument)
        assert set(citation['properties']) == _CITATION_INPUT_FIELDS, (tool, argument)


def test_a_served_schema_leaves_nothing_for_the_host_to_resolve(served):
    for name, schema in served.items():
        text = json.dumps(schema)
        assert '$ref' not in text and '$defs' not in text and '"title"' not in text, name


def test_hardening_inlines_each_type_and_keeps_a_property_called_title():
    app = MCPServer('schema-probe')

    @app.tool()
    def probe(title: str, part: Part | None = None) -> dict:
        return {'title': title, 'part': part}

    tool_requests.harden_registered_tool_arguments(app)
    (tool,) = asyncio.run(app.list_tools())
    schema = tool.input_schema
    assert set(schema['properties']) == {'title', 'part'} and schema['required'] == ['title']
    assert schema['properties']['title'] == {'type': 'string'}
    part = _branch(schema['properties']['part'], 'object')
    assert part['additionalProperties'] is False and part['required'] == ['name']
    assert '$ref' not in json.dumps(schema)


def test_a_self_referring_argument_type_fails_construction():
    app = MCPServer('recursive-probe')

    @app.tool()
    def probe(node: Node) -> dict:
        return {'node': node}

    with pytest.raises(RuntimeError, match='cannot be inlined'):
        tool_requests.harden_registered_tool_arguments(app)


@pytest.mark.parametrize(('sent', 'read'), [('"all"', 'all'), ('"current"', 'current'), ('all', 'all')])
def test_a_workspace_choice_sent_with_its_quotes_is_read_as_that_choice(sent, read):
    assert TypeAdapter(Workspaces).validate_python(sent) == read


def test_a_quoted_unknown_workspace_choice_is_still_refused():
    with pytest.raises(ValidationError):
        TypeAdapter(Workspaces).validate_python('"everything"')


def test_a_tool_call_carrying_a_quoted_workspace_choice_reaches_the_tool(monkeypatch, tmp_path):
    import daecore.server.application as srv

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    app = srv.create_application(srv.AgentFeatures(classifier_installed=True))

    async def call_next(_ctx):
        return 'dispatched'

    ctx = SimpleNamespace(method='tools/call', params={
        'name': 'recall', 'arguments': {'query': 'A question.', 'workspaces': '"all"'}})
    assert asyncio.run(tool_requests.ToolRequestMiddleware(app.tool_arguments)(ctx, call_next)) == 'dispatched'


@pytest.mark.parametrize(('tool', 'query'), [
    ('browse', None), ('browse', {'where': None, 'include': None}), ('browse', {'where': {'contains': None}}),
    ('fetch_stats', {'where': None, 'group': None, 'reports': None}),
])
def test_a_null_inside_a_query_reads_as_a_key_left_out(monkeypatch, tmp_path, tool, query):
    """A host that sends null for what it leaves out still reaches the tool, as with any other argument."""
    import daecore.server.application as srv

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    app = srv.create_application(srv.AgentFeatures(classifier_installed=True))

    async def call_next(_ctx):
        return 'dispatched'

    ctx = SimpleNamespace(method='tools/call', params={'name': tool, 'arguments': {'query': query}})
    assert asyncio.run(tool_requests.ToolRequestMiddleware(app.tool_arguments)(ctx, call_next)) == 'dispatched'


@pytest.mark.parametrize(('tool', 'sent', 'message'), [
    ('browse', {'query': {'where': {'state': 'gone'}}},
     "query.where.state: Input should be 'current', 'retired' or 'all'"),
    ('browse', {'query': {'where': {'stat': 'current'}}}, 'query.where.stat: Extra inputs are not permitted'),
    ('fetch_stats', {'query': {'group': ['creator']}}, 'query.group.0: Input should be '),
    # A list is not grouped, a count is not ordered, and a count splits by at most two dimensions.
    ('browse', {'query': {'group': ['creator_client']}}, 'query.group: Extra inputs are not permitted'),
    ('fetch_stats', {'query': {'order': 'oldest_first'}}, 'query.order: Extra inputs are not permitted'),
    ('fetch_stats', {'query': {'group': ['creator_client', 'state', 'id_prefix']}},
     'query.group: List should have at most 2 items'),
    ('remember', {'content': 'A note.', 'model': None, 'citations': [{'target_id': 'mem_1', 'note': 'x'}]},
     'citations.0.note: Extra inputs are not permitted'),
    ('annotate_memory', {'id': 'mem_1', 'content': None, 'model': None, 'operation': 'remove',
                         'memory_revision': ABSENT_REVISION},
     "operation: Input should be 'add', 'edit', 'withdraw' or 'acknowledge'"),
    # Each target carries the revision it was reviewed at; none can be left out.
    ('correct_memory', {'operation': 'merge', 'correction_reason': 'Combine.', 'model': None,
                        'new_content': 'A combined claim.',
                        'targets': [{'id': 'mem_1', 'memory_revision': ABSENT_REVISION}, {'id': 'mem_2'}]},
     'targets.1.memory_revision: Field required'),
])
def test_a_closed_value_or_object_is_refused_at_the_boundary(monkeypatch, tmp_path,
                                                              tool, sent, message):
    import daecore.server.application as srv

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    app = srv.create_application(srv.AgentFeatures(classifier_installed=True))

    async def call_next(_ctx):  # pragma: no cover - a refusal never dispatches
        raise AssertionError('a refused call reached its tool')

    ctx = SimpleNamespace(method='tools/call', params={'name': tool, 'arguments': sent})
    result = asyncio.run(tool_requests.ToolRequestMiddleware(app.tool_arguments)(ctx, call_next))
    error = json.loads(result.content[0].text)['error']
    # Named by field with the values that would work, never the value sent.
    assert error['code'] == 'invalid_arguments' and error['message'].startswith(message), error
