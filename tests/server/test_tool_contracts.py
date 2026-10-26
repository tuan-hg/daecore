"""Published tool contracts stay within the selected host-size budgets.

Hosts cut what they show a model. Claude Code cuts every MCP tool
description at 2,048 characters by default (changelog 2.1.280, which added
`CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH` to change that cap). Codex keeps
descriptions whole but compacts an input schema whose normalized JSON exceeds
5,000 bytes, first by removing every argument description
(`codex-rs/tools/src/json_schema/compaction.rs`, checked 2026-09-26). Past
either limit the model may lose part of the contract without any error.
We conservatively count the complete published schema, including fields a
host might remove. These are size checks, not proof of what an installed
host displays.

The selected tools also meet strict tool mode on both providers. OpenAI requires every property of every
object listed as required and closed, with null marking an optional value,
and refuses keywords such as `uniqueItems` and `minProperties`. Anthropic
refuses numeric and length bounds, `minItems` above 1 and open objects, and
caps one request's strict schemas at 20 tools, 24 optional parameters and
16 parameters typed by `anyOf` or a type list (checked 2026-10-23 at
https://platform.claude.com/docs/en/build-with-claude/structured-outputs#schema-complexity-limits).
Inspection keeps ordinary validated inputs so its optional reviewed-state
guard does not consume the critical tools' combined strict-schema allowance.
"""
from __future__ import annotations

import asyncio
import inspect
import json

from daecore.agent_use.features import AgentFeatures
from daecore.server.application import create_application
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES, STRICT_MCP_TOOL_NAMES
from daecore.server.tools._arguments import Workspaces
from tests._server_test_helpers import _BASIC_TOML, configured_server

CLAUDE_CODE_DESCRIPTION_CHARS = 2_048
CODEX_SCHEMA_BYTES = 5_000
STRICT_TOOLS_MAX = 20
STRICT_UNIONS_MAX = 16
# Keywords outside either provider's strict subset.
STRICT_UNSUPPORTED = frozenset({
    'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf', 'minLength', 'maxLength',
    'maxItems', 'uniqueItems', 'contains', 'minContains', 'maxContains', 'unevaluatedItems',
    'minProperties', 'maxProperties', 'propertyNames', 'patternProperties', 'unevaluatedProperties',
    '$ref', '$defs', 'allOf', 'not', 'if', 'then', 'else',
})


def _served_tools():
    server, _ = configured_server(_BASIC_TOML)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == set(PUBLIC_MCP_TOOL_NAMES)
    return tools


def test_every_description_is_within_budget_and_unindented():
    for tool in _served_tools():
        description = tool.description
        assert len(description) <= CLAUDE_CODE_DESCRIPTION_CHARS, (tool.name, len(description))
        assert description == description.strip() and '\n    ' not in description, tool.name


def test_every_argument_is_described_within_the_complete_schema_budget():
    for tool in _served_tools():
        schema = tool.input_schema
        for argument, spec in schema['properties'].items():
            assert spec.get('description'), (tool.name, argument)
        size = len(json.dumps(schema, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        assert size <= CODEX_SCHEMA_BYTES, (tool.name, size)


def test_remember_distinguishes_applicability_dates_from_its_write_time():
    tool = next(tool for tool in _served_tools() if tool.name == 'remember')
    description = tool.input_schema['properties']['content']['description'].lower()
    assert 'future' in description and 'write time' in description
    assert 'only when the decision predates' not in description


def test_fetch_stats_states_the_filter_defaults_an_agent_needs_without_browse():
    """An agent can load fetch_stats alone, so its filters must say what an omitted state counts."""
    tool = next(tool for tool in _served_tools() if tool.name == 'fetch_stats')
    description = tool.input_schema['properties']['filters']['description']
    assert '`state` defaults to `current`' in description and '`all`' in description


def test_every_workspaces_argument_offers_the_same_choices_null_included():
    """One shared definition serves each tool's `workspaces`, so a choice means the same everywhere."""
    holders = {tool.name: tool.input_schema['properties']['workspaces']
               for tool in _served_tools() if 'workspaces' in tool.input_schema['properties']}
    assert set(holders) == {'browse', 'explore_link', 'fetch_stats', 'inspect', 'recall'}
    choices = {json.dumps(spec['anyOf'], sort_keys=True) for spec in holders.values()}
    assert len(choices) == 1 and {'type': 'null'} in holders['recall']['anyOf']
    assert all('null' in spec['description'] for spec in holders.values())


def test_a_null_workspace_choice_arrives_as_the_requests_own_workspace():
    from mcp.client import Client
    from mcp.server.mcpserver import MCPServer

    app = MCPServer('workspaces-probe')
    received = []

    @app.tool()
    def probe(workspaces: Workspaces = 'current') -> dict:
        received.append(workspaces)
        return {}

    async def call_each():
        async with Client(app, read_timeout_seconds=5) as client:
            for choice in (None, 'current', 'all', ['docs']):
                assert not (await client.call_tool('probe', {'workspaces': choice})).is_error, choice

    asyncio.run(call_each())
    assert received == ['current', 'current', 'all', ['docs']]


def _properties(schema: dict):
    """Each object's properties at any depth, with the object holding them."""
    if isinstance(schema, dict):
        if 'properties' in schema:
            for name, spec in schema['properties'].items():
                yield schema, name, spec
        for key, value in schema.items():
            if key == 'properties':
                for spec in value.values():
                    yield from _properties(spec)
            elif key in ('items', 'anyOf'):
                for child in value if isinstance(value, list) else [value]:
                    yield from _properties(child)


def _keywords(schema) -> set[str]:
    if isinstance(schema, list):
        return set().union(*map(_keywords, schema)) if schema else set()
    if not isinstance(schema, dict):
        return set()
    names: set[str] = set()
    for key, value in schema.items():
        if key == 'properties':
            names |= set().union(*(_keywords(spec) for spec in value.values())) if value else set()
        elif key not in ('enum', 'default', 'required', 'description'):
            names.add(key)
            names |= _keywords(value)
    return names


def test_the_strict_tools_meet_both_providers_strict_mode():
    tools = {tool.name: tool for tool in _served_tools()}
    assert len(STRICT_MCP_TOOL_NAMES) <= STRICT_TOOLS_MAX and STRICT_MCP_TOOL_NAMES <= set(tools)
    optional = unions = 0
    for name in sorted(STRICT_MCP_TOOL_NAMES):
        schema = tools[name].input_schema
        assert schema['additionalProperties'] is False and schema['required'] == list(schema['properties']), name
        for holder, argument, spec in _properties(schema):
            assert holder.get('additionalProperties') is False, (name, argument)
            optional += argument not in holder.get('required', ())
            unions += 'anyOf' in spec or isinstance(spec.get('type'), list)
        assert not _keywords(schema) & STRICT_UNSUPPORTED, (name, _keywords(schema) & STRICT_UNSUPPORTED)
        assert all(spec.get('minItems', 0) <= 1 for _holder, _argument, spec in _properties(schema)), name
    # Every property is required, so none counts toward the 24 optional ones a request may hold.
    assert optional == 0 and unions <= STRICT_UNIONS_MAX, (optional, unions)


def test_non_strict_tools_keep_their_declared_required_and_optional_arguments():
    for installed in (False, True):
        application = create_application(AgentFeatures(classifier_installed=installed))
        functions = {tool.name: tool.fn for tool in application._tool_manager.list_tools()}
        for tool in asyncio.run(application.list_tools()):
            if tool.name in STRICT_MCP_TOOL_NAMES:
                continue
            parameters = inspect.signature(functions[tool.name]).parameters
            required = {name for name in tool.input_schema['properties']
                        if parameters[name].default is inspect.Parameter.empty}
            assert set(tool.input_schema.get('required', ())) == required, (tool.name, installed)


def test_annotations_tell_a_host_which_tools_change_memory():
    reads = {'browse', 'explore_link', 'fetch_stats', 'health', 'inspect', 'recall', 'recent_context'}
    # Every change tool but remember can retire or rewrite what is stored.
    destructive = {'annotate_memory', 'merge_memories', 'revert_correction', 'supersede_memory', 'update_citations'}
    for tool in _served_tools():
        hints = tool.annotations
        assert hints is not None and hints.open_world_hint is False, tool.name
        assert hints.read_only_hint is (tool.name in reads), tool.name
        if tool.name not in reads:
            assert (hints.destructive_hint, hints.idempotent_hint) == (tool.name in destructive, False), tool.name
