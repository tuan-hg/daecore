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

Five tools also meet strict tool mode on both providers, checked against
their documentation on 2026-10-21. OpenAI requires every property of every
object listed as required and closed, with null marking an optional value,
and refuses keywords such as `uniqueItems` and `minProperties`. Anthropic
refuses numeric and length bounds, `minItems` above 1 and open objects, and
caps one request's strict schemas at 20 tools, 24 optional parameters and
16 parameters typed by `anyOf` or a type list.
"""
from __future__ import annotations

import asyncio
import json

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES, STRICT_MCP_TOOL_NAMES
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


def test_a_tool_outside_strict_mode_keeps_its_optional_arguments():
    for tool in _served_tools():
        if tool.name not in STRICT_MCP_TOOL_NAMES and tool.input_schema['properties']:
            assert set(tool.input_schema.get('required', ())) < set(tool.input_schema['properties']), tool.name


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
