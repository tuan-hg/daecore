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
"""
from __future__ import annotations

import asyncio
import json

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._server_test_helpers import _BASIC_TOML, configured_server

CLAUDE_CODE_DESCRIPTION_CHARS = 2_048
CODEX_SCHEMA_BYTES = 5_000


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
