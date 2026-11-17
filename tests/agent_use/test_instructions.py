"""The size-bounded MCP instruction block a connected host shows the model."""
from __future__ import annotations

import json

import pytest

from daecore.agent_use.capabilities import render_common_routes
from daecore.agent_use.features import CORE_FEATURES


@pytest.mark.parametrize('classifier_installed', [False, True])
def test_memory_scope_and_retention_survive_both_instruction_surfaces(classifier_installed):
    from daecore.agent_use.constitution import render_constitution
    from daecore.agent_use.features import AgentFeatures
    from daecore.server.application import create_application

    application = create_application(AgentFeatures(classifier_installed=classifier_installed))
    for text in (render_constitution(), application.instructions):
        text = ' '.join(text.split())
        assert 'Host-memory-specific rules do not extend to Daecore' in text
        assert 'obey applicable higher-priority rules' in text
        assert 'while working, even without recall' in text
        assert 'reuse available evidence' in text
        assert 'a self-contained trivial task or already-answered follow-up needs no call' in text


def test_server_instructions_carry_identity_procedure_and_capability_map() -> None:
    """The instruction block is what a size-cutting host actually shows the
    model, so it carries the procedure verbatim and leaves the full
    constitution to the on-demand resource instead of trailing it past the cut."""
    from daecore.agent_use.capabilities import (
        build_adoption_snapshot,
        render_compact_capability_summary,
    )
    from daecore.agent_use.constitution import (
        PROCEDURE_SENTENCES,
        constitution_identity,
        render_procedure_summary,
    )
    from daecore.server.application import (
        MCP_INSTRUCTIONS_MAX_BYTES,
        create_application,
    )
    mcp = create_application(CORE_FEATURES)

    snapshot = build_adoption_snapshot()
    instructions = mcp.instructions
    assert constitution_identity() in instructions
    assert render_procedure_summary() in instructions
    for sentence in PROCEDURE_SENTENCES:
        assert sentence in instructions
    assert render_compact_capability_summary(snapshot) in instructions
    assert render_common_routes() in instructions
    assert "Daecore is your durable memory across sessions, models and hosts" in instructions
    assert "this conversation is your working context" in instructions
    # Priority order inside the window a cutting host leaves: identity, then
    # the procedure, then the capability map, then the routes.
    assert instructions.index(constitution_identity()) < instructions.index(
        render_procedure_summary()
    ) < instructions.index("DAECORE CAPABILITY MAP") < instructions.index("COMMON ROUTES")
    assert len(instructions.encode("utf-8")) <= MCP_INSTRUCTIONS_MAX_BYTES


def test_instruction_budget_leaves_room_for_the_full_summary_budget() -> None:
    """The budgets are one contract: the fixed prefix, the largest summary the
    renderer accepts and the routes must still fit the block."""
    from daecore.agent_use.capabilities import MAX_COMPACT_SUMMARY_BYTES
    from daecore.server.application import (
        MCP_INSTRUCTIONS_MAX_BYTES,
        create_application,
    )
    mcp = create_application(CORE_FEATURES)

    prefix = mcp.instructions.split("DAECORE CAPABILITY MAP")[0]
    assert (
        len(prefix.encode("utf-8")) + MAX_COMPACT_SUMMARY_BYTES + 1
        + len(render_common_routes().encode("utf-8"))
        <= MCP_INSTRUCTIONS_MAX_BYTES
    )


def _schema_words(schema) -> set[str]:
    """Every property name and string value a JSON schema declares, at any depth."""
    if isinstance(schema, list):
        return set().union(*map(_schema_words, schema))
    if not isinstance(schema, dict):
        return set()
    words = set(schema.get("properties", {}))
    words |= {value for value in schema.get("enum", ()) if isinstance(value, str)}
    if isinstance(schema.get("const"), str):
        words.add(schema["const"])
    return words.union(*map(_schema_words, schema.values()))


def _route_words(route: str, tools: set[str]):
    """Each backticked or quoted word of a route, with the tool it belongs to: the
    last tool the route named before it, or None before any tool is named."""
    import re

    current = None
    for match in re.finditer(r'`([^`]+)`|"([^"]+)"', route):
        word = match.group(1) or match.group(2)
        if match.group(1) and word in tools:
            current = word
        elif word != "...":
            yield current, word


def test_every_route_names_only_what_the_tool_it_names_defines() -> None:
    """Routes are an accelerator, so every argument, value and reply field a route
    names must belong to the tool it names there, and every tool has a route.
    Both contracts show the routes, so they are checked against the smaller."""
    import asyncio

    from daecore.agent_use.capabilities import COMMON_ROUTES
    from daecore.server.application import create_application
    from daecore.server.result_catalog import result_catalog
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    tools = set(PUBLIC_MCP_TOOL_NAMES)
    shared = {"mem_", "imp_", "corp_", "doc_", "corr_", "edge_"}
    application = create_application(CORE_FEATURES)
    functions = {tool.name: tool.fn for tool in application._tool_manager.list_tools()}
    replies = result_catalog(functions, CORE_FEATURES, include_schemas=True)["tools"]
    inputs = {tool.name: tool.input_schema for tool in asyncio.run(application.list_tools())}
    vocabulary = {name: shared | tools | _schema_words([inputs[name], replies[name]["schema"]])
                  for name in tools}
    everything = set().union(*vocabulary.values())
    for route in COMMON_ROUTES:
        for tool, word in _route_words(route, tools):
            assert word in (vocabulary[tool] if tool else everything), (route, tool, word)
    named = {word for route in COMMON_ROUTES for _tool, word in _route_words(route, set())}
    assert tools <= named


def test_oversized_summary_degrades_to_the_resource_pointer() -> None:
    """A map that outgrows the window is replaced by a pointer, never shipped
    for the host to cut silently."""
    import subprocess
    import sys

    from daecore.agent_use.constitution import (
        constitution_identity,
        render_procedure_summary,
    )
    from daecore.server.application import MCP_INSTRUCTIONS_MAX_BYTES

    child = subprocess.run([sys.executable, '-c', '''
import json
from daecore.agent_use import capabilities
capabilities.render_compact_capability_summary = lambda snapshot: 'x' * 4000
from daecore.server.application import AgentFeatures, create_application
mcp = create_application(AgentFeatures(classifier_installed=True))
print(json.dumps(mcp.instructions))
'''], capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    instructions = json.loads(child.stdout)
    assert len(instructions.encode("utf-8")) <= MCP_INSTRUCTIONS_MAX_BYTES
    assert "exceeds the instruction budget" in instructions
    assert "daecore://capabilities" in instructions
    assert constitution_identity() in instructions
    assert render_procedure_summary() in instructions
