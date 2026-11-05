"""Agent capability discovery through the real server registration seam."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import daecore.server.application as server_application
from daecore.agent_use.capabilities import (
    MAX_CAPABILITY_RESOURCE_BYTES,
    AdoptionCatalogError,
    build_adoption_snapshot,
)
from daecore.agent_use.constitution import constitution_identity, render_constitution
from daecore.server.tool_inventory import (
    PUBLIC_MCP_TOOL_NAMES,
    registered_mcp_tool_names,
    require_public_mcp_tool_inventory,
)
from tests._server_test_helpers import _BASIC_TOML, configured_server


def _string_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_values(item)


def _dict_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _dict_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _dict_keys(item)


def test_capability_resource_is_content_free_and_intent_resolved(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = configured_server(_BASIC_TOML)

    assert 'daecore://capabilities' in {str(item.uri) for item in asyncio.run(server.mcp.list_resources())}
    payload = json.loads(server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True)))
    assert payload["intent_resolved"] is True
    assert payload["intent_status"] == "absent"
    assert payload["intent_revision"] == 0
    assert payload["constitution_identity"] == constitution_identity()
    assert payload["catalog_digest"] == build_adoption_snapshot(
        features=server_application.AgentFeatures(classifier_installed=True),
    ).catalog_digest
    assert len(payload["capabilities"]) == 11
    encoded = server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True))
    assert len(encoded.encode("utf-8")) <= MAX_CAPABILITY_RESOURCE_BYTES
    assert list(_string_values({"probe": [str(tmp_path)]})) == [str(tmp_path)]
    assert all(str(tmp_path) not in value for value in _string_values(payload))
    # Content-free means no content-bearing fields anywhere in the payload,
    # checked by key name and by value, constitution text included.
    keys = set(_dict_keys(payload))
    for forbidden in ("record_content", "query_text", "excerpt", "workspace_root"):
        assert forbidden not in json.dumps(payload)
        assert forbidden not in keys


def test_resource_posture_is_honest_when_optional_intent_is_absent(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = configured_server(_BASIC_TOML)
    payload = json.loads(server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True)))
    by_family = {item["family_id"]: item for item in payload["capabilities"]}

    assert by_family["continuity.recall"]["posture"] == "callable"
    assert by_family["host.integration"]["posture"] == "unavailable"
    assert by_family["host.integration"]["posture_reason"] == "missing_intent"
    assert by_family["models.acceleration"]["posture"] == "unavailable"


def test_capability_resource_remains_diagnostic_and_honest_while_locked(
    monkeypatch, tmp_path,
) -> None:
    from daecore.security.lock_state import clear_locked, set_locked

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = configured_server(_BASIC_TOML)
    set_locked("test-keychain-refusal")
    try:
        payload = json.loads(server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True)))
    finally:
        clear_locked()
    assert payload["runtime_admission"] == {
        "store_locked": True,
        "scope": "health-only",
        "repair": "check the OS keychain, then run `daecore doctor`",
    }
    assert payload["posture_semantics"]["callable"].startswith("registered")


def test_the_resource_leads_with_what_an_agent_acts_on(monkeypatch, tmp_path) -> None:
    from daecore.agent_use.capabilities import AdoptionPosture

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    configured_server(_BASIC_TOML)
    payload = json.loads(server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True)))
    keys = list(payload)
    assert keys[:2] == ["runtime_admission", "capabilities"]
    assert keys.index("constitution") < keys.index("catalog_digest")
    postures = [item["posture"] for item in payload["capabilities"]]
    order = [posture.value for posture in AdoptionPosture]
    assert postures[0] == "callable" and postures == sorted(postures, key=order.index)
    assert all(list(item)[:4] == ["title", "purpose", "use_when", "avoid_when"] for item in payload["capabilities"])


def test_server_instructions_are_bounded_and_point_to_on_demand_detail() -> None:
    server, _ = configured_server(_BASIC_TOML)
    instructions = server.mcp.instructions
    # Claude Code was measured cutting the block at about 2,000 characters;
    # everything the model must see has to land inside that window.
    assert len(instructions.encode("utf-8")) <= server.MCP_INSTRUCTIONS_MAX_BYTES
    assert "daecore://capabilities" in instructions
    assert build_adoption_snapshot(features=server.mcp.agent_features).catalog_digest[:16] in instructions
    assert "for the full constitution and capability map" in instructions.lower()


def test_capability_resource_serves_the_complete_constitution(
    monkeypatch, tmp_path,
) -> None:
    """A host without persistent instructions still reaches every rule."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = configured_server(_BASIC_TOML)
    payload = json.loads(server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True)))
    assert payload["constitution"] == render_constitution()
    assert payload["constitution"].rstrip().endswith(constitution_identity())


def test_broken_capability_guidance_degrades_instructions_not_the_server(
    monkeypatch,
) -> None:
    import subprocess
    import sys

    child = subprocess.run([sys.executable, '-c', '''
from daecore.agent_use import capabilities
def broken_snapshot(*args, **kwargs):
    raise capabilities.AdoptionCatalogError('test catalog break')
capabilities.build_adoption_snapshot = broken_snapshot
from daecore.server.application import AgentFeatures, create_application
mcp = create_application(AgentFeatures(classifier_installed=True))
print(mcp.instructions)
'''], capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    instructions = child.stdout
    assert "DAECORE CAPABILITY MAP UNAVAILABLE" in instructions
    assert "registered tool descriptions" in instructions
    assert "test catalog break" not in instructions


def test_capability_resource_budget_is_enforced_in_production(
    monkeypatch,
) -> None:
    from daecore.agent_use import capabilities

    real = build_adoption_snapshot().as_dict()
    oversized = SimpleNamespace(
        as_dict=lambda: {**real, "payload": "x" * MAX_CAPABILITY_RESOURCE_BYTES},
    )
    monkeypatch.setattr(
        capabilities,
        "build_adoption_snapshot",
        lambda *args, **kwargs: oversized,
    )
    with pytest.raises(AdoptionCatalogError, match="resource exceeds its byte budget"):
        server_application.resource_capabilities(server_application.AgentFeatures(classifier_installed=True))


def test_live_registration_is_validated_without_another_literal_inventory():
    from mcp.server import MCPServer

    server = MCPServer('inventory-test')
    for name in PUBLIC_MCP_TOOL_NAMES:
        server.add_tool(lambda: 'ok', name=name)
    assert registered_mcp_tool_names(server) == PUBLIC_MCP_TOOL_NAMES
    assert require_public_mcp_tool_inventory(server) == PUBLIC_MCP_TOOL_NAMES
    server.remove_tool('remember')
    with pytest.raises(RuntimeError, match='registered MCP tools differ'):
        require_public_mcp_tool_inventory(server)


def test_the_pinned_sdk_exposes_one_registration_per_name():

    from mcp.server import MCPServer

    server = MCPServer('duplicate-test')
    server.add_tool(lambda: 'first', name='health')
    server.add_tool(lambda: 'second', name='health')
    assert registered_mcp_tool_names(server) == frozenset({'health'})
    assert [tool.name for tool in asyncio.run(server.list_tools())] == ['health']
