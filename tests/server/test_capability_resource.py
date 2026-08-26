"""Agent capability discovery through the real server registration seam."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.agent_use.capabilities import (
    MAX_CAPABILITY_RESOURCE_BYTES,
    AdoptionCatalogError,
    build_adoption_snapshot,
)
from daecore.agent_use.constitution import constitution_identity
from daecore.agent_use.policy import policy_identity
from daecore.server.tool_inventory import (
    PUBLIC_MCP_TOOL_NAMES,
    registered_mcp_tool_names,
    require_public_mcp_tool_inventory,
)
from tests._server_test_helpers import _BASIC_TOML, _load_server_with_config


def _string_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_values(item)


def test_capability_resource_is_content_free_and_intent_resolved(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = _load_server_with_config(_BASIC_TOML)

    assert "daecore://capabilities" in server.mcp._resources
    payload = json.loads(server.resource_capabilities())
    assert payload["intent_resolved"] is True
    assert payload["intent_status"] == "absent"
    assert payload["intent_revision"] == 0
    assert payload["constitution_identity"] == constitution_identity()
    assert payload["policy_identity"] == policy_identity()
    assert payload["catalog_digest"] == build_adoption_snapshot().catalog_digest
    assert len(payload["capabilities"]) == 11
    encoded = server.resource_capabilities()
    assert len(encoded.encode("utf-8")) <= MAX_CAPABILITY_RESOURCE_BYTES
    assert list(_string_values({"probe": [str(tmp_path)]})) == [str(tmp_path)]
    assert all(str(tmp_path) not in value for value in _string_values(payload))
    for forbidden in ("record_content", "query_text", "excerpt", "workspace_root"):
        assert forbidden not in encoded


def test_resource_posture_is_honest_when_optional_intent_is_absent(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    server, _ = _load_server_with_config(_BASIC_TOML)
    payload = json.loads(server.resource_capabilities())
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
    server, _ = _load_server_with_config(_BASIC_TOML)
    set_locked("test-keychain-refusal")
    try:
        payload = json.loads(server.resource_capabilities())
    finally:
        clear_locked()
    assert payload["runtime_admission"] == {
        "store_locked": True,
        "scope": "health-only",
        "repair": "check the OS keychain, then run `daecore doctor`",
    }
    assert payload["posture_semantics"]["callable"].startswith("registered")


def test_server_instructions_are_bounded_and_point_to_on_demand_detail() -> None:
    server, _ = _load_server_with_config(_BASIC_TOML)
    instructions = server._INSTRUCTIONS
    assert len(instructions) <= 8_000
    assert len(instructions.split()) <= 1_000
    assert "daecore://capabilities" in instructions
    assert build_adoption_snapshot().catalog_digest[:16] in instructions
    assert "only when the full capability map" in instructions.lower()


def test_broken_capability_guidance_degrades_instructions_not_the_server(
    monkeypatch,
) -> None:
    import daecore.server as server
    from daecore.agent_use import capabilities

    def broken_snapshot(*args, **kwargs):
        raise AdoptionCatalogError("test catalog break")

    monkeypatch.setattr(capabilities, "build_adoption_snapshot", broken_snapshot)
    instructions = server._build_instructions()
    assert "DAECORE CAPABILITY MAP UNAVAILABLE" in instructions
    assert "registered tool descriptions" in instructions
    assert "test catalog break" not in instructions


def test_capability_resource_budget_is_enforced_in_production(
    monkeypatch,
) -> None:
    import daecore.server as server
    from daecore.agent_use import capabilities

    oversized = SimpleNamespace(
        as_dict=lambda: {"payload": "x" * MAX_CAPABILITY_RESOURCE_BYTES},
    )
    monkeypatch.setattr(
        capabilities,
        "build_adoption_snapshot",
        lambda *args, **kwargs: oversized,
    )
    with pytest.raises(AdoptionCatalogError, match="resource exceeds its byte budget"):
        server.resource_capabilities()


def test_live_registration_is_validated_without_another_literal_inventory() -> None:
    server, _ = _load_server_with_config(_BASIC_TOML)
    assert registered_mcp_tool_names(server.mcp) == PUBLIC_MCP_TOOL_NAMES
    assert require_public_mcp_tool_inventory(server.mcp) == PUBLIC_MCP_TOOL_NAMES

    server.mcp._tools.remove("remember")
    with pytest.raises(RuntimeError, match="registered MCP tools differ"):
        require_public_mcp_tool_inventory(server.mcp)


def test_duplicate_test_seam_registration_is_refused() -> None:
    class DuplicateRegistry:
        _tools = ["health", "health"]

    with pytest.raises(RuntimeError, match="duplicate names"):
        registered_mcp_tool_names(DuplicateRegistry())


def test_real_manager_seam_uses_its_public_list_tools_method() -> None:
    class PublicManager:
        @property
        def _tools(self):
            raise AssertionError("private tool storage was read")

        def list_tools(self):
            return [SimpleNamespace(name="health"), SimpleNamespace(name="recall")]

    server = SimpleNamespace(_tool_manager=PublicManager())
    assert registered_mcp_tool_names(server) == frozenset({"health", "recall"})
