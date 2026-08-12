from __future__ import annotations

import argparse
import ast
from pathlib import Path

from daecore.operations.contract import Authority, Effect, Idempotency
from daecore.operations.registry import (
    BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
    CLI_ENTRYPOINT_OPERATION_TYPES,
    HTTP_ENTRYPOINT_OPERATION_TYPES,
    INTERNAL_OPERATION_TYPES,
    MCP_ENTRYPOINT_OPERATION_TYPES,
    OPERATION_REGISTRY,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "daecore"


def _cli_leaves() -> set[str]:
    from daecore.cli.parser import build_parser

    leaves: set[str] = set()

    def _walk(parser: argparse.ArgumentParser, prefix: tuple[str, ...]) -> None:
        children = [
            action
            for action in parser._actions  # noqa: SLF001 - argparse has no public tree API
            if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
        ]
        if not children:
            leaves.add(" ".join(prefix))
            return
        for action in children:
            for name, child in action.choices.items():
                _walk(child, (*prefix, name))

    _walk(build_parser(), ())
    return leaves


def _literal_calls(function_name: str) -> set[str]:
    found: set[str] = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute)
                else None
            )
            if name != function_name:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
    return found


def _literal_http_routes() -> set[str]:
    path = SRC / "server" / "transport.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = (
            func.id if isinstance(func, ast.Name)
            else func.attr if isinstance(func, ast.Attribute)
            else None
        )
        first = node.args[0]
        if name == "Route" and isinstance(first, ast.Constant) and isinstance(first.value, str):
            found.add(first.value)
    return found


def _live_mcp_tools() -> set[str]:
    import daecore.server as server

    direct = getattr(server.mcp, "_tools", None)
    if isinstance(direct, list):
        return {str(item) for item in direct}
    manager = getattr(server.mcp, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if isinstance(tools, dict):
        return set(tools)
    raise AssertionError("MCP tool registry is unavailable for the operation census")


def test_cli_parser_leaf_census_matches_registry() -> None:
    assert _cli_leaves() == set(CLI_ENTRYPOINT_OPERATION_TYPES)


def test_live_mcp_tool_census_matches_registry() -> None:
    assert _live_mcp_tools() == set(MCP_ENTRYPOINT_OPERATION_TYPES)


def test_public_mcp_idempotency_matches_enforced_replay_contract() -> None:
    read_only = {"daecore_session_token_budget", "health"}
    for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items():
        descriptor = OPERATION_REGISTRY[operation_type]
        expected = (
            Idempotency.READ_ONLY
            if name in read_only
            else Idempotency.NON_REPLAYABLE
        )
        assert descriptor.idempotency is expected, name


def test_background_mutation_census_matches_registry() -> None:
    registered_producers = (
        _literal_calls("background_mutation_unit")
        | _literal_calls("_admitted_task")
    )
    assert registered_producers == set(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    )


def test_http_lifecycle_route_census_matches_registry() -> None:
    assert _literal_http_routes() == set(HTTP_ENTRYPOINT_OPERATION_TYPES)


def test_every_entrypoint_variant_has_exactly_one_descriptor() -> None:
    expected: set[str] = set()
    for operation_types in CLI_ENTRYPOINT_OPERATION_TYPES.values():
        expected.update(operation_types)
    expected.update(MCP_ENTRYPOINT_OPERATION_TYPES.values())
    expected.update(BACKGROUND_ENTRYPOINT_OPERATION_TYPES.values())
    expected.update(HTTP_ENTRYPOINT_OPERATION_TYPES.values())
    expected.update(INTERNAL_OPERATION_TYPES.values())

    assert set(OPERATION_REGISTRY) == expected


def test_every_non_safe_descriptor_declares_cross_process_exclusion() -> None:
    for descriptor in OPERATION_REGISTRY.values():
        if descriptor.safe_during_maintenance:
            continue
        assert descriptor.lock_plan
        assert descriptor.lock_plan[0] in {
            "operation-admission-shared",
            "maintenance-fence",
        }


def test_background_durable_writers_declare_their_actual_authority() -> None:
    expected = {
        'archon-reconcilers': (
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.CONTROL_PLANE, Effect.MUTATE),
        ),
        'archon-bus-drain': (
            (Authority.CANONICAL_STORE, Effect.MUTATE),
        ),
        'cli-activation-drift-capture': (
            (Authority.CONTROL_PLANE, Effect.MUTATE),
        ),
    }
    for name, claims in expected.items():
        descriptor = OPERATION_REGISTRY[
            BACKGROUND_ENTRYPOINT_OPERATION_TYPES[name]
        ]
        for authority, effect in claims:
            assert descriptor.permits(authority, effect), name


def test_lifecycle_toggle_descriptors_declare_control_plane_mutation() -> None:
    for path in ("disable", "enable"):
        operation_type = CLI_ENTRYPOINT_OPERATION_TYPES[path][0]
        descriptor = OPERATION_REGISTRY[operation_type]
        assert descriptor.permits(Authority.CONTROL_PLANE, Effect.MUTATE)


def test_absorb_has_one_permissioned_mutation_boundary() -> None:
    operation_types = CLI_ENTRYPOINT_OPERATION_TYPES["absorb"]
    assert operation_types == ("daecore.cli.absorb",)
    descriptor = OPERATION_REGISTRY[operation_types[0]]
    assert descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.OBSERVE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)


def test_sync_modes_that_restart_declare_runtime_replacement() -> None:
    for operation_type in CLI_ENTRYPOINT_OPERATION_TYPES['sync']:
        descriptor = OPERATION_REGISTRY[operation_type]
        if operation_type.endswith('.status'):
            continue
        assert descriptor.permits(Authority.RUNTIME, Effect.REPLACE), operation_type


def test_drift_state_writer_descriptors_declare_control_plane_mutation() -> None:
    operation_types = (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES["package-convergence"],
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES["cli-activation-drift-capture"],
    )
    for operation_type in operation_types:
        descriptor = OPERATION_REGISTRY[operation_type]
        assert descriptor.permits(Authority.CONTROL_PLANE, Effect.MUTATE)


def test_internal_drift_plan_is_read_only() -> None:
    descriptor = OPERATION_REGISTRY[
        CLI_ENTRYPOINT_OPERATION_TYPES["_drift-plan"][0]
    ]
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.OBSERVE)
    assert not descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
