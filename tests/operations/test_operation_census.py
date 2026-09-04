from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from daecore.operations.contract import Authority, Effect, Idempotency
from daecore.operations.registry import (
    _REPAIR_RESOURCE_CLASS,
    BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
    CLI_ENTRYPOINT_OPERATION_TYPES,
    HTTP_ENTRYPOINT_OPERATION_TYPES,
    INTERNAL_OPERATION_TYPES,
    MCP_ENTRYPOINT_OPERATION_TYPES,
    OPERATION_REGISTRY,
    REFRESH_OFFLINE_OPERATION_TYPE,
    REPAIR_OPERATION_TYPES,
    operation_type_for_cli,
)
from tests.architecture import _census

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "daecore"


def _cli_leaves() -> set[str]:
    """Terminal command paths, read from the one production surface census.

    Re-deriving the tree here is how a leaf ends up admitted by the operation
    registry while help, dispatch, or visibility disagree about it.
    """
    from daecore.cli.parser import build_parser
    from daecore.cli.parser.surface import RouteKind, command_routes

    return {
        route.spelling
        for route in command_routes(build_parser())
        if route.kind is RouteKind.LEAF
    }


def _static_string_calls(function_name: str) -> set[str]:
    found: set[str] = set()
    for path in SRC.rglob("*.py"):
        found.update(
            _census.static_string_call_arguments(path, frozenset({function_name}))
        )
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
        if name != "Route":
            continue
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            found.add(first.value)
        elif isinstance(first, ast.Name):
            # Routes shared with the relay are spelled as its constants.
            from daecore import relay

            route = getattr(relay, first.id, None)
            if isinstance(route, str):
                found.add(route)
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
    read_only = {"health", "inspect_memory"}
    for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items():
        descriptor = OPERATION_REGISTRY[operation_type]
        expected = (
            Idempotency.READ_ONLY
            if name in read_only
            else Idempotency.NON_REPLAYABLE
        )
        assert descriptor.idempotency is expected, name


# Background operations that deliberately bypass `background_mutation_unit`.
# That helper is what re-checks the durable kill switch and enrols a unit in
# quiescence accounting, so an exemption is a real reduction in guarantees and
# has to be named here rather than acquired by writing a new admission helper.
_QUIESCENCE_EXEMPT_BACKGROUND_OPERATIONS = frozenset({
    # Runs from inside the maintenance quiesce handler, after admission closes
    # and before quiescence is requested. The ordinary gate would refuse it on
    # the fence it is running under and leave the receipt epoch un-advanced.
    "delivery-receipt-drain",
})


def test_background_mutation_census_matches_registry() -> None:
    registered_producers = (
        _static_string_calls("background_mutation_unit")
        | _static_string_calls("_admitted_task")
        | _static_string_calls("_settlement_scope")
    )
    assert registered_producers == set(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    )


def test_only_named_background_operations_bypass_the_quiescence_gate() -> None:
    gated = (
        _static_string_calls("background_mutation_unit")
        | _static_string_calls("_admitted_task")
    )
    exempt = set(BACKGROUND_ENTRYPOINT_OPERATION_TYPES) - gated
    assert exempt == set(_QUIESCENCE_EXEMPT_BACKGROUND_OPERATIONS)


def test_every_quiescence_exempt_operation_is_declared_maintenance_safe() -> None:
    # The exemption and the descriptor flag have to agree: an operation that
    # skips the gate but is still refused on the maintenance fence gets the
    # worst of both — no quiescence accounting and no ability to run.
    for name in _QUIESCENCE_EXEMPT_BACKGROUND_OPERATIONS:
        descriptor = OPERATION_REGISTRY[BACKGROUND_ENTRYPOINT_OPERATION_TYPES[name]]
        assert descriptor.safe_during_maintenance, name
    for name, operation_type in BACKGROUND_ENTRYPOINT_OPERATION_TYPES.items():
        if name in _QUIESCENCE_EXEMPT_BACKGROUND_OPERATIONS:
            continue
        assert not OPERATION_REGISTRY[operation_type].safe_during_maintenance, name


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
    expected.update(REPAIR_OPERATION_TYPES.values())

    assert set(OPERATION_REGISTRY) == expected


def test_every_repair_recipe_declares_its_resource_class_explicitly() -> None:
    assert set(_REPAIR_RESOURCE_CLASS) == set(REPAIR_OPERATION_TYPES)


def test_every_non_safe_descriptor_declares_cross_process_exclusion() -> None:
    for descriptor in OPERATION_REGISTRY.values():
        if descriptor.safe_during_maintenance:
            continue
        assert descriptor.lock_plan
        assert descriptor.lock_plan[0] in {
            "operation-admission-shared",
            "operation-admission-exclusive",
            "maintenance-fence",
        }


def test_background_durable_writers_declare_their_actual_authority() -> None:
    expected = {
        'assurance-monitor': (
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.CONTROL_PLANE, Effect.MUTATE),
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


def test_install_owns_the_refresh_publication_it_composes() -> None:
    operation_types = CLI_ENTRYPOINT_OPERATION_TYPES["install"]
    assert operation_types == ("daecore.cli.install",)
    descriptor = OPERATION_REGISTRY[operation_types[0]]
    assert descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
    assert descriptor.permits(Authority.HOST_INTEGRATION, Effect.MUTATE)
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    assert descriptor.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    assert descriptor.resource_claim.profile == "model-heavy"


def test_offline_refresh_holds_the_profile_transition_authority() -> None:
    # `daecore refresh` completes a staged execution-profile transition inside
    # the offline maintenance fence. The pair activation must reuse that
    # context: a nested operation scope is refused by the fence's own durable
    # artifacts, so the offline refresh grant has to cover every authority the
    # transition exercises.
    from daecore.daemon.activation import TRANSITION_AUTHORITY_CLAIMS

    descriptor = OPERATION_REGISTRY[REFRESH_OFFLINE_OPERATION_TYPE]
    for authority, effect in TRANSITION_AUTHORITY_CLAIMS:
        assert descriptor.permits(authority, effect), (authority, effect)


def test_sync_modes_that_restart_declare_runtime_replacement() -> None:
    for operation_type in CLI_ENTRYPOINT_OPERATION_TYPES['sync']:
        descriptor = OPERATION_REGISTRY[operation_type]
        if operation_type.endswith(('.auto', '.off')):
            assert descriptor.permits(Authority.RUNTIME, Effect.REPLACE), operation_type
        else:
            assert not descriptor.permits(Authority.RUNTIME, Effect.REPLACE), operation_type


def test_sync_consent_preview_is_read_only_and_apply_owns_the_writes() -> None:
    for action in ('connect', 'disconnect'):
        preview_type = operation_type_for_cli(SimpleNamespace(
            cmd='sync', sync_action=action, dry_run=True,
        ))
        apply_type = operation_type_for_cli(SimpleNamespace(
            cmd='sync', sync_action=action, dry_run=False,
        ))
        preview = OPERATION_REGISTRY[preview_type]
        apply = OPERATION_REGISTRY[apply_type]

        assert preview_type.endswith(f'.{action}.preview')
        assert preview.idempotency is Idempotency.READ_ONLY
        assert preview.permits(Authority.CONFIGURATION, Effect.OBSERVE)
        assert preview.permits(Authority.CANONICAL_STORE, Effect.OBSERVE)
        assert not preview.permits(Authority.CONFIGURATION, Effect.MUTATE)
        assert not preview.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
        assert apply_type.endswith(f'.{action}.apply')
        assert apply.permits(Authority.CONFIGURATION, Effect.MUTATE)
        assert apply.permits(Authority.CANONICAL_STORE, Effect.MUTATE)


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


def test_transfer_publication_owns_only_the_state_it_replaces() -> None:
    descriptor = OPERATION_REGISTRY[
        INTERNAL_OPERATION_TYPES['continuity-transfer-publication']
    ]
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.REPLACE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    assert not descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
