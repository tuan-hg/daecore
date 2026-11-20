from __future__ import annotations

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
    from daecore.cli.parser.builder import build_parser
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


def _http_routes() -> set[str]:
    """Paths the daemon's HTTP builder registers on a fresh application."""
    from starlette.applications import Starlette

    from daecore.server.http.builder import wrap_http_app

    app = Starlette()
    wrap_http_app(app)
    return {route.path for route in app.routes}


def _live_mcp_tools() -> set[str]:
    import daecore.server.application as server

    app = server.create_application(server.AgentFeatures(classifier_installed=True))
    direct = getattr(app, "_tools", None)
    if isinstance(direct, list):
        return {str(item) for item in direct}
    manager = getattr(app, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if isinstance(tools, dict):
        return set(tools)
    raise AssertionError("MCP tool registry is unavailable for the operation census")


def test_cli_parser_leaf_census_matches_registry() -> None:
    assert _cli_leaves() == set(CLI_ENTRYPOINT_OPERATION_TYPES)


def test_live_mcp_tool_census_matches_registry() -> None:
    assert _live_mcp_tools() == set(MCP_ENTRYPOINT_OPERATION_TYPES)


def test_public_mcp_idempotency_matches_enforced_replay_contract() -> None:
    read_only = {"browse", "explore_link", "fetch_stats", "health", "inspect"}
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
        _static_string_calls("background_mutation_unit")
        | _static_string_calls("_admitted_task")
    )
    assert registered_producers == set(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    )


def test_no_background_operation_bypasses_maintenance() -> None:
    for name, operation_type in BACKGROUND_ENTRYPOINT_OPERATION_TYPES.items():
        assert not OPERATION_REGISTRY[operation_type].safe_during_maintenance, name


def test_http_lifecycle_route_census_matches_registry() -> None:
    assert _http_routes() == set(HTTP_ENTRYPOINT_OPERATION_TYPES)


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


def test_each_authority_is_claimed_by_a_registered_operation() -> None:
    claimed = {claim.authority for op in OPERATION_REGISTRY.values() for claim in op.authorities}
    assert set(Authority) == claimed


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
        assert descriptor.permits(Authority.RUNTIME, Effect.REPLACE) is (path == "enable")


def test_absorb_keeps_its_mutation_identity_and_separates_preview() -> None:
    operation_types = CLI_ENTRYPOINT_OPERATION_TYPES["add"]
    assert operation_types == ("daecore.cli.absorb", "daecore.cli.absorb.preview")
    descriptor = OPERATION_REGISTRY[operation_types[0]]
    assert descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.OBSERVE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    preview = OPERATION_REGISTRY[operation_types[1]]
    assert all(claim.effect is Effect.OBSERVE for claim in preview.authorities)
    assert not preview.permits(Authority.CONFIGURATION, Effect.MUTATE)
    assert not preview.permits(Authority.INDEX_GENERATION, Effect.REPLACE)


def test_install_owns_the_refresh_publication_it_composes() -> None:
    assert "install" not in CLI_ENTRYPOINT_OPERATION_TYPES
    assert "daecore.cli.install" in CLI_ENTRYPOINT_OPERATION_TYPES["setup"]
    descriptor = OPERATION_REGISTRY["daecore.cli.install"]
    assert descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
    assert descriptor.permits(Authority.HOST_INTEGRATION, Effect.MUTATE)
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    assert descriptor.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    # Its model step, short of disk space, runs the daily cleanup.
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.DESTROY)
    assert descriptor.resource_claim.profile == "model-heavy"


def test_offline_refresh_never_replaces_the_runtime_or_host_integration() -> None:
    # Only the update command moves the runtime; a rebuild publishes an index generation.
    descriptor = OPERATION_REGISTRY[REFRESH_OFFLINE_OPERATION_TYPE]
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    assert not descriptor.permits(Authority.RUNTIME, Effect.REPLACE)
    assert not descriptor.permits(Authority.HOST_INTEGRATION, Effect.MUTATE)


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
        INTERNAL_OPERATION_TYPES['memory-import-publication']
    ]
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.REPLACE)
    assert descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
    assert not descriptor.permits(Authority.CONFIGURATION, Effect.MUTATE)
