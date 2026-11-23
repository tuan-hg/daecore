"""Built-in feature declaration discovery, operation-surface projection and lifecycle intents."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore.assurance.catalog import (
    AssuranceCatalog,
    CatalogExclusion,
    CatalogValidationError,
    ExclusionReason,
)
from daecore.assurance.declarations import FeatureDeclarations
from daecore.assurance.intent import (
    IntentRegistry,
    intent_registry_path,
    reconcile_lifecycle_intents,
)


def _declaration_factories() -> tuple[Callable[[], FeatureDeclarations], ...]:
    from daecore.assurance.control import assurance_declarations as monitoring
    from daecore.backup.assurance import assurance_declarations as recovery
    from daecore.config.assurance import assurance_declarations as runtime
    from daecore.daemon.assurance import assurance_declarations as background
    from daecore.inference.assurance import assurance_declarations as models
    from daecore.memory.assurance import assurance_declarations as memory
    from daecore.observability.assurance import assurance_declarations as observability
    from daecore.retrieval.assurance import assurance_declarations as retrieval
    from daecore.setup.assurance import assurance_declarations as hosts
    from daecore.storage.assurance import assurance_declarations as storage

    return (
        runtime,
        models,
        storage,
        memory,
        retrieval,
        observability,
        background,
        monitoring,
        hosts,
        recovery,
    )


def builtin_feature_declarations() -> tuple[FeatureDeclarations, ...]:
    return tuple(factory() for factory in _declaration_factories())


def builtin_registry_ids() -> tuple[tuple[str, ...], tuple[str, ...]]:
    declarations = builtin_feature_declarations()
    providers = tuple(sorted(provider for item in declarations for provider in item.provider_ids))
    recipes = tuple(sorted(recipe for item in declarations for recipe in item.recipe_ids))
    return providers, recipes


def _operation_surface_snapshot():
    from daecore.operations.registry import (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        CLI_ENTRYPOINT_OPERATION_TYPES,
        HTTP_ENTRYPOINT_OPERATION_TYPES,
        MCP_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
        REPAIR_OPERATION_TYPES,
    )

    return {
        "cli": {
            key: list(value)
            for key, value in sorted(CLI_ENTRYPOINT_OPERATION_TYPES.items())
        },
        "mcp": dict(sorted(MCP_ENTRYPOINT_OPERATION_TYPES.items())),
        "http": dict(sorted(HTTP_ENTRYPOINT_OPERATION_TYPES.items())),
        "job": dict(sorted(BACKGROUND_ENTRYPOINT_OPERATION_TYPES.items())),
        "repair": dict(sorted(REPAIR_OPERATION_TYPES.items())),
        "operations": sorted(OPERATION_REGISTRY),
    }


def _operation_exclusions(
    declarations: tuple[FeatureDeclarations, ...],
) -> tuple[CatalogExclusion, ...]:
    payload = _operation_surface_snapshot()

    owners: dict[str, str] = {}
    for declarations_item in declarations:
        for capability in declarations_item.capabilities:
            for ref in capability.entrypoint_refs:
                prior = owners.setdefault(ref, capability.capability_id)
                if prior != capability.capability_id:
                    raise CatalogValidationError(
                        f"entrypoint {ref} has competing owners: {prior}, {capability.capability_id}"
                    )

    operation_owners: dict[str, str] = {}
    for kind in ("cli", "mcp", "http", "job"):
        for name, raw_operations in payload[kind].items():
            ref = f"{kind}:{name}"
            owner = owners.get(ref)
            if owner is None:
                raise CatalogValidationError(f"registered entrypoint lacks capability owner: {ref}")
            operations = raw_operations if isinstance(raw_operations, list) else [raw_operations]
            for operation in operations:
                prior = operation_owners.setdefault(operation, owner)
                if prior != owner:
                    raise CatalogValidationError(
                        f"operation {operation} is reached by competing capabilities: {prior}, {owner}"
                    )

    recipe_owners: dict[str, str] = {}
    for declarations_item in declarations:
        for health in declarations_item.health_contracts:
            for recipe_id in health.repair_recipe_ids:
                prior = recipe_owners.setdefault(recipe_id, health.capability_id)
                if prior != health.capability_id:
                    raise CatalogValidationError(
                        f"repair recipe {recipe_id} has competing capability owners: "
                        f"{prior}, {health.capability_id}"
                    )
    for recipe_id, operation in payload["repair"].items():
        owner = recipe_owners.get(recipe_id)
        if owner is None:
            raise CatalogValidationError(
                f"repair operation lacks a linked health owner: {recipe_id}"
            )
        operation_owners[operation] = owner

    internal_owners = {
        "daecore.internal.assurance.repair.admission": "monitoring.repair",
        "daecore.internal.canonical.store.mutation": "storage.encryption",
        "daecore.internal.configuration.mutation": "runtime.configuration",
        "daecore.internal.import.project.links": "storage.encryption",
        "daecore.internal.memory.import.publication": "storage.encryption",
        "daecore.internal.runtime.update": "runtime.configuration",
        "daecore.internal.runtime.update.cleanup": "runtime.configuration",
        "daecore.internal.host.configuration.mutation": "host.integrations",
        "daecore.internal.key.material.management": "storage.encryption",
        "daecore.internal.key.material.provision": "storage.encryption",
        "daecore.internal.recovery.checkpoint.create": "recovery.checkpoints",
        "daecore.internal.recovery.checkpoint.verify": "recovery.checkpoints",
    }
    operation_owners.update(internal_owners)
    actual_operations = set(payload["operations"])
    if set(operation_owners) != actual_operations:
        missing = sorted(actual_operations - set(operation_owners))
        extra = sorted(set(operation_owners) - actual_operations)
        raise CatalogValidationError(
            f"operation ownership mismatch (missing={missing}, unregistered={extra})"
        )
    return tuple(
        CatalogExclusion(
            ref=f"operation:{operation}",
            owner="daecore.operations",
            reason=ExclusionReason.IMPLEMENTATION_DETAIL,
            covered_by_capability_id=capability_id,
        )
        for operation, capability_id in sorted(operation_owners.items())
    )


def build_catalog_from_declarations(
    declarations: tuple[FeatureDeclarations, ...],
) -> AssuranceCatalog:
    """Compile one already-captured declaration set without re-running owners."""
    catalog = AssuranceCatalog.build(
        capabilities=(capability for item in declarations for capability in item.capabilities),
        health_contracts=(health for item in declarations for health in item.health_contracts),
        provider_ids=(provider for item in declarations for provider in item.provider_ids),
        recipe_ids=(recipe for item in declarations for recipe in item.recipe_ids),
        surface_ownership=(surface for item in declarations for surface in item.surface_ownership),
        exclusions=(
            *(exclusion for item in declarations for exclusion in item.exclusions),
            *_operation_exclusions(declarations),
        ),
    )
    missing_areas = set(catalog.public_areas) - {
        health.area for health in catalog.health_contracts.values()
    }
    if missing_areas:
        raise CatalogValidationError(
            "built-in catalog leaves public areas empty: "
            + ", ".join(sorted(area.value for area in missing_areas))
        )
    return catalog


def build_builtin_catalog() -> AssuranceCatalog:
    return build_catalog_from_declarations(builtin_feature_declarations())


@dataclass(frozen=True, slots=True)
class AbsentFeatures:
    """What a Doctor campaign leaves out for optional features this installation lacks."""

    checks: frozenset[str] = frozenset()
    """Health ids left out of the whole campaign: plan, progress, results, seal and diagnostics."""
    reasons: frozenset[str] = frozenset()
    """Reason codes whose earlier findings on a check that stays are left out of the diagnostics."""


# An installation with every optional feature, or a caller that leaves nothing out.
NOTHING_ABSENT = AbsentFeatures()


def absent_features(home: Path) -> AbsentFeatures:
    """The optional features' checks and reasons a Doctor campaign on ``home`` leaves out.

    Nothing a Doctor view shows then reveals a feature that is not installed. The
    background monitor keeps observing every check, so an earlier finding still
    resolves after the feature is removed; the ledger keeps every finding.
    """
    from daecore.classifier.installation import visible
    from daecore.daemon.assurance import LABELING_HEALTH_ID

    if visible(home):
        return NOTHING_ABSENT
    # The model check's own warning about the classifier's model, as its provider words it.
    return AbsentFeatures(frozenset({LABELING_HEALTH_ID}), frozenset({'classifier_model_unavailable'}))


def reconcile_builtin_intents(
    *,
    source: str,
    source_version: str,
    managed_capability_ids: frozenset[str],
    enabled_capability_ids: frozenset[str] = frozenset(),
    home_dir: Path | str | None = None,
) -> IntentRegistry:
    """Reconcile built-in intent owned by an explicit lifecycle action."""
    catalog = build_builtin_catalog()
    return reconcile_lifecycle_intents(
        intent_registry_path(home_dir),
        capabilities=catalog.capabilities.values(),
        source=source,
        source_version=source_version,
        managed_capability_ids=managed_capability_ids,
        enabled_capability_ids=enabled_capability_ids,
    )


__all__ = [
    "AbsentFeatures",
    "NOTHING_ABSENT",
    "absent_features",
    "build_catalog_from_declarations",
    "build_builtin_catalog",
    "builtin_feature_declarations",
    "builtin_registry_ids",
    "reconcile_builtin_intents",
]
