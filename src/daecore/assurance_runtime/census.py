"""The shipped runtime's census: entrypoints, operations, authorities, models, providers and recipes."""
from __future__ import annotations

from daecore.assurance.census import (
    META_TABLES,
    STORE_TABLES,
    CensusItem,
    CensusKind,
    RuntimeCensus,
)


def collect_runtime_census(
    *, provider_ids: tuple[str, ...] | None = None, recipe_ids: tuple[str, ...] | None = None,
) -> RuntimeCensus:
    from daecore.inference.model.registry import EMBED_MODEL_SPECS
    from daecore.operations.registry import (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        CLI_ENTRYPOINT_OPERATION_TYPES,
        HTTP_ENTRYPOINT_OPERATION_TYPES,
        MCP_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
    )
    from daecore.storage.index.model_policy import ALLOWED_EMBEDDER_MODELS, ALLOWED_RERANKER_MODELS

    if provider_ids is None or recipe_ids is None:
        from daecore.assurance_runtime.builtin import builtin_registry_ids

        builtin_providers, builtin_recipes = builtin_registry_ids()
        if provider_ids is None:
            provider_ids = builtin_providers
        if recipe_ids is None:
            recipe_ids = builtin_recipes

    items: list[CensusItem] = []
    items.extend(CensusItem(CensusKind.CLI, f"cli:{name}") for name in CLI_ENTRYPOINT_OPERATION_TYPES)
    items.extend(CensusItem(CensusKind.MCP, f"mcp:{name}") for name in MCP_ENTRYPOINT_OPERATION_TYPES)
    items.extend(CensusItem(CensusKind.HTTP, f"http:{name}") for name in HTTP_ENTRYPOINT_OPERATION_TYPES)
    items.extend(CensusItem(CensusKind.JOB, f"job:{name}") for name in BACKGROUND_ENTRYPOINT_OPERATION_TYPES)
    items.extend(CensusItem(CensusKind.OPERATION, f"operation:{name}") for name in OPERATION_REGISTRY)
    items.extend(
        CensusItem(CensusKind.AUTHORITY, f"authority:store:{name}")
        for name in STORE_TABLES
    )
    items.extend(
        CensusItem(CensusKind.AUTHORITY, f"authority:meta:{name}")
        for name in META_TABLES
    )
    model_ids = set(ALLOWED_EMBEDDER_MODELS) | set(ALLOWED_RERANKER_MODELS) | set(EMBED_MODEL_SPECS)
    items.extend(CensusItem(CensusKind.MODEL, f"model:{name}") for name in model_ids)
    items.extend(CensusItem(CensusKind.PROVIDER, f"provider:{name}") for name in provider_ids)
    items.extend(CensusItem(CensusKind.RECIPE, f"recipe:{name}") for name in recipe_ids)
    return RuntimeCensus(tuple(sorted(items, key=lambda item: item.ref)))


__all__ = ["collect_runtime_census"]
