"""Mechanical inventories whose unexplained growth fails assurance coverage."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CensusKind(str, Enum):
    CLI = "cli"
    MCP = "mcp"
    HTTP = "http"
    JOB = "job"
    OPERATION = "operation"
    AUTHORITY = "authority"
    MODEL = "model"
    PROVIDER = "provider"
    RECIPE = "recipe"


@dataclass(frozen=True, order=True, slots=True)
class CensusItem:
    kind: CensusKind
    ref: str

    def __post_init__(self) -> None:
        expected_prefix = f"{self.kind.value}:"
        if not self.ref.startswith(expected_prefix):
            raise ValueError(f"{self.kind.value} census ref must start with {expected_prefix!r}")


@dataclass(frozen=True, slots=True)
class RuntimeCensus:
    items: tuple[CensusItem, ...]

    def __post_init__(self) -> None:
        if len(self.items) != len({item.ref for item in self.items}):
            raise ValueError("runtime census contains duplicate references")

    def with_item(self, item: CensusItem) -> RuntimeCensus:
        return RuntimeCensus(tuple(sorted((*self.items, item), key=lambda value: value.ref)))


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
    from daecore.storage.encrypted_meta_schema import EXPECTED_ENCRYPTED_META_TABLES
    from daecore.storage.encrypted_schema import EXPECTED_ENCRYPTED_TABLES
    from daecore.storage.model_policy import ALLOWED_EMBEDDER_MODELS, ALLOWED_RERANKER_MODELS

    if provider_ids is None or recipe_ids is None:
        from daecore.assurance.builtin import builtin_registry_ids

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
        for name in EXPECTED_ENCRYPTED_TABLES
    )
    items.extend(
        CensusItem(CensusKind.AUTHORITY, f"authority:meta:{name}")
        for name in EXPECTED_ENCRYPTED_META_TABLES
    )
    model_ids = set(ALLOWED_EMBEDDER_MODELS) | set(ALLOWED_RERANKER_MODELS) | set(EMBED_MODEL_SPECS)
    items.extend(CensusItem(CensusKind.MODEL, f"model:{name}") for name in model_ids)
    items.extend(CensusItem(CensusKind.PROVIDER, f"provider:{name}") for name in provider_ids)
    items.extend(CensusItem(CensusKind.RECIPE, f"recipe:{name}") for name in recipe_ids)
    return RuntimeCensus(tuple(sorted(items, key=lambda item: item.ref)))


__all__ = ["CensusItem", "CensusKind", "RuntimeCensus", "collect_runtime_census"]
