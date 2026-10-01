"""Mechanical inventories whose unexplained growth fails assurance coverage."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# The tables each encrypted store holds. The census declares them so that
# taking it imports neither store's schema; a test keeps both equal to the
# tables the schemas expect.
STORE_TABLES = frozenset({
    "canonical_citations", "daecore_meta", "durable_reference_index", "event_activity", "events",
    "mirror_reconcile_state", "mutation_invocation_references", "mutation_invocations", "projection_outbox",
    "query_occurrences", "query_result_links", "record_holds", "record_queries", "records", "records_fts",
    "records_fts_config", "records_fts_data", "records_fts_docsize", "records_fts_idx", "response_writes",
    "runtime_state", "stamp_ledger",
})
META_TABLES = frozenset({
    "assurance_breach_state", "assurance_findings", "assurance_heartbeat_journal", "assurance_ledger",
    "assurance_monitor_state", "assurance_recovery_policy", "assurance_recovery_state", "assurance_repairs",
    "assurance_scans", "assurance_schedule_state", "checkpoints", "daecore_meta", "merkle_roots",
})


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
    from daecore.storage.index.model_policy import ALLOWED_EMBEDDER_MODELS, ALLOWED_RERANKER_MODELS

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


__all__ = [
    "META_TABLES",
    "STORE_TABLES",
    "CensusItem",
    "CensusKind",
    "RuntimeCensus",
    "collect_runtime_census",
]
