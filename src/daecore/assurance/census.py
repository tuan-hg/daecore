"""Mechanical inventories whose unexplained growth fails assurance coverage."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# The tables each encrypted store holds. The census declares them so that
# taking it imports neither store's schema; a test keeps both equal to the
# tables the schemas expect.
STORE_TABLES = frozenset({
    "canonical_citations", "correction_cancellations", "correction_effects", "correction_operations",
    "correction_participants", "daecore_meta", "durable_reference_index", "event_activity", "events",
    "facet_label_attempts", "facet_labels", "imported_file_members", "imported_file_publications", "imported_files",
    "mirror_reconcile_state",
    "mutation_invocation_references", "mutation_invocations",
    "name_alias_maps", "name_coverage", "name_match_sets", "name_results", "name_reviews", "name_round_assertions",
    "name_round_dropped", "name_round_projects", "name_rounds", "name_rows", "name_targets", "notes_fts",
    "notes_fts_config", "notes_fts_content", "notes_fts_data", "notes_fts_docsize", "notes_fts_idx", "projection_outbox",
    "query_occurrences", "query_result_links", "record_holds", "record_queries", "records", "records_fts",
    "records_fts_config", "records_fts_data", "records_fts_docsize", "records_fts_idx", "response_writes",
    "runtime_state", "stamp_ledger", "workspace_aliases",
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

__all__ = [
    "META_TABLES",
    "STORE_TABLES",
    "CensusItem",
    "CensusKind",
    "RuntimeCensus",
]
