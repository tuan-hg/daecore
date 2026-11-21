"""Assurance declarations owned by the canonical memory lifecycle."""
from __future__ import annotations

from daecore.assurance.contracts import (
    AgentCapabilityDeclaration,
    ApplicabilityPolicy,
    AssuranceArea,
    CapabilityContract,
    DoctorRequirement,
    EvidencePrivacyClass,
    FindingPolicy,
    FreshnessPolicy,
    HealthContract,
    MonitorPolicy,
    StandardEvidencePolicy,
)
from daecore.assurance.declarations import FeatureDeclarations

_CAPABILITY_ID = "memory.lifecycle"
_PROVIDER_ID = "memory.lifecycle.provider"
# Each check that judges one part of the memory store, by public name; Memory
# links keeps the capability's own id.
_CHECKS = (
    ("memory.lifecycle", "Memory links"),
    ("memory.word-index", "Exact-word index"),
    ("memory.search-updates", "Search updates"),
    ("memory.code-references", "Code reference checks"),
)


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.memory",
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:forget",
            "cli:memory health",
            "cli:memory reclassify",
            "cli:memory rebuild-word-index",
            "cli:memory correct",
            "cli:memory revert",
            "cli:remember",
            "job:recall-return",
            "job:due-forget-sweep",
            "job:facet-labeler",
            "job:memory-store-initialize",
            "job:native-memory-sync",
            "mcp:annotate_memory",
            "mcp:correct_memory",
            "mcp:remember",
            "mcp:revert_correction",
            "mcp:update_citations",
        ),
        persisted_authority_refs=(
            "authority:store:canonical_citations",
            "authority:store:correction_cancellations",
            "authority:store:correction_effects",
            "authority:store:correction_operations",
            "authority:store:correction_participants",
            "authority:store:response_writes",
            "authority:store:durable_reference_index",
            "authority:store:event_activity",
            "authority:store:events",
            "authority:store:facet_label_attempts",
            "authority:store:facet_labels",
            "authority:store:imported_file_members",
            "authority:store:imported_file_publications",
            "authority:store:imported_files",
            "authority:store:mutation_invocations",
            "authority:store:mutation_invocation_references",
            "authority:store:query_occurrences",
            "authority:store:query_result_links",
            "authority:store:mirror_reconcile_state",
            "authority:store:name_alias_maps",
            "authority:store:name_coverage",
            "authority:store:name_match_sets",
            "authority:store:name_results",
            "authority:store:name_reviews",
            "authority:store:name_round_assertions",
            "authority:store:name_round_dropped",
            "authority:store:name_round_projects",
            "authority:store:name_rounds",
            "authority:store:name_rows",
            "authority:store:name_targets",
            "authority:store:notes_fts",
            "authority:store:notes_fts_config",
            "authority:store:notes_fts_content",
            "authority:store:notes_fts_data",
            "authority:store:notes_fts_docsize",
            "authority:store:notes_fts_idx",
            "authority:store:record_holds",
            "authority:store:record_queries",
            "authority:store:records",
            # FTS owns these shadow tables within the canonical store transaction.
            "authority:store:records_fts",
            "authority:store:records_fts_config",
            "authority:store:records_fts_data",
            "authority:store:records_fts_docsize",
            "authority:store:records_fts_idx",
            "authority:store:workspace_aliases",
        ),
    )
    checks = tuple(
        HealthContract(
            health_id=f"{stem}.health",
            capability_id=_CAPABILITY_ID,
            owner=capability.owner,
            public_name=public_name,
            area=AssuranceArea.MEMORY_LIFECYCLE,
            provider_id=f"{stem}.provider",
            standard_evidence=StandardEvidencePolicy.PERSISTED,
            doctor_requirement=DoctorRequirement.REQUIRED,
            monitor_policy=MonitorPolicy(300.0),
            freshness=FreshnessPolicy.for_cadence(300.0),
            finding_policy=FindingPolicy(stem),
            repair_recipe_ids=(),
            privacy_class=EvidencePrivacyClass.CONTENT_FREE,
        )
        for stem, public_name in _CHECKS
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=checks,
        provider_ids=tuple(health.provider_id for health in checks),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="memory.stewardship",
                capability_id=_CAPABILITY_ID,
                title="Durable memory stewardship",
                purpose=(
                    "Create, correct, consolidate, or restore owned memory, cite the "
                    "evidence behind it, and append notes to owned or imported memory."
                ),
                use_when=(
                    "knowledge settled or the user asked to keep it, owned memory "
                    "needs correction, or owned or imported memory needs additional "
                    "context."
                ),
                avoid_when=(
                    "nothing durable changed, a proposal is still being weighed, or "
                    "the target is corpus evidence."
                ),
            ),
        ),
    )


__all__ = ["assurance_declarations"]
