"""Assurance declarations owned by the canonical memory lifecycle."""
from __future__ import annotations

from daecore.assurance.contracts import (
    AgentCapabilityDeclaration,
    ApplicabilityPolicy,
    AssuranceArea,
    CapabilityContract,
    DeepRequirement,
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


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.memory",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:forget",
            "cli:memory reclassify",
            "cli:memory revert-correction",
            "cli:memory tier",
            "cli:remember",
            "cli:reports memory",
            "job:recall-return",
            "job:due-forget-sweep",
            "job:memory-store-initialize",
            "job:native-memory-sync",
            "mcp:annotate_memory",
            "mcp:merge_memories",
            "mcp:remember",
            "mcp:revert_correction",
            "mcp:supersede_memory",
            "mcp:update_citations",
        ),
        persisted_authority_refs=(
            "authority:store:canonical_citations",
            "authority:store:conversations",
            "authority:store:response_writes",
            "authority:store:durable_reference_index",
            "authority:store:event_activity",
            "authority:store:events",
            "authority:store:memory_source_bindings",
            "authority:store:mutation_invocations",
            "authority:store:mutation_invocation_references",
            "authority:store:query_occurrences",
            "authority:store:query_result_links",
            "authority:store:mirror_reconcile_state",
            "authority:store:record_holds",
            "authority:store:record_queries",
            "authority:store:records",
            # FTS owns these shadow tables within the canonical store transaction.
            "authority:store:records_fts",
            "authority:store:records_fts_config",
            "authority:store:records_fts_data",
            "authority:store:records_fts_docsize",
            "authority:store:records_fts_idx",
        ),
    )
    health = HealthContract(
        health_id="memory.lifecycle.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Memory lifecycle",
        area=AssuranceArea.MEMORY_LIFECYCLE,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("memory.changed",), durable_catch_up=True),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy("memory.lifecycle"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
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
