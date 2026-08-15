"""Assurance declarations owned by the canonical memory lifecycle."""
from __future__ import annotations

from daecore.assurance.contracts import (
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
            "cli:memory activate",
            "cli:memory clear-flag",
            "cli:memory decay",
            "cli:memory maintain",
            "cli:memory map",
            "cli:memory reclassify",
            "cli:memory revert-correction",
            "cli:memory search",
            "cli:memory sync-native",
            "cli:remember",
            "http:/salience/evaluate",
            "http:/salience/reset",
            "job:coactivation-synthesis",
            "job:due-forget-sweep",
            "job:memory-decay",
            "job:memory-store-initialize",
            "job:native-memory-sync",
            "mcp:annotate_memory",
            "mcp:merge_memories",
            "mcp:remember",
            "mcp:revert_correction",
            "mcp:supersede_memory",
        ),
        persisted_authority_refs=(
            "authority:store:attention_events",
            "authority:store:attention_query_representatives",
            "authority:store:coactivation_edges",
            "authority:store:conversations",
            "authority:store:events",
            "authority:store:memory_source_bindings",
            "authority:store:mirror_reconcile_state",
            "authority:store:record_holds",
            "authority:store:records",
            "authority:store:relation_endpoints",
            "authority:store:relations",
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
    )


__all__ = ["assurance_declarations"]
