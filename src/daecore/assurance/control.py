"""Self-declarations for assurance monitoring and repair integrity."""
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

_CAPABILITY_ID = "monitoring.repair"
_PROVIDER_ID = "monitoring.repair.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.assurance",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:doctor",
            "cli:reports audit",
            "cli:reports monitoring",
            "cli:reports telemetry",
            "job:assurance-monitor",
            "job:cli-activation-drift-capture",
            "mcp:browse",
            "mcp:explore_links",
            "mcp:fetch_stats",
            "mcp:inspect",
        ),
        persisted_authority_refs=(
            "authority:meta:checkpoints",
            "authority:meta:merkle_roots",
            "authority:meta:assurance_ledger",
            "authority:meta:assurance_heartbeat_journal",
            "authority:meta:assurance_monitor_state",
            "authority:meta:assurance_schedule_state",
            "authority:meta:assurance_findings",
            "authority:meta:assurance_repairs",
            "authority:meta:assurance_breach_state",
            "authority:meta:assurance_scans",
        ),
    )
    health = HealthContract(
        health_id="monitoring.repair.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Monitoring and repair integrity",
        area=AssuranceArea.MONITORING_REPAIR,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(60.0, ("assurance.changed",), durable_catch_up=True),
        freshness=FreshnessPolicy(180.0, 120.0, 60.0),
        finding_policy=FindingPolicy("monitoring.repair"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        recipe_ids=(),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="evidence.inspection",
                capability_id=_CAPABILITY_ID,
                title="Evidence navigation",
                purpose=(
                    "Read one known record id exactly, follow its links, answer exact "
                    "metadata questions, and diagnose assurance findings."
                ),
                use_when=(
                    "a returned id needs its exact record, history, provenance or links, "
                    "or a question needs exact metadata rather than relevance."
                ),
                avoid_when="the need is open-ended relevance search; recall owns that.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
