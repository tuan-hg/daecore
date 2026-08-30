"""Assurance declarations owned by indexing and retrieval."""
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

_CAPABILITY_ID = "index.retrieval"
_PROVIDER_ID = "index.retrieval.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.retrieval",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:absorb",
            "cli:refresh",
            "cli:reports ingestion",
            "cli:reports stats",
            "cli:search",
            "cli:sync",
            "job:automatic-index-build",
            "job:live-reindex-watcher",
            "job:package-convergence",
            "job:projection-outbox",
            "mcp:recall",
            "mcp:recall_history",
            "mcp:recall_timeline",
            "mcp:refresh_archive",
        ),
        persisted_authority_refs=("authority:store:projection_outbox",),
    )
    health = HealthContract(
        health_id="index.retrieval.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Index and retrieval",
        area=AssuranceArea.INDEX_RETRIEVAL,
        provider_id=_PROVIDER_ID,
        # A new immutable generation can repair a failed configuration-hash
        # check between monitor ticks. The standard inspector is bounded to
        # that one served generation, so Doctor rechecks it live instead of
        # replaying a failure that the pointer has already left behind.
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(120.0),
        freshness=FreshnessPolicy(300.0, 180.0, 120.0),
        finding_policy=FindingPolicy("index.retrieval"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="continuity.recall",
                capability_id=_CAPABILITY_ID,
                title="Continuity recall",
                purpose=(
                    "Retrieve corpus and memory. Installation owns initial native "
                    "consent; ordinary sync catches up approved sources; sync connect "
                    "is later consent; sync disconnect is terminal user revocation."
                ),
                use_when=(
                    "Prior evidence could help, approved sources need catch-up, a later "
                    "source needs sync connect SOURCE, or automatic sync must be "
                    "repaired with sync --auto rather than treated as routine setup."
                ),
                avoid_when=(
                    "Skip recall when the task is self-contained. Do not invent native "
                    "consent or treat refresh as routine sync. Absorb registers one "
                    "workspace; sync owns native-source policy and catch-up."
                ),
            ),
        ),
    )


__all__ = ["assurance_declarations"]
