"""Assurance declarations owned by runtime configuration."""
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

_CAPABILITY_ID = "runtime.configuration"
_PROVIDER_ID = "runtime.configuration.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.config",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:_drift-plan",
            "cli:disable",
            "cli:enable",
            "cli:runtime rollback",
            "cli:runtime versions",
            "cli:update",
            "cli:use",
            "cli:version",
            "mcp:health",
            "mcp:set_active_workspace",
        ),
        persisted_authority_refs=(),
    )
    health = HealthContract(
        health_id="runtime.configuration.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Runtime configuration",
        area=AssuranceArea.RUNTIME_CONFIGURATION,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(60.0, ("configuration.changed",)),
        freshness=FreshnessPolicy(180.0, 120.0, 60.0),
        finding_policy=FindingPolicy("runtime.configuration"),
        repair_recipe_ids=("runtime.current-pointer.repair",),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        recipe_ids=("runtime.current-pointer.repair",),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="workspace.runtime",
                capability_id=_CAPABILITY_ID,
                title="Workspace and runtime control",
                purpose="Inspect or change the active workspace and installation runtime posture.",
                use_when="workspace scope or runtime configuration is ambiguous, unhealthy, or must change explicitly.",
                avoid_when="scope is already resolved and the task needs no runtime diagnosis or control.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
