"""Assurance declarations owned by host integration setup."""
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

_CAPABILITY_ID = "host.integrations"
_PROVIDER_ID = "host.integrations.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.setup",
        declaration_version=1,
        applicability=ApplicabilityPolicy.OPTIONAL_EXPLICIT,
        allowed_disabled_reasons=frozenset({"no_supported_host", "operator_disabled"}),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:install",
            "cli:runtime hosts",
            "cli:setup",
            "cli:uninstall",
        ),
        persisted_authority_refs=(),
    )
    health = HealthContract(
        health_id="host.integrations.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Host integration",
        area=AssuranceArea.HOST_INTEGRATIONS,
        provider_id=_PROVIDER_ID,
        # Host parity spans the fixed set of user-scoped owned files. The
        # monitor materializes that proof; ordinary Doctor does not re-plan
        # setup or launch host subprocesses.
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("host.configuration.changed",)),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy("host.integrations"),
        repair_recipe_ids=(
            "host.sentinel-orphans.repair",
            "host.templates.refresh",
        ),
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        recipe_ids=(
            "host.sentinel-orphans.repair",
            "host.templates.refresh",
        ),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="host.integration",
                capability_id=_CAPABILITY_ID,
                title="Host integration",
                purpose="Install and maintain user-scoped Constitution and MCP wiring for supported hosts.",
                use_when="a local agent host needs setup, parity checking, repair, refresh, or removal.",
                avoid_when="host integration is not selected or the task concerns Daecore data rather than host wiring.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
