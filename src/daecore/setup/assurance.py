"""Assurance declarations owned by host integration setup."""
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

_CAPABILITY_ID = "host.integrations"
_PROVIDER_ID = "host.integrations.provider"
_MODEL_REPORTING_PROVIDER_ID = "host.model-reporting.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.setup",
        applicability=ApplicabilityPolicy.OPTIONAL_EXPLICIT,
        allowed_disabled_reasons=frozenset({"no_supported_host", "operator_disabled"}),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:setup",
            "cli:uninstall",
        ),
        persisted_authority_refs=(),
    )
    health = HealthContract(
        health_id="host.integrations.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Agent app setup",
        area=AssuranceArea.HOST_INTEGRATIONS,
        provider_id=_PROVIDER_ID,
        # Host parity spans the fixed set of user-scoped owned files. The
        # monitor materializes that proof; Doctor does not re-plan
        # setup or launch host subprocesses.
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        # Agent app files change when setup or a person edits them.
        monitor_policy=MonitorPolicy(900.0, ("host.configuration.changed",)),
        freshness=FreshnessPolicy.for_cadence(900.0),
        finding_policy=FindingPolicy("host.integrations"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )
    # Whether those apps still send their model, judged from the recent writes.
    model_reporting = HealthContract(
        health_id="host.model-reporting.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Model reporting",
        area=AssuranceArea.HOST_INTEGRATIONS,
        provider_id=_MODEL_REPORTING_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(900.0, ("memory.changed",)),
        freshness=FreshnessPolicy.for_cadence(900.0),
        finding_policy=FindingPolicy("host.model-reporting"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health, model_reporting),
        provider_ids=(_PROVIDER_ID, _MODEL_REPORTING_PROVIDER_ID),
        recipe_ids=(),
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
