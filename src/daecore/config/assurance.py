"""Assurance declarations owned by runtime configuration."""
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
            "cli:update",
            "job:workspace-availability",
            "job:classifier-installation",
            "mcp:health",
        ),
        persisted_authority_refs=(),
    )
    health = HealthContract(
        health_id="runtime.configuration.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Installation and settings",
        area=AssuranceArea.RUNTIME_CONFIGURATION,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        doctor_requirement=DoctorRequirement.REQUIRED,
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
                title="Runtime health",
                purpose=(
                    "Read whether memory, the source index and models can serve, and why not; "
                    "changing the runtime stays with the operator."
                ),
                use_when="retrieval is unexpectedly empty, slow or refused, or a write's outcome is unconfirmed.",
                avoid_when="nothing failed or looks wrong; health is not a routine check or a prerequisite for recall.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
