"""Assurance declarations owned by structured event observability."""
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

_CAPABILITY_ID = "observability.events"
_PROVIDER_ID = "observability.event-schema.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.observability",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=("cli:verify events",),
        persisted_authority_refs=(),
    )
    health = HealthContract(
        health_id="observability.event-schema.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Event integrity",
        area=AssuranceArea.MONITORING_REPAIR,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("observability.event-written",)),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy("observability.event-schema"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="event.integrity",
                capability_id=_CAPABILITY_ID,
                title="Event integrity",
                purpose="Verify the structured event evidence emitted by Daecore operations.",
                use_when="an audit or diagnosis depends on whether recorded operational events are structurally valid.",
                avoid_when="the task needs ordinary recall or memory content rather than event verification.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
