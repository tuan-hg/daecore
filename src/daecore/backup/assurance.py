"""Assurance declarations owned by canonical-state recovery."""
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

_CAPABILITY_ID = "recovery.checkpoints"
_PROVIDER_ID = "recovery.checkpoints.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.backup",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=("cli:maintenance recover", "cli:store backup"),
        persisted_authority_refs=(
            "authority:meta:assurance_recovery_state",
            "authority:meta:assurance_recovery_policy",
        ),
    )
    health = HealthContract(
        health_id="recovery.checkpoints.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Canonical-state recovery",
        area=AssuranceArea.RECOVERY,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(21_600.0, ("canonical.changed",), durable_catch_up=True),
        freshness=FreshnessPolicy(2_592_000.0, 604_800.0, 21_600.0),
        finding_policy=FindingPolicy("recovery.checkpoints"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health,),
        provider_ids=(_PROVIDER_ID,),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="recovery.checkpoints",
                capability_id=_CAPABILITY_ID,
                title="Canonical recovery",
                purpose="Create and use governed checkpoints for canonical-state recovery.",
                use_when="the operator explicitly needs a backup or recovery from damaged canonical state.",
                avoid_when="the task is ordinary history lookup, correction, or runtime rollback.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
