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
# The checks beside the installed program's: each public name, and how often
# the background service runs it.
_CHECKS = (
    ("runtime.folder", "Daecore folder", 900.0),
    ("runtime.settings", "Settings file", 300.0),
)


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.config",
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
    def check(stem: str, public_name: str, cadence: float, recipes: tuple[str, ...] = (),
              *, recheck_on_start: bool = False) -> HealthContract:
        return HealthContract(
            health_id=f"{stem}.health",
            capability_id=_CAPABILITY_ID,
            owner=capability.owner,
            public_name=public_name,
            area=AssuranceArea.RUNTIME_CONFIGURATION,
            provider_id=f"{stem}.provider",
            standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
            doctor_requirement=DoctorRequirement.REQUIRED,
            monitor_policy=MonitorPolicy(cadence, recheck_on_start=recheck_on_start),
            freshness=FreshnessPolicy.for_cadence(cadence),
            finding_policy=FindingPolicy(stem),
            repair_recipe_ids=recipes,
            privacy_class=EvidencePrivacyClass.CONTENT_FREE,
        )

    # The installed program keeps the configuration id and the pointer repair bound to it. An
    # update replaces the program while the service is stopped, so the next start checks it.
    checks = (check("runtime.configuration", "Installed program", 300.0, ("runtime.current-pointer.repair",),
                    recheck_on_start=True),
              *(check(*entry) for entry in _CHECKS))
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=checks,
        provider_ids=tuple(health.provider_id for health in checks),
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
