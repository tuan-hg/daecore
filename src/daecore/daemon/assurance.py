"""Assurance declarations owned by daemon and background continuity."""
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
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    ATTACH_ROUTE_RELEASE,
    ATTACH_ROUTE_RENEW,
    HEALTH_ROUTE,
    UPDATE_WINDOW_ROUTE,
)

_CAPABILITY_ID = "background.services"
_PROVIDER_ID = "background.services.provider"
# Each check that judges one part of the running service, or its saved state:
# its public name, its area, and how often the background service runs it.
_SERVICE_CHECKS = (
    ("background.models", "Running models", AssuranceArea.MODELS_ACCELERATION, 60.0),
    ("background.privacy", "Folder privacy", AssuranceArea.BACKGROUND_SERVICES, 900.0),
    ("background.live-updates", "Live updates", AssuranceArea.BACKGROUND_SERVICES, 60.0),
    ("background.tasks", "Background tasks", AssuranceArea.BACKGROUND_SERVICES, 300.0),
    ("background.labeling", "Labeling", AssuranceArea.BACKGROUND_SERVICES, 300.0),
    ("background.memory-imports", "Agent memory sync", AssuranceArea.BACKGROUND_SERVICES, 900.0),
    ("background.search-timeouts", "Search timeouts", AssuranceArea.INDEX_RETRIEVAL, 60.0),
)
# The optional classifier's own check. The monitor always observes it; Doctor runs
# it only once the classifier is installed, so no Doctor view reveals the feature.
LABELING_HEALTH_ID = "background.labeling.health"
_MCP_CONTINUITY_PROVIDER_ID = "background.mcp-continuity.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.daemon",
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:restart",
            "cli:serve",
            "cli:status",
            "http:/admin/maintenance/quiesce",
            "http:/admin/maintenance/reopen",
            f"http:{UPDATE_WINDOW_ROUTE}",
            "http:/admin/replace",
            "http:/admin/exit",
            # The authenticated attachment boundary belongs to the same
            # service-continuity capability: leases and the readiness wait
            # are the daemon's demand-lifetime control surface.
            f"http:{ATTACH_ROUTE_ACQUIRE}",
            f"http:{ATTACH_ROUTE_CHALLENGE}",
            f"http:{ATTACH_ROUTE_READY}",
            f"http:{ATTACH_ROUTE_RELEASE}",
            f"http:{ATTACH_ROUTE_RENEW}",
            f"http:{HEALTH_ROUTE}",
            "http:/retrieval",
            "job:artifact-prune",
            "job:daemon-scheduler",
            "job:name-observation",
            "job:mcp-tool-execution",
            "job:release-notice",
        ),
        persisted_authority_refs=("authority:store:runtime_state",),
    )
    def service_check(stem: str, public_name: str, area: AssuranceArea, cadence: float) -> HealthContract:
        return HealthContract(
            health_id=f"{stem}.health",
            capability_id=_CAPABILITY_ID,
            owner=capability.owner,
            public_name=public_name,
            area=area,
            provider_id=f"{stem}.provider",
            standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
            doctor_requirement=DoctorRequirement.REQUIRED,
            monitor_policy=MonitorPolicy(cadence),
            freshness=FreshnessPolicy.for_cadence(cadence),
            finding_policy=FindingPolicy(stem),
            repair_recipe_ids=(),
            privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
        )

    health = service_check("background.services", "Background service", AssuranceArea.BACKGROUND_SERVICES, 30.0)
    checks = tuple(service_check(*check) for check in _SERVICE_CHECKS)
    mcp_continuity = HealthContract(
        health_id="background.mcp-continuity.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Agent connections",
        area=AssuranceArea.BACKGROUND_SERVICES,
        provider_id=_MCP_CONTINUITY_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(30.0),
        freshness=FreshnessPolicy.for_cadence(30.0),
        finding_policy=FindingPolicy("background.mcp-continuity"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health, mcp_continuity, *checks),
        provider_ids=(_MCP_CONTINUITY_PROVIDER_ID, _PROVIDER_ID, *(check.provider_id for check in checks)),
        recipe_ids=(),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="runtime.continuity",
                capability_id=_CAPABILITY_ID,
                title="Service continuity",
                purpose="Observe and recover the local daemon, readiness, maintenance, and tool transport.",
                use_when="the daemon, readiness boundary, maintenance fence, or MCP connection appears unhealthy.",
                avoid_when="ordinary Daecore operations are healthy and no service diagnosis is needed.",
            ),
        ),
    )


__all__ = ["LABELING_HEALTH_ID", "assurance_declarations"]
