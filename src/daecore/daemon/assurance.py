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
_MODELS_PROVIDER_ID = "background.models.provider"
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
    health = HealthContract(
        health_id="background.services.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Background service",
        area=AssuranceArea.BACKGROUND_SERVICES,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(30.0, ("daemon.lifecycle",), durable_catch_up=True),
        freshness=FreshnessPolicy(90.0, 60.0, 30.0),
        finding_policy=FindingPolicy("background.services"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )
    running_models = HealthContract(
        health_id="background.models.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Running models",
        # The running service's own models, shown beside the checks that test them fresh.
        area=AssuranceArea.MODELS_ACCELERATION,
        provider_id=_MODELS_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(30.0, ("daemon.lifecycle",), durable_catch_up=True),
        freshness=FreshnessPolicy(90.0, 60.0, 30.0),
        finding_policy=FindingPolicy("background.models"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )
    mcp_continuity = HealthContract(
        health_id="background.mcp-continuity.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Agent connections",
        area=AssuranceArea.BACKGROUND_SERVICES,
        provider_id=_MCP_CONTINUITY_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(
            30.0,
            (
                "mcp_continuity.detached",
                "mcp_continuity.outage",
                "mcp_continuity.planned",
                "mcp_continuity.recovered",
            ),
            durable_catch_up=True,
        ),
        freshness=FreshnessPolicy(90.0, 60.0, 30.0),
        finding_policy=FindingPolicy("background.mcp-continuity"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health, mcp_continuity, running_models),
        provider_ids=(_MCP_CONTINUITY_PROVIDER_ID, _PROVIDER_ID, _MODELS_PROVIDER_ID),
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


__all__ = ["assurance_declarations"]
