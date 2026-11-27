"""Assurance declarations owned by indexing and retrieval."""
from __future__ import annotations

from dataclasses import replace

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

_CAPABILITY_ID = "index.retrieval"
_PROVIDER_ID = "index.retrieval.provider"
FILE_CHECK = "index.workspace_files"
FOLDER_CHECK = "index.workspace_folders"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.retrieval",
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:add",
            "cli:refresh",
            "cli:sources",
            "cli:search",
            "cli:sync",
            "cli:remove",
            "job:automatic-index-build",
            "job:live-reindex-watcher",
            "job:package-convergence",
            "job:projection-outbox",
            "job:workspace-lifecycle",
            "mcp:browse",
            "mcp:recall",
            "mcp:recent_context",
        ),
        persisted_authority_refs=("authority:store:projection_outbox",),
    )
    health = HealthContract(
        health_id="index.retrieval.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Index integrity",
        area=AssuranceArea.INDEX_RETRIEVAL,
        provider_id=_PROVIDER_ID,
        # Doctor compares bounded pointer identity with recorded evidence.
        # A replaced generation awaits a prioritized monitor observation;
        # Doctor itself never runs the retrieval inspector.
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        doctor_requirement=DoctorRequirement.REQUIRED,
        # A newly published generation is rechecked as soon as the monitor sees it.
        monitor_policy=MonitorPolicy(300.0),
        freshness=FreshnessPolicy.for_cadence(300.0),
        finding_policy=FindingPolicy("index.retrieval"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    checks = (health, *(replace(health, health_id=f"{stem}.health", provider_id=f"{stem}.provider",
                                public_name=name, finding_policy=FindingPolicy(stem))
                        for stem, name in ((FILE_CHECK, "Workspace files"), (FOLDER_CHECK, "Workspace folders"))))
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=checks,
        provider_ids=tuple(check.provider_id for check in checks),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="continuity.recall",
                capability_id=_CAPABILITY_ID,
                title="Continuity recall",
                purpose=(
                    "Retrieve source passages and memory by relevance, exact selection, "
                    "chronology or recent activity. Only approved sources are indexed: the user "
                    "consents to agent-memory sources at installation or later, and a "
                    "disconnected source stays disconnected."
                ),
                use_when=(
                    "a question needs prior decisions, constraints or lessons, "
                    "every exact match, or a topic's history."
                ),
                avoid_when=(
                    "Skip recall when the task is self-contained. Never invent source "
                    "consent or treat a full rebuild as routine catch-up; registering a "
                    "workspace is separate from agent-memory consent and catch-up."
                ),
            ),
        ),
    )


__all__ = ["assurance_declarations"]
