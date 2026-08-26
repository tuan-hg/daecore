"""Assurance declarations owned by encrypted storage and key integrity."""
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

_CAPABILITY_ID = "storage.encryption"
_PROVIDER_ID = "storage.encryption.provider"
_INTEGRITY_PROVIDER_ID = "storage.integrity-signals.provider"


def assurance_declarations() -> FeatureDeclarations:
    capability = CapabilityContract(
        capability_id=_CAPABILITY_ID,
        owner="daecore.storage",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_PROVIDER_ID,
        entrypoint_refs=(
            "cli:store export",
            "cli:store forget",
            "cli:store import archive",
            "cli:store import detach",
            "cli:store import list",
            "cli:store prune",
            "cli:store recover",
            "cli:store relocate",
            "cli:store restore",
            "cli:verify anchor",
            "cli:verify chain",
            "cli:verify checkpoint",
            "cli:verify inclusion",
        ),
        persisted_authority_refs=(
            "authority:store:daecore_meta",
            "authority:store:stamp_ledger",
            "authority:meta:daecore_meta",
        ),
    )
    health = HealthContract(
        health_id="storage.encryption.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Encrypted storage",
        area=AssuranceArea.STORAGE_ENCRYPTION,
        provider_id=_PROVIDER_ID,
        standard_evidence=StandardEvidencePolicy.LIVE_BOUNDED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("store.changed", "key.changed")),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy("storage.encryption"),
        repair_recipe_ids=("storage.plaintext-residue.purge",),
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )
    integrity_signals = HealthContract(
        health_id="storage.integrity-signals.health",
        capability_id=_CAPABILITY_ID,
        owner=capability.owner,
        public_name="Storage integrity",
        area=AssuranceArea.STORAGE_ENCRYPTION,
        provider_id=_INTEGRITY_PROVIDER_ID,
        # Page and chain verification grows with canonical stores and is
        # therefore monitor/Deep work, never a standard-Doctor live probe.
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("store.changed", "key.changed")),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy("storage.integrity-signals"),
        repair_recipe_ids=(),
        privacy_class=EvidencePrivacyClass.CONTENT_FREE,
    )
    return FeatureDeclarations(
        capabilities=(capability,),
        health_contracts=(health, integrity_signals),
        provider_ids=(_INTEGRITY_PROVIDER_ID, _PROVIDER_ID),
        recipe_ids=("storage.plaintext-residue.purge",),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="storage.custody",
                capability_id=_CAPABILITY_ID,
                title="Encrypted storage custody",
                purpose="Manage encrypted stores, deletion, transfer, relocation, and integrity proofs.",
                use_when="the operator explicitly requests storage custody, transfer, deletion, or verification work.",
                avoid_when="the task only needs recall, memory correction, or routine workspace use.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
