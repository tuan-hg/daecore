"""Assurance declarations owned by model inference and acceleration."""
from __future__ import annotations

from daecore.assurance.catalog import SurfaceOwnership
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
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.storage.model_policy import ALLOWED_EMBEDDER_MODELS, ALLOWED_RERANKER_MODELS

_MODELS_ID = "models.inference"
_ACCELERATION_ID = "models.acceleration"
_MODEL_PROVIDER = "models.inference.provider"
_ACCELERATION_PROVIDER = "models.acceleration.provider"


def _health(
    capability: CapabilityContract,
    *,
    health_id: str,
    provider_id: str,
    repair_recipe_ids: tuple[str, ...],
) -> HealthContract:
    return HealthContract(
        health_id=health_id,
        capability_id=capability.capability_id,
        owner=capability.owner,
        public_name=(
            "Model inference"
            if health_id == "models.inference.health"
            else "Hardware acceleration"
        ),
        area=AssuranceArea.MODELS_ACCELERATION,
        provider_id=provider_id,
        # Model/provider inspection can import runtimes or touch artifact
        # inventories. Ordinary Doctor reads its bounded materialized result;
        # the monitor and Deep own fresh execution.
        standard_evidence=StandardEvidencePolicy.PERSISTED,
        deep_requirement=DeepRequirement.REQUIRED,
        monitor_policy=MonitorPolicy(300.0, ("runtime.changed",)),
        freshness=FreshnessPolicy(600.0, 300.0, 120.0),
        finding_policy=FindingPolicy(capability.capability_id),
        repair_recipe_ids=repair_recipe_ids,
        privacy_class=EvidencePrivacyClass.IDENTITY_ONLY,
    )


def assurance_declarations() -> FeatureDeclarations:
    models = CapabilityContract(
        capability_id=_MODELS_ID,
        owner="daecore.inference",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id=_MODEL_PROVIDER,
        entrypoint_refs=("cli:models prepare", "cli:models status"),
        persisted_authority_refs=(),
    )
    acceleration = CapabilityContract(
        capability_id=_ACCELERATION_ID,
        owner="daecore.inference",
        declaration_version=1,
        applicability=ApplicabilityPolicy.OPTIONAL_EXPLICIT,
        allowed_disabled_reasons=frozenset({"hardware_unavailable", "operator_disabled"}),
        activation_probe_id=_ACCELERATION_PROVIDER,
        entrypoint_refs=(),
        persisted_authority_refs=(),
    )
    model_ids = set(EMBED_MODEL_SPECS) | set(ALLOWED_EMBEDDER_MODELS) | set(ALLOWED_RERANKER_MODELS)
    return FeatureDeclarations(
        capabilities=(models, acceleration),
        health_contracts=(
            _health(
                models,
                health_id="models.inference.health",
                provider_id=_MODEL_PROVIDER,
                repair_recipe_ids=("models.prepare",),
            ),
            _health(
                acceleration,
                health_id="models.acceleration.health",
                provider_id=_ACCELERATION_PROVIDER,
                repair_recipe_ids=("models.accelerator.promote",),
            ),
        ),
        provider_ids=(_MODEL_PROVIDER, _ACCELERATION_PROVIDER),
        recipe_ids=(
            "models.prepare",
            "models.accelerator.promote",
        ),
        surface_ownership=tuple(
            SurfaceOwnership(f"model:{model_id}", _MODELS_ID)
            for model_id in sorted(model_ids)
        ),
        agent_capabilities=(
            AgentCapabilityDeclaration(
                family_id="models.inference",
                capability_id=_MODELS_ID,
                title="Local inference models",
                purpose="Inspect or prepare the installed model bundles used by retrieval.",
                use_when="model readiness or integrity prevents recall, or an explicit model preparation is required.",
                avoid_when="models are already ready and the task does not concern inference diagnostics.",
            ),
            AgentCapabilityDeclaration(
                family_id="models.acceleration",
                capability_id=_ACCELERATION_ID,
                title="Hardware acceleration",
                purpose="Report whether optional local-model acceleration is applicable and healthy.",
                use_when="performance diagnosis requires knowing the active inference provider or acceleration posture.",
                avoid_when="the task does not depend on model performance or provider selection.",
            ),
        ),
    )


__all__ = ["assurance_declarations"]
