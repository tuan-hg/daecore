"""Feature-owned declaration bundles used only during catalog assembly."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.assurance.catalog import CatalogExclusion, SurfaceOwnership
from daecore.assurance.contracts import (
    AgentCapabilityDeclaration,
    CapabilityContract,
    HealthContract,
)


@dataclass(frozen=True, slots=True)
class FeatureDeclarations:
    """One feature package's contribution to the neutral assurance catalog.

    Capability, agent guidance, and health remain independent linked records.
    The bundle only gives compilers one deterministic feature-owned discovery
    unit.
    """

    capabilities: tuple[CapabilityContract, ...]
    health_contracts: tuple[HealthContract, ...]
    provider_ids: tuple[str, ...]
    recipe_ids: tuple[str, ...] = ()
    surface_ownership: tuple[SurfaceOwnership, ...] = ()
    exclusions: tuple[CatalogExclusion, ...] = ()
    agent_capabilities: tuple[AgentCapabilityDeclaration, ...] = ()


__all__ = ["FeatureDeclarations"]
