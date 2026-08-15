"""Feature-owned declaration bundles used only during catalog assembly."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.assurance.catalog import CatalogExclusion, SurfaceOwnership
from daecore.assurance.contracts import CapabilityContract, HealthContract


@dataclass(frozen=True, slots=True)
class FeatureDeclarations:
    """One feature package's contribution to the neutral assurance catalog.

    The linked capability and health contracts remain independent records.  The
    bundle only gives the assembler one deterministic discovery unit.
    """

    capabilities: tuple[CapabilityContract, ...]
    health_contracts: tuple[HealthContract, ...]
    provider_ids: tuple[str, ...]
    recipe_ids: tuple[str, ...] = ()
    surface_ownership: tuple[SurfaceOwnership, ...] = ()
    exclusions: tuple[CatalogExclusion, ...] = ()


__all__ = ["FeatureDeclarations"]
