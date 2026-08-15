"""Deterministic assurance catalog assembly and completeness validation."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from daecore.assurance.contracts import AssuranceArea, CapabilityContract, HealthContract


class CatalogValidationError(ValueError):
    """A declaration set is internally inconsistent."""


class CatalogCoverageError(CatalogValidationError):
    """The catalog and a live runtime census do not reconcile."""


class ExclusionReason(str, Enum):
    IMPLEMENTATION_DETAIL = "implementation_detail"
    NON_HEALTH_SURFACE = "non_health_surface"
    MIGRATION_ONLY = "migration_only"


@dataclass(frozen=True, slots=True)
class SurfaceOwnership:
    ref: str
    capability_id: str

    def __post_init__(self) -> None:
        if not self.ref.strip() or not self.capability_id.strip():
            raise ValueError("surface ownership requires non-empty references")


@dataclass(frozen=True, slots=True)
class CatalogExclusion:
    ref: str
    owner: str
    reason: ExclusionReason
    covered_by_capability_id: str | None = None

    def __post_init__(self) -> None:
        if not self.ref.strip() or not self.owner.strip():
            raise ValueError("catalog exclusion requires a reference and owner")
        if self.reason is ExclusionReason.IMPLEMENTATION_DETAIL and not self.covered_by_capability_id:
            raise ValueError("implementation-detail exclusion requires a parent capability")


@dataclass(frozen=True, slots=True)
class CensusComparison:
    missing: tuple[str, ...]
    dangling: tuple[str, ...]


def _jsonable(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    return value


class AssuranceCatalog:
    """Validated immutable projection of feature-owned declarations."""

    schema_version = 1

    def __init__(
        self,
        *,
        capabilities: Mapping[str, CapabilityContract],
        health_contracts: Mapping[str, HealthContract],
        provider_ids: tuple[str, ...],
        recipe_ids: tuple[str, ...],
        surface_ownership: tuple[SurfaceOwnership, ...],
        exclusions: tuple[CatalogExclusion, ...],
        digest: str,
    ) -> None:
        self.capabilities = MappingProxyType(dict(capabilities))
        self.health_contracts = MappingProxyType(dict(health_contracts))
        self.provider_ids = provider_ids
        self.recipe_ids = recipe_ids
        self.surface_ownership = surface_ownership
        self.exclusions = exclusions
        self.digest = digest

    @property
    def public_areas(self) -> tuple[AssuranceArea, ...]:
        return tuple(AssuranceArea)

    @property
    def ordered_health_contracts(self) -> tuple[HealthContract, ...]:
        """Return the one display/execution order shared by all consumers."""
        area_order = {
            area: index
            for index, area in enumerate(self.public_areas)
        }
        return tuple(
            sorted(
                self.health_contracts.values(),
                key=lambda health: (
                    area_order[health.area],
                    health.health_id,
                ),
            )
        )

    @classmethod
    def build(
        cls,
        *,
        capabilities: Iterable[CapabilityContract],
        health_contracts: Iterable[HealthContract],
        provider_ids: Iterable[str],
        recipe_ids: Iterable[str],
        surface_ownership: Iterable[SurfaceOwnership] = (),
        exclusions: Iterable[CatalogExclusion] = (),
    ) -> AssuranceCatalog:
        errors: list[str] = []

        def keyed(items, key_name: str):
            result = {}
            for item in items:
                key = getattr(item, key_name)
                if key in result:
                    errors.append(f"duplicate {key_name}: {key}")
                else:
                    result[key] = item
            return dict(sorted(result.items()))

        capability_map = keyed(tuple(capabilities), "capability_id")
        health_map = keyed(tuple(health_contracts), "health_id")
        providers = tuple(sorted(provider_ids))
        recipes = tuple(sorted(recipe_ids))
        if len(providers) != len(set(providers)):
            errors.append("duplicate provider id")
        if len(recipes) != len(set(recipes)):
            errors.append("duplicate recipe id")

        health_by_capability: dict[str, list[HealthContract]] = {}
        for health in health_map.values():
            capability = capability_map.get(health.capability_id)
            if capability is None:
                errors.append(
                    f"health {health.health_id} links unknown capability {health.capability_id}"
                )
            else:
                health_by_capability.setdefault(health.capability_id, []).append(health)
                if health.owner != capability.owner:
                    errors.append(
                        f"health {health.health_id} owner differs from capability owner"
                    )
            if health.provider_id not in providers:
                errors.append(
                    f"health {health.health_id} links unknown provider {health.provider_id}"
                )
            for recipe_id in health.repair_recipe_ids:
                if recipe_id not in recipes:
                    errors.append(
                        f"health {health.health_id} links unknown repair recipe {recipe_id}"
                    )
        for capability_id in capability_map:
            if not health_by_capability.get(capability_id):
                errors.append(f"capability {capability_id} has no health contract")

        declared_refs: dict[str, str] = {}
        for capability in capability_map.values():
            if capability.activation_probe_id not in providers:
                errors.append(
                    f"capability {capability.capability_id} links unknown activation "
                    f"provider {capability.activation_probe_id}"
                )
            for ref in (*capability.entrypoint_refs, *capability.persisted_authority_refs):
                prior = declared_refs.get(ref)
                if prior is not None:
                    errors.append(
                        f"surface {ref} is declared more than once: "
                        f"{prior}, {capability.capability_id}"
                    )
                else:
                    declared_refs[ref] = capability.capability_id

        ownership = tuple(sorted(surface_ownership, key=lambda item: item.ref))
        exclusions_tuple = tuple(sorted(exclusions, key=lambda item: item.ref))
        seen_refs: dict[str, str] = dict(declared_refs)
        for item in ownership:
            if item.capability_id not in capability_map:
                errors.append(
                    f"surface {item.ref} links unknown capability {item.capability_id}"
                )
            prior = seen_refs.get(item.ref)
            if prior is not None:
                errors.append(
                    f"surface {item.ref} is declared more than once "
                    f"({prior}, {item.capability_id})"
                )
            else:
                seen_refs[item.ref] = item.capability_id
        for item in exclusions_tuple:
            if item.covered_by_capability_id and item.covered_by_capability_id not in capability_map:
                errors.append(
                    f"exclusion {item.ref} links unknown capability {item.covered_by_capability_id}"
                )
            if item.ref in seen_refs:
                errors.append(f"surface {item.ref} is both owned and excluded")
            else:
                seen_refs[item.ref] = f"excluded:{item.reason.value}"

        if errors:
            raise CatalogValidationError("; ".join(sorted(errors)))

        payload = {
            "schema_version": cls.schema_version,
            "capabilities": [_jsonable(item) for item in capability_map.values()],
            "health_contracts": [_jsonable(item) for item in health_map.values()],
            "provider_ids": list(providers),
            "recipe_ids": list(recipes),
            "surface_ownership": [_jsonable(item) for item in ownership],
            "exclusions": [_jsonable(item) for item in exclusions_tuple],
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return cls(
            capabilities=capability_map,
            health_contracts=health_map,
            provider_ids=providers,
            recipe_ids=recipes,
            surface_ownership=ownership,
            exclusions=exclusions_tuple,
            digest=digest,
        )

    def _declared_refs(self) -> set[str]:
        refs = {item.ref for item in self.surface_ownership}
        refs.update(item.ref for item in self.exclusions)
        for capability in self.capabilities.values():
            refs.update(capability.entrypoint_refs)
            refs.update(capability.persisted_authority_refs)
        refs.update(f"provider:{item}" for item in self.provider_ids)
        refs.update(f"recipe:{item}" for item in self.recipe_ids)
        return refs

    def compare_census(self, census) -> CensusComparison:
        actual = {item.ref for item in census.items}
        declared = self._declared_refs()
        return CensusComparison(
            missing=tuple(sorted(actual - declared)),
            dangling=tuple(sorted(declared - actual)),
        )

    def require_census(self, census) -> CensusComparison:
        report = self.compare_census(census)
        if report.missing or report.dangling:
            bits = []
            if report.missing:
                bits.append(f"missing: {', '.join(report.missing)}")
            if report.dangling:
                bits.append(f"dangling: {', '.join(report.dangling)}")
            raise CatalogCoverageError("catalog census mismatch (" + "; ".join(bits) + ")")
        return report


__all__ = [
    "AssuranceCatalog",
    "CatalogCoverageError",
    "CatalogExclusion",
    "CatalogValidationError",
    "CensusComparison",
    "ExclusionReason",
    "SurfaceOwnership",
]
