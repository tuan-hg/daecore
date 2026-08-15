"""Closed repair recipe registry and package-owned execution adapters."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from daecore.assurance.events import validate_opaque_ref, validate_scope_ref
from daecore.assurance.repair.contracts import (
    RepairRecipe,
    StepObservation,
    VerificationResult,
    validate_automatic_safe,
)
from daecore.operations.contract import Idempotency, Initiator, RecoveryKind


@dataclass(frozen=True, slots=True)
class RepairInvocation:
    work_id: str
    recipe_id: str
    issue_key: str
    occurrence_id: str
    scope_ref: str
    attempt: int

    def __post_init__(self) -> None:
        validate_opaque_ref(self.work_id, field="work_id")
        validate_opaque_ref(self.recipe_id, field="recipe_id")
        validate_opaque_ref(self.issue_key, field="issue_key")
        validate_opaque_ref(self.occurrence_id, field="occurrence_id")
        validate_scope_ref(self.scope_ref)
        if self.attempt < 1:
            raise ValueError("repair invocation attempt must be positive")


@dataclass(frozen=True, slots=True)
class PreconditionAdapter:
    adapter_id: str
    fingerprint: Callable[[RepairInvocation], str]


@dataclass(frozen=True, slots=True)
class StepAdapter:
    adapter_id: str
    probe: Callable[[RepairInvocation], StepObservation]
    apply: Callable[[RepairInvocation], None]
    rollback: Callable[[RepairInvocation], None] | None = None


@dataclass(frozen=True, slots=True)
class VerifierAdapter:
    verifier_id: str
    verify: Callable[[RepairInvocation], VerificationResult]


@dataclass(frozen=True, slots=True)
class RepairBinding:
    recipe: RepairRecipe
    precondition: PreconditionAdapter
    steps: Mapping[str, StepAdapter]
    verifier: VerifierAdapter


class RepairRegistry:
    """Immutable recipes plus their exact local adapters.

    Durable state stores only ids. Rehydration can therefore select package
    code from this registry, never code, commands, or paths from the ledger.
    """

    def __init__(
        self,
        bindings: Iterable[RepairBinding] = (),
        *,
        descriptor_resolver=None,
    ) -> None:
        if descriptor_resolver is None:
            from daecore.operations.registry import descriptor_for

            descriptor_resolver = descriptor_for
        registered: dict[str, RepairBinding] = {}
        for binding in bindings:
            recipe = binding.recipe
            if recipe.recipe_id in registered:
                raise ValueError(f"repair recipe {recipe.recipe_id!r} is already registered")
            descriptor = descriptor_resolver(recipe.operation_type)
            self._validate_binding(binding, descriptor)
            registered[recipe.recipe_id] = RepairBinding(
                recipe=recipe,
                precondition=binding.precondition,
                steps=MappingProxyType(dict(binding.steps)),
                verifier=binding.verifier,
            )
        self._bindings = MappingProxyType(registered)

    @staticmethod
    def _validate_binding(binding: RepairBinding, descriptor) -> None:
        from daecore.operations.registry import REPAIR_OPERATION_TYPES

        recipe = binding.recipe
        expected_operation = REPAIR_OPERATION_TYPES.get(recipe.recipe_id)
        if expected_operation != recipe.operation_type:
            raise ValueError(
                f"repair {recipe.recipe_id!r} has no exact registered operation"
            )
        if descriptor is None:
            raise ValueError(f"repair operation is not registered: {recipe.operation_type}")
        if descriptor.authorities != recipe.authorities:
            # Automatic recipes surface the more useful closed-policy error.
            validate_automatic_safe(recipe, descriptor)
            raise ValueError(f"repair {recipe.recipe_id!r} authority differs from its descriptor")
        if descriptor.idempotency is not Idempotency.KEYED:
            raise ValueError("durable repair operations must be keyed-idempotent")
        if descriptor.recovery_contract is not RecoveryKind.CHECKPOINT_RESUME:
            raise ValueError("durable repair operations require checkpoint resume")
        if descriptor.recovery_owner != recipe.recovery_owner:
            raise ValueError("repair recovery owner differs from its operation descriptor")
        if Initiator.INTERNAL not in descriptor.initiators:
            raise ValueError("repair operation must be executable only through internal admission")

        if binding.precondition.adapter_id != recipe.precondition_adapter_id:
            raise ValueError("repair precondition adapter identity does not match the recipe")
        if set(binding.steps) != {step.step_id for step in recipe.steps}:
            raise ValueError("repair step adapters do not exactly match the recipe")
        for step in recipe.steps:
            adapter = binding.steps[step.step_id]
            if adapter.adapter_id != step.adapter_id:
                raise ValueError(f"repair step adapter mismatch: {step.step_id}")
            if (adapter.rollback is not None) != step.rollback_supported:
                raise ValueError(f"repair rollback adapter mismatch: {step.step_id}")
        if binding.verifier.verifier_id != recipe.verifier_id:
            raise ValueError("repair verifier identity does not match the recipe")
        adapter_ids = {
            recipe.precondition_adapter_id,
            *(step.adapter_id for step in recipe.steps),
        }
        if recipe.verifier_id in adapter_ids:
            raise ValueError("repair verifier must be independent from mutation adapters")
        if any(binding.verifier.verify is adapter.apply for adapter in binding.steps.values()):
            raise ValueError("repair verifier callable cannot be a mutation callable")
        validate_automatic_safe(recipe, descriptor)

    def get(self, recipe_id: str) -> RepairBinding | None:
        return self._bindings.get(recipe_id)

    def require(self, recipe_id: str) -> RepairBinding:
        binding = self.get(recipe_id)
        if binding is None:
            raise KeyError(recipe_id)
        return binding

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._bindings))

    def matching(
        self,
        *,
        issue_key: str,
        health_id: str,
        reason_code: str | None,
        scope_ref: str,
    ) -> tuple[RepairBinding, ...]:
        """Return recipes whose closed predicates match one sealed finding."""
        return tuple(
            binding
            for _recipe_id, binding in sorted(self._bindings.items())
            if binding.recipe.predicate.matches(
                issue_key=issue_key,
                health_id=health_id,
                reason_code=reason_code,
                scope_ref=scope_ref,
            )
        )

    @property
    def digest(self) -> str:
        from daecore.operations.registry import descriptor_for

        material = [
            {
                "recipe_id": recipe_id,
                "operation_type": binding.recipe.operation_type,
                "descriptor_hash": descriptor_for(
                    binding.recipe.operation_type
                ).descriptor_hash,
                "steps": [step.step_id for step in binding.recipe.steps],
                "verifier_id": binding.recipe.verifier_id,
            }
            for recipe_id, binding in sorted(self._bindings.items())
        ]
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


__all__ = [
    "PreconditionAdapter",
    "RepairBinding",
    "RepairInvocation",
    "RepairRegistry",
    "StepAdapter",
    "VerifierAdapter",
]
