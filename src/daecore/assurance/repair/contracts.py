"""Pure contracts for governed, durable assurance repair."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from daecore.operations.contract import Authority, AuthorityClaim, Effect

_STABLE_ID = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")


def _stable_id(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not _STABLE_ID.fullmatch(value):
        raise ValueError(f"{field} must be a normalized stable identifier")
    return value


class RepairClassification(str, Enum):
    AUTOMATIC_SAFE = "automatic-safe"
    CONSENT_REQUIRED = "consent-required"
    MANUAL = "manual"


class RepairRecovery(str, Enum):
    RESUME_OR_BLOCK = "resume-or-block"
    ROLLBACK = "rollback"


class StepObservation(str, Enum):
    APPLIED = "applied"
    NOT_APPLIED = "not-applied"
    AMBIGUOUS = "ambiguous"


class VerificationVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class RepairPresentation:
    """Stable operator copy for a registered repair; never generated at runtime."""

    title: str
    summary: str
    steps: tuple[str, ...]
    impact: str
    recovery: str

    def __post_init__(self) -> None:
        values = (self.title, self.summary, self.impact, self.recovery, *self.steps)
        if not self.steps or any(
            not isinstance(value, str)
            or not value.strip()
            or value != value.strip()
            or "\n" in value
            for value in values
        ):
            raise ValueError("repair presentation requires concise non-empty lines")


@dataclass(frozen=True, slots=True)
class VerificationResult:
    verdict: VerificationVerdict
    evidence_digest: str
    reason_code: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.evidence_digest):
            raise ValueError("verification evidence must be a lowercase SHA-256 digest")
        _stable_id(self.reason_code, field="verification reason_code")


@dataclass(frozen=True, slots=True)
class FindingPredicate:
    """The exact sealed finding states allowed to request one recipe."""

    health_id: str
    issue_namespace: str
    reason_codes: frozenset[str]

    def __post_init__(self) -> None:
        _stable_id(self.health_id, field="predicate health_id")
        _stable_id(self.issue_namespace, field="predicate issue_namespace")
        if not self.reason_codes:
            raise ValueError("repair predicate requires at least one reason code")
        for reason in self.reason_codes:
            _stable_id(reason, field="predicate reason_code")

    def matches(
        self,
        *,
        issue_key: str,
        health_id: str,
        reason_code: str | None,
        scope_ref: str,
    ) -> bool:
        return (
            issue_key == f"{self.issue_namespace}:{scope_ref}"
            and health_id == self.health_id
            and reason_code in self.reason_codes
        )


@dataclass(frozen=True, slots=True)
class RepairSafety:
    """Structural facts used by the automatic-safe classifier.

    The classifier consumes declarations, never prose or a model judgment.
    A false or omitted positive invariant therefore fails closed.
    """

    package_owned: bool
    deterministic: bool
    local_only: bool
    bounded: bool
    max_duration_seconds: float | None
    max_disk_mb: int | None
    crash_safe: bool
    independent_verification: bool
    leaves_non_green: bool
    bounded_pointer_swap: bool = False
    deletes_content: bool = False
    changes_consent: bool = False
    changes_permissions: bool = False
    changes_keys: bool = False
    changes_authentication: bool = False
    changes_policy: bool = False
    network_access: bool = False
    paid_action: bool = False
    unbounded_rebuild: bool = False
    process_termination: bool = False
    arbitrary_command: bool = False

    def __post_init__(self) -> None:
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0:
            raise ValueError("repair duration cap must be positive")
        if self.max_disk_mb is not None and self.max_disk_mb < 0:
            raise ValueError("repair disk cap cannot be negative")

    @classmethod
    def automatic_pointer_swap(cls) -> RepairSafety:
        return cls(
            package_owned=True,
            deterministic=True,
            local_only=True,
            bounded=True,
            max_duration_seconds=5.0,
            max_disk_mb=1,
            crash_safe=True,
            independent_verification=True,
            leaves_non_green=True,
            bounded_pointer_swap=True,
        )


@dataclass(frozen=True, slots=True)
class RepairStep:
    step_id: str
    adapter_id: str
    authorities: tuple[AuthorityClaim, ...]
    commit_boundary: bool
    replay_guarded: bool
    rollback_supported: bool = False

    def __post_init__(self) -> None:
        _stable_id(self.step_id, field="repair step_id")
        _stable_id(self.adapter_id, field="repair step adapter_id")
        if not self.authorities:
            raise ValueError("a mutating repair step requires authority")
        if len(set(self.authorities)) != len(self.authorities):
            raise ValueError("repair step contains duplicate authority claims")
        if not self.commit_boundary:
            raise ValueError("every externally visible repair step needs a commit boundary")


@dataclass(frozen=True, slots=True)
class RepairRecipe:
    recipe_id: str
    owner: str
    predicate: FindingPredicate
    operation_type: str
    authorities: tuple[AuthorityClaim, ...]
    classification: RepairClassification
    safety: RepairSafety
    precondition_adapter_id: str
    steps: tuple[RepairStep, ...]
    recovery: RepairRecovery
    recovery_owner: str
    max_attempts: int
    verifier_id: str
    presentation: RepairPresentation

    def __post_init__(self) -> None:
        _stable_id(self.recipe_id, field="repair recipe_id")
        _stable_id(self.precondition_adapter_id, field="precondition adapter_id")
        _stable_id(self.verifier_id, field="repair verifier_id")
        if not isinstance(self.presentation, RepairPresentation):
            raise TypeError("repair presentation must be a RepairPresentation")
        if not self.owner.strip():
            raise ValueError("repair owner must be non-empty")
        if not self.operation_type.startswith("daecore.repair."):
            raise ValueError("repair operation_type must use the repair namespace")
        if not self.authorities or len(set(self.authorities)) != len(self.authorities):
            raise ValueError("repair authorities must be non-empty and unique")
        if not self.steps:
            raise ValueError("an executable repair requires at least one bounded step")
        step_ids = tuple(step.step_id for step in self.steps)
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("repair recipe contains duplicate step ids")
        if not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool):
            raise TypeError("repair max_attempts must be an integer")
        if not 1 <= self.max_attempts <= 10:
            raise ValueError("repair max_attempts must be finite and between 1 and 10")
        if not self.recovery_owner.strip():
            raise ValueError("repair recovery_owner must be non-empty")
        if self.recovery is RepairRecovery.ROLLBACK and any(
            not step.rollback_supported for step in self.steps
        ):
            raise ValueError("rollback recipes require rollback support on every step")
        for step in self.steps:
            for claim in step.authorities:
                if not any(
                    recipe_claim.covers(claim.authority, claim.effect)
                    for recipe_claim in self.authorities
                ):
                    raise ValueError(
                        f"step {step.step_id!r} exceeds the recipe authority"
                    )


class UnsafeAutomaticRecipeError(ValueError):
    """An automatic recipe failed the closed structural policy."""


_FORBIDDEN_AUTOMATIC_PROPERTIES = (
    "deletes_content",
    "changes_consent",
    "changes_permissions",
    "changes_keys",
    "changes_authentication",
    "changes_policy",
    "network_access",
    "paid_action",
    "unbounded_rebuild",
    "process_termination",
    "arbitrary_command",
)


def validate_automatic_safe(recipe: RepairRecipe, descriptor) -> None:
    """Reject any automatic recipe not proven local, bounded, and reversible."""
    if recipe.classification is not RepairClassification.AUTOMATIC_SAFE:
        return
    safety = recipe.safety
    violations: list[str] = []
    required = {
        "package_owned": safety.package_owned,
        "deterministic": safety.deterministic,
        "local_only": safety.local_only,
        "bounded": safety.bounded,
        "crash_safe": safety.crash_safe,
        "independent_verification": safety.independent_verification,
        "leaves_non_green": safety.leaves_non_green,
    }
    violations.extend(name for name, present in required.items() if not present)
    if safety.max_duration_seconds is None or safety.max_disk_mb is None:
        violations.append("resource_cap")
    violations.extend(
        name for name in _FORBIDDEN_AUTOMATIC_PROPERTIES if getattr(safety, name)
    )
    if descriptor is None or descriptor.authorities != recipe.authorities:
        violations.append("descriptor_authority_mismatch")
    if any(not step.replay_guarded for step in recipe.steps):
        violations.append("unguarded_replay")

    for claim in recipe.authorities:
        if claim.authority is Authority.CANONICAL_STORE:
            if claim.effect is not Effect.MUTATE:
                violations.append("ledger_authority")
            continue
        if claim.authority is Authority.CONTROL_PLANE and claim.effect is Effect.MUTATE:
            continue
        if (
            claim.authority is Authority.RUNTIME
            and claim.effect is Effect.REPLACE
            and safety.bounded_pointer_swap
        ):
            continue
        violations.append(f"authority_{claim.authority.value}_{claim.effect.value}")

    if violations:
        unique = ", ".join(sorted(set(violations)))
        raise UnsafeAutomaticRecipeError(
            f"automatic-safe recipe {recipe.recipe_id!r} is not structurally safe: {unique}"
        )


__all__ = [
    "FindingPredicate",
    "RepairClassification",
    "RepairPresentation",
    "RepairRecipe",
    "RepairRecovery",
    "RepairSafety",
    "RepairStep",
    "StepObservation",
    "UnsafeAutomaticRecipeError",
    "VerificationResult",
    "VerificationVerdict",
    "validate_automatic_safe",
]
