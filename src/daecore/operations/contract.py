"""Pure contracts for Daecore's internal operation control plane."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Any


class Initiator(str, Enum):
    CLI = "cli"
    MCP = "mcp"
    HTTP = "http"
    SCHEDULER = "scheduler"
    WATCHER = "watcher"
    CONVERGENCE = "convergence"
    RECOVERY = "recovery"
    INTERNAL = "internal"


class Authority(str, Enum):
    CONTROL_PLANE = "control_plane"
    CANONICAL_STORE = "canonical_store"
    INDEX_GENERATION = "index_generation"
    RECOVERY_ARTIFACT = "recovery_artifact"
    CONFIGURATION = "configuration"
    RUNTIME = "runtime"
    KEY_MATERIAL = "key_material"
    HOST_INTEGRATION = "host_integration"
    # Binding a listener or transmitting canonical content over the network.
    # No live operation observes the network without also using it, so the
    # only claimed effect today is `mutate`.
    NETWORK = "network"


class Effect(str, Enum):
    OBSERVE = "observe"
    MUTATE = "mutate"
    REPLACE = "replace"
    DESTROY = "destroy"


_EFFECT_STRENGTH = {
    Effect.OBSERVE: 0,
    Effect.MUTATE: 1,
    Effect.REPLACE: 2,
    Effect.DESTROY: 3,
}


class Posture(str, Enum):
    LIVE = "live"
    RESTRICTED_READ = "restricted-read"
    OFFLINE = "offline"


class Idempotency(str, Enum):
    READ_ONLY = "read-only"
    IDEMPOTENT = "idempotent"
    KEYED = "keyed-idempotent"
    NON_REPLAYABLE = "non-replayable"


class RecoveryKind(str, Enum):
    NONE = "none"
    RETRY_FROM_START = "retry-from-start"
    CHECKPOINT_RESUME = "checkpoint-resume"
    JOURNAL_LED = "journal-led"


@dataclass(frozen=True, order=True)
class AuthorityClaim:
    authority: Authority
    effect: Effect

    def covers(self, authority: Authority, effect: Effect) -> bool:
        return (
            self.authority is authority
            and _EFFECT_STRENGTH[self.effect] >= _EFFECT_STRENGTH[effect]
        )

    def as_dict(self) -> dict[str, str]:
        return {"authority": self.authority.value, "effect": self.effect.value}


@dataclass(frozen=True)
class ResourceClaim:
    profile: str = "light"
    cpu_threads: int | None = None
    peak_rss_mb: int | None = None
    accelerator_mb: int | None = None
    disk_mb: int | None = None
    io_class: str = "light"

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "cpu_threads": self.cpu_threads,
            "peak_rss_mb": self.peak_rss_mb,
            "accelerator_mb": self.accelerator_mb,
            "disk_mb": self.disk_mb,
            "io_class": self.io_class,
        }


@dataclass(frozen=True)
class OperationDescriptor:
    operation_type: str
    initiators: frozenset[Initiator]
    authorities: tuple[AuthorityClaim, ...]
    minimum_posture: Posture
    resource_claim: ResourceClaim
    lock_plan: tuple[str, ...]
    deadline_sec: float | None
    cancellation: str
    idempotency: Idempotency
    recovery_contract: RecoveryKind
    recovery_owner: str | None
    privacy_class: str = "identity-only"
    safe_during_maintenance: bool = False
    schema_version: int = 1
    # Mutates only the serving daemon's in-memory state, such as its attached
    # sessions, so Doctor's pause of installation writes does not hold it back.
    daemon_memory_only: bool = False

    def __post_init__(self) -> None:
        normalized = self.operation_type.strip()
        if normalized != self.operation_type or not normalized:
            raise ValueError("operation_type must be non-empty and normalized")
        if not self.initiators:
            raise ValueError("operation descriptor requires at least one initiator")
        if len(set(self.authorities)) != len(self.authorities):
            raise ValueError("operation descriptor contains duplicate authority claims")
        if self.deadline_sec is not None and self.deadline_sec <= 0:
            raise ValueError("operation deadline must be positive")
        if self.recovery_contract is RecoveryKind.JOURNAL_LED and not self.recovery_owner:
            raise ValueError("journal-led recovery requires an owning adapter")
        if self.minimum_posture is Posture.OFFLINE and self.safe_during_maintenance:
            raise ValueError("offline operations cannot be maintenance-safe control reads")
        if self.daemon_memory_only and any(claim.authority is not Authority.CONTROL_PLANE
                                           for claim in self.authorities):
            raise ValueError("daemon-memory-only operations claim nothing outside the control plane")

    def permits(self, authority: Authority, effect: Effect) -> bool:
        return any(claim.covers(authority, effect) for claim in self.authorities)

    def as_dict(self) -> dict[str, Any]:
        value = {
            "schema_version": self.schema_version,
            "operation_type": self.operation_type,
            "initiators": sorted(item.value for item in self.initiators),
            "authorities": [
                item.as_dict()
                for item in sorted(
                    self.authorities,
                    key=lambda claim: (claim.authority.value, claim.effect.value),
                )
            ],
            "minimum_posture": self.minimum_posture.value,
            "resource_claim": self.resource_claim.as_dict(),
            "lock_plan": list(self.lock_plan),
            "deadline_sec": self.deadline_sec,
            "cancellation": self.cancellation,
            "idempotency": self.idempotency.value,
            "recovery_contract": self.recovery_contract.value,
            "recovery_owner": self.recovery_owner,
            "privacy_class": self.privacy_class,
            "safe_during_maintenance": self.safe_during_maintenance,
        }
        if self.daemon_memory_only:
            # Present only when set, so every other descriptor keeps the hash
            # that in-flight maintenance manifests are bound to.
            value["daemon_memory_only"] = True
        return value

    @cached_property
    def descriptor_hash(self) -> str:
        # Descriptors are frozen, so the hash is computed once per instance;
        # authority checks read it on every guarded call.
        encoded = json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class OperationPolicyBinding:
    """Serializable package-policy identity; never an authority capability."""

    operation_type: str
    descriptor_schema_version: int
    descriptor_hash: str
    registry_generation: str
    effective_posture: Posture
    resource_profile: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation_type": self.operation_type,
            "descriptor_schema_version": self.descriptor_schema_version,
            "descriptor_hash": self.descriptor_hash,
            "registry_generation": self.registry_generation,
            "effective_posture": self.effective_posture.value,
            "resource_profile": self.resource_profile,
        }


__all__ = [
    "Authority",
    "AuthorityClaim",
    "Effect",
    "Idempotency",
    "Initiator",
    "OperationDescriptor",
    "OperationPolicyBinding",
    "Posture",
    "RecoveryKind",
    "ResourceClaim",
]
