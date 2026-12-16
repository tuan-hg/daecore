"""Pure, serializable contracts shared by assurance producers and consumers."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

_STABLE_ID = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
_MAX_AGENT_GUIDANCE_CHARS = 280


def _require_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not _STABLE_ID.fullmatch(value):
        raise ValueError(f"{field} must be a normalized stable identifier")


def _require_refs(values: tuple[str, ...], field: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{field} contains duplicate references")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} references must be non-empty strings")


class ApplicabilityPolicy(str, Enum):
    REQUIRED = "required"
    OPTIONAL_EXPLICIT = "optional_explicit"


class AssuranceArea(str, Enum):
    RUNTIME_CONFIGURATION = "Installation & settings"
    MODELS_ACCELERATION = "Models & hardware"
    STORAGE_ENCRYPTION = "Storage & encryption"
    MEMORY_LIFECYCLE = "Memory store"
    INDEX_RETRIEVAL = "Search index"
    BACKGROUND_SERVICES = "Background services"
    MONITORING_REPAIR = "Self-checks"
    HOST_INTEGRATIONS = "Agent apps"
    RECOVERY = "Backups & recovery"


class StandardEvidencePolicy(str, Enum):
    LIVE_BOUNDED = "live_bounded"
    PERSISTED = "persisted"


class DoctorRequirement(str, Enum):
    REQUIRED = "required"


class EvidencePrivacyClass(str, Enum):
    CONTENT_FREE = "content_free"
    IDENTITY_ONLY = "identity_only"


@dataclass(frozen=True, slots=True)
class AgentCapabilityDeclaration:
    """Feature-owned semantics used to compile agent capability guidance."""

    family_id: str
    capability_id: str
    title: str
    purpose: str
    use_when: str
    avoid_when: str

    def __post_init__(self) -> None:
        _require_id(self.family_id, "family_id")
        _require_id(self.capability_id, "capability_id")
        for field in ("title", "purpose", "use_when", "avoid_when"):
            value = getattr(self, field)
            if (
                not isinstance(value, str)
                or value != value.strip()
                or not value
                or "\n" in value
                or len(value) > _MAX_AGENT_GUIDANCE_CHARS
            ):
                raise ValueError(
                    f"{field} must be one non-empty line of at most "
                    f"{_MAX_AGENT_GUIDANCE_CHARS} characters"
                )


@dataclass(frozen=True, slots=True)
class FreshnessPolicy:
    max_age_seconds: float
    grace_seconds: float
    heartbeat_seconds: float

    def __post_init__(self) -> None:
        if self.max_age_seconds <= 0:
            raise ValueError("freshness max_age_seconds must be positive")
        if self.grace_seconds < 0:
            raise ValueError("freshness grace_seconds cannot be negative")
        if self.heartbeat_seconds <= 0:
            raise ValueError("freshness heartbeat_seconds must be positive")
        if self.heartbeat_seconds > self.max_age_seconds:
            raise ValueError("heartbeat interval cannot exceed maximum evidence age")

    @classmethod
    def for_cadence(cls, cadence_seconds: float) -> FreshnessPolicy:
        """How long evidence renewed every ``cadence_seconds`` by the background service stays fresh.

        It stays current for twice the timer, and at least a minute beyond
        it; status then warns for one more timer, at least a minute, before it
        fails. An unchanged result is written again at most every two minutes,
        and every run on a shorter timer, so its age never outgrows the timer.
        """
        return cls(
            max_age_seconds=max(2 * cadence_seconds, cadence_seconds + 60.0),
            grace_seconds=max(cadence_seconds, 60.0),
            heartbeat_seconds=min(cadence_seconds, 120.0),
        )


@dataclass(frozen=True, slots=True)
class MonitorPolicy:
    cadence_seconds: float
    event_names: tuple[str, ...] = ()
    # Run on a newly started service's first pass, whatever the timer says: for a
    # check of something only a restart changes, such as the installed program.
    recheck_on_start: bool = False
    # How soon to run again after any result but a pass, for a check with a slow timer:
    # its next run is also what shows that a problem ended.
    retry_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.cadence_seconds <= 0:
            raise ValueError("monitor cadence_seconds must be positive")
        if self.retry_seconds is not None and not 0 < self.retry_seconds <= self.cadence_seconds:
            raise ValueError("monitor retry_seconds must be positive and no longer than the cadence")
        _require_refs(self.event_names, "monitor event_names")


@dataclass(frozen=True, slots=True)
class FindingPolicy:
    issue_namespace: str
    missing_is_failure: bool = True

    def __post_init__(self) -> None:
        _require_id(self.issue_namespace, "issue_namespace")


@dataclass(frozen=True, slots=True)
class CapabilityContract:
    capability_id: str
    owner: str
    applicability: ApplicabilityPolicy
    allowed_disabled_reasons: frozenset[str]
    activation_probe_id: str
    entrypoint_refs: tuple[str, ...]
    persisted_authority_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id(self.capability_id, "capability_id")
        if not self.owner.strip():
            raise ValueError("capability owner must be non-empty")
        _require_id(self.activation_probe_id, "activation_probe_id")
        _require_refs(self.entrypoint_refs, "entrypoint_refs")
        _require_refs(self.persisted_authority_refs, "persisted_authority_refs")
        if self.applicability is ApplicabilityPolicy.REQUIRED:
            if self.allowed_disabled_reasons:
                raise ValueError("required capability cannot allow a disabled reason")
        elif not self.allowed_disabled_reasons:
            raise ValueError("optional capability requires a closed disabled reason set")
        for reason in self.allowed_disabled_reasons:
            _require_id(reason, "disabled reason")


@dataclass(frozen=True, slots=True)
class HealthContract:
    health_id: str
    capability_id: str
    owner: str
    public_name: str
    area: AssuranceArea
    provider_id: str
    standard_evidence: StandardEvidencePolicy
    doctor_requirement: DoctorRequirement
    monitor_policy: MonitorPolicy | None
    freshness: FreshnessPolicy
    finding_policy: FindingPolicy
    repair_recipe_ids: tuple[str, ...]
    privacy_class: EvidencePrivacyClass

    def __post_init__(self) -> None:
        _require_id(self.health_id, "health_id")
        _require_id(self.capability_id, "capability_id")
        _require_id(self.provider_id, "provider_id")
        if not self.owner.strip():
            raise ValueError("health owner must be non-empty")
        if (
            not isinstance(self.public_name, str)
            or not self.public_name.strip()
            or self.public_name != self.public_name.strip()
            or "\n" in self.public_name
            or len(self.public_name) > 80
        ):
            raise ValueError("health public_name must be one concise line")
        _require_refs(self.repair_recipe_ids, "repair_recipe_ids")
        for recipe_id in self.repair_recipe_ids:
            _require_id(recipe_id, "repair_recipe_id")


__all__ = [
    "AgentCapabilityDeclaration",
    "ApplicabilityPolicy",
    "AssuranceArea",
    "CapabilityContract",
    "DoctorRequirement",
    "EvidencePrivacyClass",
    "FindingPolicy",
    "FreshnessPolicy",
    "HealthContract",
    "MonitorPolicy",
    "StandardEvidencePolicy",
]
