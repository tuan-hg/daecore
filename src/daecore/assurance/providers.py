"""Feature-owned assurance provider boundary."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Protocol

from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import (
    AssuranceEventType,
    validate_event_payload,
    validate_opaque_ref,
    validate_scope_ref,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def normalize_counts(
    counts: Mapping[str, int] | None = None,
) -> Mapping[str, int]:
    """Validate and freeze one content-free diagnostic counter set."""
    if counts is None:
        counts = {}
    if not isinstance(counts, Mapping):
        raise TypeError("assurance counters must be a mapping")
    normalized: dict[str, int] = {}
    for key, value in counts.items():
        validate_opaque_ref(key, field="counter key")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("assurance counters must be non-negative integers")
        normalized[key] = value
    return MappingProxyType(dict(sorted(normalized.items())))


def normalize_details(details) -> tuple[str, ...]:
    """Freeze bounded, content-free facts before they reach receipts or a terminal."""
    if not isinstance(details, tuple | list) or len(details) > 20 or any(
        not isinstance(detail, str) or not detail or len(detail) > 512
        or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in detail)
        for detail in details
    ):
        raise ValueError('provider details must be bounded, single-line diagnostic facts')
    return tuple(details)


class ObservationVerdict(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"


class ObservationUnavailable(RuntimeError):
    """A known resource constraint prevented proof; no health verdict exists."""

    def __init__(self, reason_code: str, *, details: tuple[str, ...] = ()):
        validate_opaque_ref(reason_code, field='reason_code')
        self.reason_code = reason_code
        self.details = normalize_details(details)
        super().__init__(reason_code)


@dataclass(frozen=True, slots=True)
class DeferredAssuranceEvent:
    """A provider-observed ledger fact admitted only after proof validation."""

    event_type: AssuranceEventType
    payload: Mapping[str, object]
    correlation_id: str
    scope_ref: str = "global"

    def __post_init__(self) -> None:
        kind = AssuranceEventType(self.event_type)
        clean = validate_event_payload(kind, dict(self.payload))
        correlation = validate_opaque_ref(
            self.correlation_id,
            field="correlation_id",
        )
        scope = validate_scope_ref(self.scope_ref)
        object.__setattr__(self, "event_type", kind)
        object.__setattr__(self, "payload", MappingProxyType(clean))
        object.__setattr__(self, "correlation_id", correlation)
        object.__setattr__(self, "scope_ref", scope)


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """One health observation.

    ``counts`` are health facts: they enter the evidence digest and the
    stored observation, so a change is a new observation. ``measures`` are
    running totals, such as records scanned, that change without any change
    in health. They never enter the evidence digest, the routine stored
    observation or the comparison that decides a new one; Doctor reports
    them, and its sealed campaign records cover them.
    """

    verdict: ObservationVerdict
    evidence_digest: str
    reason_code: str | None = None
    counts: Mapping[str, int] = field(default_factory=dict)
    scope_ref: str = "global"
    observed_at: datetime | None = None
    deferred_events: tuple[DeferredAssuranceEvent, ...] = ()
    details: tuple[str, ...] = ()
    measures: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", normalize_details(self.details))
        if not _SHA256.fullmatch(self.evidence_digest):
            raise ValueError("provider evidence_digest must be a lowercase SHA-256 digest")
        if self.reason_code is not None:
            validate_opaque_ref(self.reason_code, field="reason_code")
        validate_scope_ref(self.scope_ref)
        object.__setattr__(self, "counts", normalize_counts(self.counts))
        object.__setattr__(self, "measures", normalize_counts(self.measures))
        if self.counts.keys() & self.measures.keys():
            raise ValueError("a provider value is either a health fact or a measure")
        if self.observed_at is not None:
            if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
                raise ValueError("provider observed_at must be timezone-aware")
        if any(
            not isinstance(event, DeferredAssuranceEvent)
            for event in self.deferred_events
        ):
            raise TypeError("provider deferred events must use the typed event contract")


class AssuranceProvider(Protocol):
    """Observe owned health; optionally expose bounded subject invalidation.

    ``evidence_changed_at(counts, reason_code)`` may compare recorded evidence
    with current identity metadata. It returns the aware replacement time or
    None when unchanged, and raises when identity cannot be read. It must not
    inspect corpus contents, run a probe, or write state.
    """

    provider_id: str
    provider_version: str

    def observe(self, health: HealthContract) -> ProviderResult: ...


class ProviderRegistry:
    """Exact provider implementations, keyed by stable catalog id."""

    def __init__(self, providers: Iterable[AssuranceProvider] = ()) -> None:
        registry: dict[str, AssuranceProvider] = {}
        for provider in providers:
            provider_id = validate_opaque_ref(provider.provider_id, field="provider_id")
            if provider_id in registry:
                raise ValueError(f"provider_id {provider_id!r} is already registered")
            if not isinstance(provider.provider_version, str) or not provider.provider_version:
                raise ValueError("provider_version must be non-empty")
            registry[provider_id] = provider
        self._providers = registry

    def get(self, provider_id: str) -> AssuranceProvider | None:
        return self._providers.get(provider_id)

    def require(self, provider_id: str) -> AssuranceProvider:
        provider = self.get(provider_id)
        if provider is None:
            raise KeyError(provider_id)
        return provider

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))


def digest_evidence(
    provider_id: str,
    verdict: ObservationVerdict,
    reason_code: str,
    counts: Mapping[str, int] | None = None,
) -> str:
    """Hash one normalized content-free provider summary."""
    validate_opaque_ref(provider_id, field="provider_id")
    validate_opaque_ref(reason_code, field="reason_code")
    normalized_counts = dict(normalize_counts(counts))
    encoded = json.dumps(
        {
            "provider_id": provider_id,
            "verdict": verdict.value,
            "reason_code": reason_code,
            "counts": normalized_counts,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "AssuranceProvider",
    "DeferredAssuranceEvent",
    "ObservationVerdict",
    "ObservationUnavailable",
    "ProviderRegistry",
    "ProviderResult",
    "digest_evidence",
    "normalize_counts",
]
