"""Coordinate enums for memory classification and governance."""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any

from daecore import classifier_facets
from daecore.memory.records.lifecycle import Attention, MemoryTier, TierMode


class ContentType(str, Enum):
    """Content category for a memory item (corpus chunk or memory record).

    Routing authority lives in the classifier facet set (CLASSIFIER_FACETS)
    plus `observation` as the residual default. Only these current values can
    enter the routing column; source-declared labels outside the set remain
    provenance and defer to learned classification.
    """

    TRAP = "trap"
    DECISION = "decision"
    CONSTRAINT = "constraint"
    MECHANISM = "mechanism"
    PROCEDURE = "procedure"
    OBSERVATION = "observation"


class Origin(str, Enum):
    """Immutable entry channel for the coordinate model."""

    DECLARED = "declared"
    DISCOVERED = "discovered"
    AUTHORED = "authored"
    IMPORTED = "imported"


class Governance(str, Enum):
    MIRRORED = "mirrored"
    OWNED = "owned"


class HoldType(str, Enum):
    QUARANTINED = "quarantined"


class CorpusState(str, Enum):
    LIVE = "live"
    SEALED = "sealed"


_DISCOVERED_SUBTYPES = frozenset({"cascade", "convention"})
_OPEN_SUBTYPE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_RESERVED_OPEN_SUBTYPES = frozenset({"system"})


def _closed_coordinate_vocabularies() -> dict[str, frozenset[str]]:
    """Return the closed vocabularies for coordinate-schema verification."""

    return {
        "origin": frozenset(member.value for member in Origin),
        "content_type": frozenset(member.value for member in ContentType),
        "attention": frozenset(member.value for member in Attention),
        "tier": frozenset(member.value for member in MemoryTier),
        "tier_mode": frozenset(member.value for member in TierMode),
        "hold": frozenset(member.value for member in HoldType),
        "corpus_state": frozenset(member.value for member in CorpusState),
        "governance": frozenset(member.value for member in Governance),
    }


# Enum-derived constant, computed once: normalize_origin_subtype runs on every
# record construction and must not rebuild the vocabularies on every call.
_CLOSED_TOKENS: frozenset[str] = frozenset().union(
    *_closed_coordinate_vocabularies().values()
)


def validate_coordinate_vocabulary_uniqueness() -> None:
    """Reject a token shared by two closed coordinate vocabularies."""

    owners: dict[str, str] = {}
    for vocabulary, values in _closed_coordinate_vocabularies().items():
        for value in values:
            previous = owners.get(value)
            if previous is not None:
                raise ValueError(
                    f"coordinate token {value!r} belongs to both "
                    f"{previous!r} and {vocabulary!r}"
                )
            owners[value] = vocabulary


def normalize_origin_subtype(
    origin: Origin | str,
    subtype: str | None,
    *,
    allow_reserved: bool = False,
) -> str | None:
    """Validate and normalize the subtype belonging to ``origin``.

    Authored/imported values form a server-stamped open namespace. Reserved
    values such as ``system`` require an explicit trusted-writer opt-in; agent
    input cannot mint them. Closed parents accept only their launch vocabulary.
    """

    resolved = Origin(origin)
    if resolved is Origin.DECLARED:
        if subtype is not None:
            raise ValueError("declared origin requires a null subtype")
        return None
    if subtype is None or not str(subtype).strip():
        raise ValueError(f"{resolved.value} origin requires a subtype")
    normalized = str(subtype).strip().lower().replace(" ", "-")
    if resolved is Origin.DISCOVERED:
        if normalized not in _DISCOVERED_SUBTYPES:
            raise ValueError(f"unknown discovered subtype: {normalized!r}")
        return normalized
    if not _OPEN_SUBTYPE_RE.fullmatch(normalized):
        raise ValueError(f"invalid open origin subtype: {normalized!r}")
    if normalized in _CLOSED_TOKENS:
        raise ValueError(f"open origin subtype collides with closed token: {normalized!r}")
    if normalized in _RESERVED_OPEN_SUBTYPES and not allow_reserved:
        raise ValueError(f"open origin subtype is reserved: {normalized!r}")
    return normalized


def governance(origin: Origin | str) -> Governance:
    """Return whether the external source or Daecore owns the record."""

    resolved = Origin(origin)
    if resolved is Origin.AUTHORED:
        return Governance.OWNED
    return Governance.MIRRORED


# The closed set of values permitted in a chunk's `content_types` routing column
# (every stored content_types member is one of these). It is the
# classifier facets plus the `observation` residual — nothing else routes.
# Derived from CLASSIFIER_FACETS so a classifier-lane taxonomy change flows here
# automatically. Any other declared label is provenance only and never enters
# the routing column.
ROUTING_FACETS: frozenset[str] = frozenset(classifier_facets.CLASSIFIER_FACETS) | {"observation"}

# Fixed precedence for resolving a singular primary type from a multi-label
# set. Directive force wins: constraint > trap > decision > procedure >
# mechanism > observation (require/guard semantics first, descriptive
# structure last).
PRIMARY_TYPE_PRECEDENCE: tuple[str, ...] = (
    "constraint",
    "trap",
    "decision",
    "procedure",
    "mechanism",
    "observation",
)


def primary_content_type(
    content_types: list[str] | tuple[str, ...] | set[str] | None,
) -> str | None:
    """Resolve the singular primary content type from a multi-label set.

    Returns None for an empty/None set. Callers that accept untrusted input must
    validate it against ``ROUTING_FACETS`` before resolving a primary value.
    """
    if not content_types:
        return None
    pool = [str(value) for value in content_types if value]
    if not pool:
        return None
    for known in PRIMARY_TYPE_PRECEDENCE:
        if known in pool:
            return known
    return sorted(pool)[0]


def validate_content_types(raw: object) -> list[str]:
    """Return one exact current-schema routing-facet list or refuse it."""

    if not isinstance(raw, list) or not raw:
        raise ValueError("memory record content_types must be a non-empty list")
    if any(type(value) is not str or value not in ROUTING_FACETS for value in raw):
        raise ValueError(
            "memory record content_types must contain current routing facets only"
        )
    if len(set(raw)) != len(raw):
        raise ValueError("memory record content_types must not contain duplicates")
    return list(raw)


def _normalize_facet_posteriors(
    facet_posteriors: dict[str, Any] | None,
) -> dict[str, float] | None:
    """Return a finite probability map or raise on invalid stamp data."""
    if facet_posteriors is None:
        return None
    normalized: dict[str, float] = {}
    for key, raw_value in facet_posteriors.items():
        if isinstance(raw_value, bool):
            raise ValueError(f"facet posterior for {key!r} must be a number")
        value = float(raw_value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"facet posterior for {key!r} must be finite and between 0 and 1"
            )
        normalized[str(key)] = value
    return normalized


def has_complete_facet_stamp(
    content_types: list[str] | tuple[str, ...] | set[str] | None,
    facet_posteriors: dict[str, float] | None,
    classifier_version: str | None,
    tau_version: str | None,
) -> bool:
    """Return whether a record carries a complete attributable classifier stamp.

    ``observation`` is the residual when no classifier facet clears its
    threshold.  It therefore has no posterior of its own: a complete residual
    stamp is the full five-facet posterior map plus both artifact identities.
    """
    if not facet_posteriors or not classifier_version or not tau_version:
        return False
    primary = primary_content_type(content_types)
    if primary is None:
        return False
    if primary == ContentType.OBSERVATION.value:
        return all(facet in facet_posteriors for facet in classifier_facets.CLASSIFIER_FACETS)
    return primary in facet_posteriors


def derive_facet_confidence(
    content_types: list[str] | tuple[str, ...] | set[str] | None,
    facet_posteriors: dict[str, float] | None,
    classifier_version: str | None,
    tau_version: str | None,
) -> float | None:
    """Return the primary facet's posterior for one complete stamp.

    ``facet_confidence`` is classifier metadata, not a general trust score.
    Incomplete stamps produce ``None`` so reclassification can repair the
    row.  A complete ``observation`` residual stamp also produces ``None``
    because observation is not a classifier facet and has no posterior of its
    own. No alternate score is used as a fallback.
    """
    normalized = _normalize_facet_posteriors(facet_posteriors)
    if not has_complete_facet_stamp(
        content_types, normalized, classifier_version, tau_version,
    ):
        return None
    primary = primary_content_type(content_types)
    if primary == ContentType.OBSERVATION.value:
        return None
    return normalized[primary]


__all__ = [
    "Attention",
    "ContentType",
    "CorpusState",
    "Governance",
    "HoldType",
    "MemoryTier",
    "Origin",
    "PRIMARY_TYPE_PRECEDENCE",
    "ROUTING_FACETS",
    "TierMode",
    "governance",
    "normalize_origin_subtype",
    "primary_content_type",
    "validate_coordinate_vocabulary_uniqueness",
    "validate_content_types",
    "has_complete_facet_stamp",
    "derive_facet_confidence",
]
