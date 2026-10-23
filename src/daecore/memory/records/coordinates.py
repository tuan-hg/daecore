"""Coordinate enums for memory origin and governance."""

from __future__ import annotations

import re
from enum import Enum

from daecore.memory.records.lifecycle import Attention, MemoryTier, TierMode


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


__all__ = [
    "Attention",
    "CorpusState",
    "Governance",
    "HoldType",
    "MemoryTier",
    "Origin",
    "TierMode",
    "governance",
    "normalize_origin_subtype",
    "validate_coordinate_vocabulary_uniqueness",
]
