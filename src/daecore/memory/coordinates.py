"""Coordinate enums and CodeAnchor dataclass for multi-axis memory classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore.memory.lifecycle import Attention, MemoryTier, TierMode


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
    DERIVED = "derived"


class Standing(str, Enum):
    CANONICAL = "canonical"
    PROVISIONAL = "provisional"


class Governance(str, Enum):
    MIRRORED = "mirrored"
    OWNED = "owned"


class HoldType(str, Enum):
    QUARANTINED = "quarantined"


class CorpusState(str, Enum):
    LIVE = "live"
    SEALED = "sealed"


_DISCOVERED_SUBTYPES = frozenset({"cascade", "convention"})
_DERIVED_SUBTYPES = frozenset({"coactivation"})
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
        "standing": frozenset(member.value for member in Standing),
        "governance": frozenset(member.value for member in Governance),
    }


# Enum-derived constant, computed once: normalize_origin_subtype runs per row
# on the recall hot path (via standing()) and must not rebuild the nine
# vocabularies on every call.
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
    if resolved is Origin.DERIVED:
        if normalized not in _DERIVED_SUBTYPES:
            raise ValueError(f"unknown derived subtype: {normalized!r}")
        return normalized
    if not _OPEN_SUBTYPE_RE.fullmatch(normalized):
        raise ValueError(f"invalid open origin subtype: {normalized!r}")
    if normalized in _CLOSED_TOKENS:
        raise ValueError(f"open origin subtype collides with closed token: {normalized!r}")
    if normalized in _RESERVED_OPEN_SUBTYPES and not allow_reserved:
        raise ValueError(f"open origin subtype is reserved: {normalized!r}")
    return normalized


def standing(origin: Origin | str, origin_subtype: str | None) -> Standing:
    """Return attribution-only target standing from entry provenance."""

    resolved = Origin(origin)
    subtype = normalize_origin_subtype(
        resolved,
        origin_subtype,
        allow_reserved=(resolved is Origin.AUTHORED),
    )
    if resolved is Origin.DECLARED:
        return Standing.CANONICAL
    if resolved is Origin.DISCOVERED and subtype == "convention":
        return Standing.CANONICAL
    return Standing.PROVISIONAL


def governance(origin: Origin | str) -> Governance:
    """Return whether the external source or Daecore owns the record."""

    resolved = Origin(origin)
    if resolved in {Origin.AUTHORED, Origin.DERIVED}:
        return Governance.OWNED
    return Governance.MIRRORED


def recallable(*, in_index: bool, held: bool = False) -> bool:
    """Evaluate the structural rule for reactive-recall eligibility.

    Reactive search is lossless across attention states: a dormant current
    owned revision is always eligible, so attention never enters this
    predicate. Only structural facts gate membership — the row must be served
    and must not sit under an integrity hold. Proactive delivery applies its
    own stricter floor (:func:`salience_floor`).
    """

    return in_index and not held


def salience_floor(
    *,
    in_index: bool,
    from_corpus: bool,
    attention: Attention | str | None,
    held: bool = False,
    corpus_state: CorpusState | str | None = None,
    operator_override: bool = False,
) -> bool:
    """Evaluate the structural proactive-eligibility floor.

    Corpus rows fire only while LIVE: a sealed chunk is retired serving state,
    not unverified content, so no override resurrects it. Memory-store records
    are proactive-ineligible pending the separate Salience redesign:
    ``active`` is a dormancy fact, not the retired ``established``
    authorization, so it cannot open the floor by itself — only a registered
    attention-policy event (whose launch set is empty) or an explicit operator
    override does, and never for a dormant revision. Dormancy gates
    unsolicited delivery while reactive recall stays lossless.

    ``from_corpus`` is required and names the lane outright. It used to be
    inferred from ``attention is None``, which silently misfiled every
    MIRRORED memory record: those carry no attention either, so they took the
    corpus branch and became unconditionally eligible while owned records
    stayed ineligible — the exact inverse of this policy.
    """

    if not recallable(in_index=in_index, held=held):
        return False
    if from_corpus:
        return CorpusState(corpus_state or CorpusState.LIVE) is CorpusState.LIVE
    # A memory-store record with no attention is mirrored: Daecore owns no
    # lifecycle for it, so nothing here can promote it.
    if attention is None or Attention(attention) is Attention.DORMANT:
        return False
    # An explicit operator override is the ONLY opener. The attention-policy
    # branch that used to sit beside it (`evidence_promoted`) had no producer
    # — its launch set was empty, its one caller hard-coded False, and the
    # event type and table it read were removed — so it encoded an
    # unreachable disjunct across three surfaces.
    return operator_override


# The classifier's asserted facets — the only content types with
# routing authority. `observation` is the residual stamp when no facet clears
# its threshold; it is general-pool, never routed.
CLASSIFIER_FACETS: tuple[str, ...] = (
    "trap",
    "decision",
    "constraint",
    "mechanism",
    "procedure",
)

# The closed set of values permitted in a chunk's `content_types` routing column
# (every stored content_types member is one of these). It is the
# classifier facets plus the `observation` residual — nothing else routes.
# Derived from CLASSIFIER_FACETS so a classifier-lane taxonomy change flows here
# automatically. Any other declared label is provenance only and never enters
# the routing column.
ROUTING_FACETS: frozenset[str] = frozenset(CLASSIFIER_FACETS) | {"observation"}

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


@dataclass
class CodeAnchor:
    file_path_pattern: str
    symbol_name: str
    ast_node_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path_pattern": self.file_path_pattern,
            "symbol_name": self.symbol_name,
            "ast_node_hash": self.ast_node_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeAnchor:
        return cls(
            file_path_pattern=data["file_path_pattern"],
            symbol_name=data["symbol_name"],
            ast_node_hash=data.get("ast_node_hash"),
        )


__all__ = [
    "Attention",
    "CLASSIFIER_FACETS",
    "CodeAnchor",
    "ContentType",
    "CorpusState",
    "Governance",
    "HoldType",
    "MemoryTier",
    "Origin",
    "PRIMARY_TYPE_PRECEDENCE",
    "ROUTING_FACETS",
    "Standing",
    "TierMode",
    "governance",
    "normalize_origin_subtype",
    "primary_content_type",
    "recallable",
    "salience_floor",
    "standing",
    "validate_coordinate_vocabulary_uniqueness",
]
