"""Coordinate enums and CodeAnchor dataclass for multi-axis memory classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any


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


class Attention(str, Enum):
    """Working-set state for store-owned records."""

    CANDIDATE = "candidate"
    ESTABLISHED = "established"
    DORMANT = "dormant"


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
        "tier": frozenset({"short", "long"}),
        "hold": frozenset(member.value for member in HoldType),
        "corpus_state": frozenset(member.value for member in CorpusState),
        "standing": frozenset(member.value for member in Standing),
        "governance": frozenset(member.value for member in Governance),
    }


# Enum-derived constant, computed once: normalize_origin_subtype runs per row
# on the recall hot path (via standing()) and must not rebuild the eight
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


def recallable(
    *,
    in_index: bool,
    attention: Attention | str | None,
    held: bool = False,
    include_dormant: bool = True,
) -> bool:
    """Evaluate the in-memory coordinate rule for recall eligibility.

    Dormant current records are reactively searchable by default: dormancy
    means outside the active working set, never erased or unsearchable.
    ``include_dormant=False`` is an explicit caller exclusion; proactive
    consumers (the Salience floor, conversation orientation) pin it False
    because dormancy does gate unsolicited delivery. Indexed candidate
    selection mirrors this rule in SQL; hydrated store records are rechecked
    separately because an index projection may lag canonical state.
    """

    if not in_index or held:
        return False
    if attention is None:
        return True
    resolved = Attention(attention)
    return resolved in {Attention.CANDIDATE, Attention.ESTABLISHED} or (
        include_dormant and resolved is Attention.DORMANT
    )


def salience_floor(
    *,
    in_index: bool,
    attention: Attention | str | None,
    held: bool = False,
    corpus_state: CorpusState | str | None = None,
    evidence_promoted: bool = False,
    operator_override: bool = False,
) -> bool:
    """Evaluate the locked structural proactive-eligibility floor.

    ``operator_override`` loosens only the attention (pedigree) axis for
    store-owned records. Corpus rows (``attention is None``) fire only while
    LIVE: a sealed or archived chunk is retired serving state, not unverified
    content, so no override resurrects it. Dormant records remain outside the
    proactive floor even though reactive recall can surface them.
    """

    if not recallable(
        in_index=in_index, attention=attention, held=held, include_dormant=False,
    ):
        return False
    if attention is None:
        return CorpusState(corpus_state or CorpusState.LIVE) is CorpusState.LIVE
    return Attention(attention) is Attention.ESTABLISHED or evidence_promoted or operator_override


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
    "Origin",
    "PRIMARY_TYPE_PRECEDENCE",
    "ROUTING_FACETS",
    "Standing",
    "governance",
    "normalize_origin_subtype",
    "primary_content_type",
    "recallable",
    "salience_floor",
    "standing",
    "validate_coordinate_vocabulary_uniqueness",
]
