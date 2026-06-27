"""Coordinate enums and CodeAnchor dataclass for multi-axis memory classification."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ContentType(str, Enum):
    """Content category for a memory item (corpus chunk or memory record).

    Routing authority lives in the classifier facet set (CLASSIFIER_FACETS)
    plus `observation` as the residual default. The remaining values carry no
    routing authority: they survive as declared-type provenance on legacy
    records and as stamps owned by non-classifier pipelines (`synthesis` —
    coactivation engine; `state` — tier routing; `debunked` — lifecycle).
    """
    TRAP = 'trap'
    DECISION = 'decision'
    RULE = 'rule'
    DESIGN = 'design'
    OBSERVATION = 'observation'
    PATTERN = 'pattern'
    CONSTRAINT = 'constraint'
    STATE = 'state'
    OPPORTUNITY = 'opportunity'
    HEURISTIC = 'heuristic'
    DEBUNKED = 'debunked'
    SYNTHESIS = 'synthesis'


# The comprehension classifier's asserted facets — the only content types with
# routing authority. `observation` is the residual stamp when no facet clears
# its threshold; it is general-pool, never routed.
CLASSIFIER_FACETS: tuple[str, ...] = ('trap', 'decision', 'rule', 'design')

# Fixed precedence for resolving a singular primary type from a multi-label
# set (drives the per-single-type action_vector / memory_kind defaults).
# Require/guard semantics win: rule > trap > decision > design > observation,
# then the non-routing legacy values in stable order.
PRIMARY_TYPE_PRECEDENCE: tuple[str, ...] = (
    'rule', 'trap', 'decision', 'design', 'observation',
    'constraint', 'pattern', 'state', 'heuristic', 'opportunity',
    'debunked', 'synthesis',
)


def primary_content_type(types: list[str] | tuple[str, ...] | set[str] | None) -> str | None:
    """Resolve the singular primary content type from a multi-label set.

    Returns None for an empty/None set. Unknown (agent-coined) values lose to
    every known value but are returned verbatim when nothing known is present,
    preserving declared-type provenance for legacy records.
    """
    if not types:
        return None
    pool = [str(t) for t in types if t]
    if not pool:
        return None
    for known in PRIMARY_TYPE_PRECEDENCE:
        if known in pool:
            return known
    return sorted(pool)[0]


class MemoryClass(str, Enum):
    """Governance class of a memory item. Classes share one retrieval surface
    and one coordinate schema; they differ only in lifecycle authority,
    epistemic class, and mutation rights."""
    CORPUS = 'corpus'
    WRITTEN = 'written'
    IMPORTED = 'imported'
    DERIVED = 'derived'


class EpistemicClass(str, Enum):
    """Trust pedigree of a memory record — describes provenance, not validation level."""
    CANONICAL = 'canonical'
    IMPORTED = 'imported'
    CONFIRMED = 'confirmed'
    OBSERVED_RUNTIME = 'observed_runtime'
    AGENT_AUTHORED = 'agent_authored'
    GENERATED_SYNTH = 'generated_synth'
    ADVISORY_SYNTH = 'advisory_synth'
    DERIVED_SYNTHESIS = 'derived_synthesis'
    EXPERTISE_CANONICAL = 'expertise_canonical'


class LifecycleState(str, Enum):
    """Ontological lifecycle; orthogonal to MemoryState runtime axis."""
    ACTIVE = 'active'
    SUPERSEDED = 'superseded'
    PENDING_VALIDATION = 'pending_validation'
    DEPRECATED = 'deprecated'
    ARCHIVED = 'archived'
    REFUTED = 'refuted'


class ValidationStatus(str, Enum):
    """Verification level; orthogonal to provenance trust."""
    UNVERIFIED = 'unverified'
    HYPOTHESIS = 'hypothesis'
    EMPIRICALLY_VALIDATED = 'empirically_validated'
    CANONICAL = 'canonical'


class ActionVector(str, Enum):
    """Recommended action when a memory record is retrieved."""
    INFORM = 'inform'
    GUARD = 'guard'
    RECOMMEND = 'recommend'
    REQUIRE = 'require'


class MemoryKind(str, Enum):
    """Memory-kind axis for generated memory records."""
    EPISODIC = 'episodic'
    SEMANTIC = 'semantic'
    PROCEDURAL = 'procedural'


DEFAULT_ACTION_VECTOR: dict[ContentType, ActionVector] = {
    ContentType.RULE: ActionVector.REQUIRE,
    ContentType.TRAP: ActionVector.GUARD,
    ContentType.DESIGN: ActionVector.INFORM,
    ContentType.PATTERN: ActionVector.RECOMMEND,
    ContentType.OPPORTUNITY: ActionVector.RECOMMEND,
    ContentType.HEURISTIC: ActionVector.RECOMMEND,
    ContentType.DEBUNKED: ActionVector.GUARD,
    ContentType.OBSERVATION: ActionVector.INFORM,
    ContentType.STATE: ActionVector.INFORM,
    ContentType.CONSTRAINT: ActionVector.INFORM,
    ContentType.DECISION: ActionVector.INFORM,
    ContentType.SYNTHESIS: ActionVector.INFORM,
}


DEFAULT_MEMORY_KIND: dict[ContentType, MemoryKind] = {
    ContentType.DECISION: MemoryKind.SEMANTIC,
    ContentType.RULE: MemoryKind.SEMANTIC,
    ContentType.DESIGN: MemoryKind.SEMANTIC,
    ContentType.PATTERN: MemoryKind.SEMANTIC,
    ContentType.TRAP: MemoryKind.SEMANTIC,
    ContentType.DEBUNKED: MemoryKind.SEMANTIC,
    ContentType.HEURISTIC: MemoryKind.SEMANTIC,
    ContentType.OPPORTUNITY: MemoryKind.SEMANTIC,
    ContentType.CONSTRAINT: MemoryKind.SEMANTIC,
    ContentType.OBSERVATION: MemoryKind.EPISODIC,
    ContentType.STATE: MemoryKind.EPISODIC,
    ContentType.SYNTHESIS: MemoryKind.SEMANTIC,
}

assert set(DEFAULT_ACTION_VECTOR) == set(ContentType), (
    "DEFAULT_ACTION_VECTOR must cover every ContentType — "
    f"missing: {set(ContentType) - set(DEFAULT_ACTION_VECTOR)}"
)
assert set(DEFAULT_MEMORY_KIND) == set(ContentType), (
    "DEFAULT_MEMORY_KIND must cover every ContentType — "
    f"missing: {set(ContentType) - set(DEFAULT_MEMORY_KIND)}"
)


def epistemic_class_for_authority(authority: str | None) -> str:
    """Config authority label → EpistemicClass value (provenance bridge).

    Only an explicit `canonical` (or an unstamped chunk, authority None) clears
    the Salience floor as `canonical`. None→canonical preserves the prior
    "curated corpus is canonical" behavior. Every other value — `local`,
    `imported`, or any unrecognized non-None (a hand-edited / restored store) —
    maps to `imported`, which sits OUTSIDE the floor `{canonical, confirmed}`:
    fail-closed, so an unknown provenance is recall-able but never pushed
    pre-attentively.
    """
    if authority is None or authority == "canonical":
        return EpistemicClass.CANONICAL.value
    return EpistemicClass.IMPORTED.value


# --- MemoryClass <-> EpistemicClass: the single bridge ----------------------
# Governance `MemoryClass` (corpus/written/imported/derived) and trust-pedigree
# `EpistemicClass` (9 finer-grained values) are ORTHOGONAL axes, not one enum
# that drifted: a MemoryClass is the coarse origin / mutation-rights bucket, an
# EpistemicClass the fine-grained provenance trust WITHIN it (so the salience
# floor can admit `canonical`/`confirmed` while excluding the `*_synth` classes
# that all share MemoryClass.DERIVED). They are bridged HERE, once, so the floor,
# the index projection, and the corpus bridge never re-derive the split and drift:
#   * CORPUS chunks take their epistemic class from `epistemic_class_for_authority`
#     (canonical-root -> canonical, else imported); surface-discriminated, so they
#     are MemoryClass.CORPUS regardless of the record map below.
#   * a memory RECORD's epistemic class -> governance MemoryClass via
#     `memory_class_for_epistemic` (below).
_DERIVED_EPISTEMICS: frozenset[str] = frozenset({
    EpistemicClass.GENERATED_SYNTH.value,
    EpistemicClass.ADVISORY_SYNTH.value,
    EpistemicClass.DERIVED_SYNTHESIS.value,
})


def memory_class_for_epistemic(epistemic_class: str | None) -> MemoryClass:
    """Governance MemoryClass for a MEMORY RECORD of the given epistemic class.

    The single source of truth for the record-side epistemic -> governance split:
      * ``imported``                                          -> IMPORTED
      * ``generated_synth`` / ``advisory_synth`` / ``derived_synthesis`` -> DERIVED
      * everything else (``agent_authored`` / ``confirmed`` / ``observed_runtime``
        / ``canonical`` / ``expertise_canonical``)            -> WRITTEN

    Corpus CHUNKS are ``MemoryClass.CORPUS`` by surface and take their epistemic
    class from ``epistemic_class_for_authority`` — they are NOT mapped here.
    """
    if epistemic_class == EpistemicClass.IMPORTED.value:
        return MemoryClass.IMPORTED
    if epistemic_class in _DERIVED_EPISTEMICS:
        return MemoryClass.DERIVED
    return MemoryClass.WRITTEN


@dataclass
class CodeAnchor:
    file_path_pattern: str
    symbol_name: str
    ast_node_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'file_path_pattern': self.file_path_pattern,
            'symbol_name': self.symbol_name,
            'ast_node_hash': self.ast_node_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeAnchor:
        return cls(
            file_path_pattern=data['file_path_pattern'],
            symbol_name=data['symbol_name'],
            ast_node_hash=data.get('ast_node_hash'),
        )


__all__ = [
    'ActionVector', 'CLASSIFIER_FACETS', 'CodeAnchor', 'ContentType',
    'DEFAULT_ACTION_VECTOR', 'DEFAULT_MEMORY_KIND', 'MemoryClass',
    'EpistemicClass', 'LifecycleState', 'MemoryKind',
    'PRIMARY_TYPE_PRECEDENCE', 'ValidationStatus',
    'epistemic_class_for_authority', 'memory_class_for_epistemic',
    'primary_content_type',
]
