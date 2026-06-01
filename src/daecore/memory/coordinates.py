"""Coordinate enums and CodeAnchor dataclass for multi-axis memory classification."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ContentType(str, Enum):
    """Content category for a generated memory record."""
    TRAP = 'trap'
    PATTERN = 'pattern'
    DECISION = 'decision'
    RULE = 'rule'
    CONSTRAINT = 'constraint'
    OBSERVATION = 'observation'
    STATE = 'state'
    OPPORTUNITY = 'opportunity'
    HEURISTIC = 'heuristic'
    DEBUNKED = 'debunked'
    SYNTHESIS = 'synthesis'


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
    """Config authority label → EpistemicClass value (RFC §5 provenance bridge).

    Only an explicit `canonical` (or an unstamped chunk, authority None) clears
    the Salience floor as `canonical`. None→canonical preserves the pre-15.6
    "curated corpus is canonical" behavior. Every other value — `local`,
    `imported`, or any unrecognized non-None (a hand-edited / restored store) —
    maps to `imported`, which sits OUTSIDE the floor `{canonical, confirmed}`:
    fail-closed, so an unknown provenance is recall-able but never pushed
    pre-attentively.
    """
    if authority is None or authority == "canonical":
        return EpistemicClass.CANONICAL.value
    return EpistemicClass.IMPORTED.value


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
    'ActionVector', 'CodeAnchor', 'ContentType',
    'DEFAULT_ACTION_VECTOR', 'DEFAULT_MEMORY_KIND',
    'EpistemicClass', 'LifecycleState', 'MemoryKind', 'ValidationStatus',
    'epistemic_class_for_authority',
]
