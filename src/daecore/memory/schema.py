"""Schemas for generated Daecore memory records and activation events."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, ClassVar

# Schema-version constant for the memory-record JSONL format.
# See docs/schema-versioning.md for the three-version coordination rules.
MEMORY_SCHEMA_VERSION = 1


class MemoryTier(str, Enum):
    WORKING = 'working'
    SHORT = 'short'
    LONG = 'long'


class MemoryState(str, Enum):
    ACTIVE = 'active'
    CANDIDATE = 'candidate'
    DECAYED = 'decayed'
    EXPIRED = 'expired'
    ARCHIVED = 'archived'
    SUPERSEDED = 'superseded'
    QUARANTINED = 'quarantined'


class MemoryEventType(str, Enum):
    CREATED = 'created'
    RECALLED = 'recalled'
    BRIEF = 'brief'
    USED = 'used'
    VALIDATED = 'validated'
    # `CONTRADICTED` is emitted by the agent-resolution path when a
    # human / agent decides one memory supersedes another. It penalises
    # strength via ACTIVATION_PROFILES.
    CONTRADICTED = 'contradicted'
    # `CONFLICT_WITH_CANONICAL` is the lighter sibling — emitted by
    # `flag_conflict` when an agent observes a memory chunk and a
    # canonical chunk addressing the same topic with contradictory
    # claims. The memory record is NOT deleted (canonical may be stale)
    # and strength is NOT penalised; only `conflict_count` increments
    # so a future human-review pipeline can find disputed records.
    # See ADR `2026-05-08-daecore-memory-write-policy.md` Decision 4.
    CONFLICT_WITH_CANONICAL = 'conflict_with_canonical'
    # `CONFLICT_RESOLVED` closes the loop — emitted by
    # `resolve_conflict` after the agent has verified which side
    # of a previously-flagged conflict was correct. Disposition lives
    # in `metadata['resolution']` (one of `canonical_stale` /
    # `memory_outdated` / `both_valid`); the tool also nudges
    # `record.confidence` so the lifecycle gradient absorbs the
    # signal — no direct state mutation, agent error is recoverable
    # via subsequent recalls.
    CONFLICT_RESOLVED = 'conflict_resolved'
    SYNTHESIZED = 'synthesized'
    DECAYED = 'decayed'
    EXPIRED = 'expired'
    ARCHIVED = 'archived'
    RESOLVED = 'resolved'
    BLOCKED = 'blocked'


class MemoryEdgeType(str, Enum):
    COACTIVATED = 'coactivated'


TIER_DEFAULT_STRENGTH = {
    MemoryTier.WORKING: 0.50,
    MemoryTier.SHORT: 0.55,
    MemoryTier.LONG: 0.82,
}

TIER_DEFAULT_HALF_LIFE_HOURS = {
    # WORKING raised 6h → 24h (2026-05-09): an in-flight "what am I doing"
    # observation needs to survive a single-day debug arc, not just one
    # working session. Records still decay quickly relative to SHORT
    # (7d) and LONG (90d).
    MemoryTier.WORKING: 24.0,
    MemoryTier.SHORT: 168.0,
    MemoryTier.LONG: 2160.0,
}


# Type → tier auto-routing default. Types not in this mapping fall back to
# SHORT (7d half-life) so unknown / agent-coined types decay at the same
# rate as observations. Multi-type records take the max tier across mapped
# types — durability is union-like (if any type warrants long-term storage,
# the whole record does). Caller-passed `tier=` always wins. See ADR
# `2026-05-08-daecore-memory-write-policy.md` Decision 2 + amendment log.
TYPE_TO_TIER_DEFAULT: dict[str, MemoryTier] = {
    'trap':        MemoryTier.LONG,     # 90d — failure modes are evergreen
    'pattern':     MemoryTier.LONG,     # 90d — reusable approaches stay relevant
    'decision':    MemoryTier.LONG,     # 90d — ADR-style rationale
    'constraint':  MemoryTier.LONG,     # 90d — discovered invariants
    'synthesis':   MemoryTier.LONG,     # 90d — coactivation-derived synthesis
    'observation': MemoryTier.SHORT,    # 7d  — generic notes
    'state':       MemoryTier.WORKING,  # 24h — work-in-flight, ephemeral
}

# Tier ordering for max-tier resolution on multi-type records. Higher index
# = more durable. WORKING < SHORT < LONG.
_TIER_RANK = {MemoryTier.WORKING: 0, MemoryTier.SHORT: 1, MemoryTier.LONG: 2}


def tier_for_types(types: list[str]) -> MemoryTier:
    """Resolve the auto-routed tier for a (possibly multi-valued) types list.

    Unknown types fall back to SHORT. Across multiple types, take the
    highest-rank tier so durability is union-like. Do NOT floor the
    starting tier at SHORT — `['state']` correctly resolves to WORKING
    (rank 0, lower than SHORT) when no other type votes higher.
    """
    if not types:
        return MemoryTier.SHORT
    best: MemoryTier | None = None
    for t in types:
        candidate = TYPE_TO_TIER_DEFAULT.get(t, MemoryTier.SHORT)
        if best is None or _TIER_RANK[candidate] > _TIER_RANK[best]:
            best = candidate
    return best  # type: ignore[return-value]


TIER_CONTENT_BYTE_LIMITS = {
    MemoryTier.WORKING: 2048,
    MemoryTier.SHORT: 4096,
    MemoryTier.LONG: 8192,
}


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_time(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not value:
        return utc_now()
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def normalize_content(content: str) -> str:
    return ' '.join((content or '').split())


def normalize_query(query: str) -> str:
    """Lowercase + whitespace-collapse for the candidate→active promotion gate.

    The gate (ADR `2026-05-08-daecore-memory-write-policy.md` Decision 3,
    2026-05-09 amendment) counts distinct queries per record after this
    normalisation. Keep this single source of truth — recall-side wiring
    that feeds queries into `MemoryStore.activate(..., query=...)` MUST
    use the same helper, otherwise the gate's notion of "distinct" drifts.
    """
    return ' '.join((query or '').lower().split())


def memory_id(content: str, tier: MemoryTier, scope: str | None = None) -> str:
    key = f'{tier.value}\n{scope or ""}\n{normalize_content(content).lower()}'
    return 'mem_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


def memory_edge_id(source_id: str, target_id: str, edge_type: MemoryEdgeType | str = MemoryEdgeType.COACTIVATED) -> str:
    edge_type = MemoryEdgeType(edge_type)
    if edge_type in MemoryEdge.SYMMETRIC_TYPES:
        left, right = sorted([source_id, target_id])
    else:
        left, right = source_id, target_id
    key = f'{edge_type.value}\n{left}\n{right}'
    return 'edge_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


@dataclass
class MemoryEdge:
    SYMMETRIC_TYPES: ClassVar[set[MemoryEdgeType]] = {MemoryEdgeType.COACTIVATED}

    id: str
    source_id: str
    target_id: str
    edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED
    weight: float = 1.0
    activation_count: int = 1
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    last_activated_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.edge_type = MemoryEdgeType(self.edge_type)
        if self.edge_type in self.SYMMETRIC_TYPES and self.source_id > self.target_id:
            self.source_id, self.target_id = self.target_id, self.source_id
        self.weight = max(0.0, float(self.weight))
        self.activation_count = max(0, int(self.activation_count))

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'id': self.id,
            'source_id': self.source_id,
            'target_id': self.target_id,
            'edge_type': self.edge_type.value,
            'weight': self.weight,
            'activation_count': self.activation_count,
            'created_at': format_time(self.created_at),
            'updated_at': format_time(self.updated_at),
            'last_activated_at': format_time(self.last_activated_at) if self.last_activated_at else None,
            'metadata': dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEdge:
        schema_version = int(data.get('schema_version', MEMORY_SCHEMA_VERSION))
        if schema_version > MEMORY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported memory edge schema_version {schema_version}; "
                f"this runtime supports <= {MEMORY_SCHEMA_VERSION}"
            )
        return cls(
            id=data['id'],
            source_id=data['source_id'],
            target_id=data['target_id'],
            edge_type=MemoryEdgeType(data.get('edge_type', MemoryEdgeType.COACTIVATED.value)),
            weight=float(data.get('weight', 1.0)),
            activation_count=int(data.get('activation_count', 1)),
            created_at=parse_time(data.get('created_at')),
            updated_at=parse_time(data.get('updated_at')),
            last_activated_at=parse_time(data.get('last_activated_at')) if data.get('last_activated_at') else None,
            metadata=dict(data.get('metadata') or {}),
            schema_version=schema_version,
        )


@dataclass
class MemoryRecord:
    id: str
    content: str
    tier: MemoryTier
    state: MemoryState = MemoryState.ACTIVE
    source: str = 'agent'
    # `source_origin` records the trust state of `source`:
    # 'stamped'  — server stamped from MCP clientInfo.name (trustworthy)
    # 'override' — agent passed source explicitly (captured, not trusted as
    #              cross-agent attribution)
    # 'unknown'  — clientInfo absent and no override (default)
    # See ADR `2026-05-08-daecore-memory-write-policy.md` Decision 5.
    source_origin: str = 'unknown'
    # `types` is multi-valued because TRAP / PATTERN / DECISION / CONSTRAINT
    # are not mutually exclusive — a single record can be both a trap and a
    # pattern. `record.type` (single-value read alias) returns `types[0]`
    # for backward-compat with single-value readers (resolver, training
    # exporter). See ADR Decision 2 amendment log entry dated 2026-05-09.
    types: list[str] = field(default_factory=lambda: ['observation'])
    scope: str | None = None
    confidence: float = 0.70
    strength: float | None = None
    base_half_life_hours: float | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    last_activated_at: datetime | None = None
    recall_count: int = 0
    successful_use_count: int = 0
    validated_use_count: int = 0
    conflict_count: int = 0
    activation_count: int = 0
    linked_memory_ids: list[str] = field(default_factory=list)
    # Distinct (normalised) recall queries this record has surfaced under.
    # Drives the candidate→active promotion gate (ADR Decision 3 / 2026-05-09
    # amendment). Capped FIFO in `MemoryStore.activate()` so a re-recall loop
    # cannot bloat the record. Empty list = legacy record / never recalled
    # with a query.
    distinct_recall_queries: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.strength is None:
            self.strength = TIER_DEFAULT_STRENGTH[self.tier]
        if self.base_half_life_hours is None:
            self.base_half_life_hours = TIER_DEFAULT_HALF_LIFE_HOURS[self.tier]
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.strength = max(0.0, min(1.0, float(self.strength)))
        self.base_half_life_hours = max(1.0, float(self.base_half_life_hours))
        # Empty types list collapses to ['observation'] so downstream
        # `record.types[0]` and tier_for_types() always have a value.
        if not self.types:
            self.types = ['observation']

    @property
    def type(self) -> str:
        """Primary (single-value) type — back-compat read alias for `types[0]`.

        Multi-type records expose all types via `record.types`. Code that
        only knows about single-value type (legacy readers, training data
        exporter, resolver) can keep using `record.type` without change.
        """
        return self.types[0]

    @type.setter
    def type(self, value: str) -> None:
        # Setter preserves single-value semantics for the small number of
        # internal write sites that still treat type as scalar.
        self.types = [value]

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'id': self.id,
            'content': self.content,
            'tier': self.tier.value,
            'state': self.state.value,
            'source': self.source,
            'source_origin': self.source_origin,
            'types': list(self.types),
            'scope': self.scope,
            'confidence': self.confidence,
            'strength': self.strength,
            'base_half_life_hours': self.base_half_life_hours,
            'created_at': format_time(self.created_at),
            'updated_at': format_time(self.updated_at),
            'last_activated_at': format_time(self.last_activated_at) if self.last_activated_at else None,
            'recall_count': self.recall_count,
            'successful_use_count': self.successful_use_count,
            'validated_use_count': self.validated_use_count,
            'conflict_count': self.conflict_count,
            'activation_count': self.activation_count,
            'linked_memory_ids': list(self.linked_memory_ids),
            'distinct_recall_queries': list(self.distinct_recall_queries),
            'tags': list(self.tags),
            'evidence': dict(self.evidence),
            'superseded_by': self.superseded_by,
            'metadata': dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        schema_version = int(data.get('schema_version', MEMORY_SCHEMA_VERSION))
        if schema_version > MEMORY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported memory record schema_version {schema_version}; "
                f"this runtime supports <= {MEMORY_SCHEMA_VERSION}"
            )
        # Triple-key read for the type taxonomy:
        #   `'types'` (current; list[str]) wins.
        #   `'type'`  (one-rev-back legacy; single string) lifts to [type].
        #   `'kind'`  (two-rev-back legacy; pre-2026-05-09 rename) → [kind].
        # Writers emit `'types'` only; this reader covers records written
        # before the rename and the multi-type extension.
        if 'types' in data and isinstance(data['types'], list):
            record_types = list(data['types']) or ['observation']
        else:
            single = data.get('type', data.get('kind', 'observation'))
            record_types = [single]
        return cls(
            id=data['id'],
            content=data['content'],
            tier=MemoryTier(data['tier']),
            state=MemoryState(data.get('state', 'active')),
            source=data.get('source', 'agent'),
            source_origin=data.get('source_origin', 'unknown'),
            types=record_types,
            scope=data.get('scope'),
            confidence=float(data.get('confidence', 0.70)),
            strength=float(data.get('strength')) if data.get('strength') is not None else None,
            base_half_life_hours=(
                float(data.get('base_half_life_hours'))
                if data.get('base_half_life_hours') is not None
                else None
            ),
            created_at=parse_time(data.get('created_at')),
            updated_at=parse_time(data.get('updated_at')),
            last_activated_at=parse_time(data.get('last_activated_at')) if data.get('last_activated_at') else None,
            recall_count=int(data.get('recall_count', 0)),
            successful_use_count=int(data.get('successful_use_count', 0)),
            validated_use_count=int(data.get('validated_use_count', 0)),
            conflict_count=int(data.get('conflict_count', 0)),
            activation_count=int(data.get('activation_count', 0)),
            linked_memory_ids=list(data.get('linked_memory_ids') or []),
            distinct_recall_queries=list(data.get('distinct_recall_queries') or []),
            tags=list(data.get('tags') or []),
            evidence=dict(data.get('evidence') or {}),
            superseded_by=data.get('superseded_by'),
            metadata=dict(data.get('metadata') or {}),
            schema_version=schema_version,
        )


@dataclass
class MemoryEvent:
    record_id: str
    event_type: MemoryEventType
    created_at: datetime = field(default_factory=utc_now)
    reason: str | None = None
    delta_strength: float = 0.0
    half_life_multiplier: float = 1.0
    coactivated_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = MEMORY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'record_id': self.record_id,
            'event_type': self.event_type.value,
            'created_at': format_time(self.created_at),
            'reason': self.reason,
            'delta_strength': self.delta_strength,
            'half_life_multiplier': self.half_life_multiplier,
            'coactivated_ids': list(self.coactivated_ids),
            'metadata': dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEvent:
        return cls(
            record_id=data['record_id'],
            event_type=MemoryEventType(data['event_type']),
            created_at=parse_time(data.get('created_at')),
            reason=data.get('reason'),
            delta_strength=float(data.get('delta_strength', 0.0)),
            half_life_multiplier=float(data.get('half_life_multiplier', 1.0)),
            coactivated_ids=list(data.get('coactivated_ids') or []),
            metadata=dict(data.get('metadata') or {}),
            schema_version=int(data.get('schema_version', MEMORY_SCHEMA_VERSION)),
        )
