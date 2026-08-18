"""Schemas for generated Daecore memory records and activation events."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, ClassVar

from daecore.memory.coordinates import (
    CLASSIFIER_FACETS,
    ROUTING_FACETS,
    Attention,
    ContentType,
    Origin,
    normalize_origin_subtype,
    primary_content_type,
)
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.time_utils import format_time, utc_now

# The store schema remains v5 because tier provenance is an additive optional
# payload extension: legacy v5 rows decode with explicit neutral defaults and
# re-emit deterministically. Record-hold revalidation still needs to notice
# that parser/validator semantics changed, so it carries this separate identity.
MEMORY_RECORD_VALIDATOR_REVISION = 'tier-provenance-v1'


def _require_current_payload_schema(
    data: dict[str, Any],
    *,
    kind: str,
) -> int:
    """Return the exact current payload version or refuse the payload."""

    if 'schema_version' not in data:
        raise ValueError(f"memory {kind} payload is missing schema_version")
    return _require_current_schema_value(data['schema_version'], kind=kind)


def _require_current_schema_value(schema_version: Any, *, kind: str) -> int:
    """Validate one in-memory schema token against the sole writer schema."""

    if type(schema_version) is not int:
        raise ValueError(
            f"memory {kind} schema_version must be an integer, "
            f"got {type(schema_version).__name__}"
        )
    if schema_version != MEMORY_SCHEMA_VERSION:
        raise ValueError(
            f"memory {kind} schema_version {schema_version} is not current "
            f"({MEMORY_SCHEMA_VERSION}); this runtime reads only the current "
            "payload schema"
        )
    return schema_version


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


def _require_content_types(data: dict[str, Any]) -> list[str]:
    """Read the required, closed current-schema facet set."""

    if 'content_types' not in data:
        raise ValueError("memory record payload is missing content_types")
    return validate_content_types(data['content_types'])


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
        return all(facet in facet_posteriors for facet in CLASSIFIER_FACETS)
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


def origin_workspaces(record) -> frozenset:
    """Every workspace ``record``'s content is attributed to.

    The primary ``workspace_id`` plus any additional origins the reinforce
    path recorded in ``metadata['corroboration_origins']`` (the content-only
    ``memory_id`` folds the same insight written from several workspaces onto
    ONE record). For an unattributed record this is ``frozenset({None})`` —
    the ``None`` member is exactly what a relaxed-mode admit-set matches.

    THE single definition of workspace attribution/corroboration. Conflict
    analysis and workspace-targeted operator commands consult this set rather
    than the primary ``workspace_id`` alone. It is not a recall-membership or
    ranking primitive: store-owned memory is installation-global.

    A free function, not a ``MemoryRecord`` method, because the read surfaces
    that call it are duck-typed over anything carrying ``workspace_id`` +
    ``metadata`` (store rows, overlay entries, test doubles); requiring a
    concrete record type here would buy nothing and break those callers.
    """
    origins = (getattr(record, 'metadata', None) or {}).get(
        'corroboration_origins'
    ) or []
    return frozenset(
        {record.workspace_id, *(o for o in origins if isinstance(o, str))}
    )


class MemoryTier(str, Enum):
    SHORT = 'short'
    LONG = 'long'


class MemoryEventType(str, Enum):
    CREATED = 'created'
    REINFORCED = 'reinforced'
    RECALLED = 'recalled'
    BRIEF = 'brief'
    USED = 'used'
    VALIDATED = 'validated'
    # `CONTRADICTED` is emitted by the agent-resolution path when a
    # human / agent decides one memory supersedes another. It penalises
    # strength via ACTIVATION_PROFILES.
    CONTRADICTED = 'contradicted'
    # `CONFLICT_WITH_CANONICAL` — retained only to read events written before
    # the SAC soft-tier removal. It was emitted by the former `flag_conflict`
    # tool, now removed; recording a memory↔canonical disagreement is done with
    # `annotate_memory` (class `conflicts_with`). No code emits this anymore;
    # the member stays so `from_dict` can still read historical events.
    CONFLICT_WITH_CANONICAL = 'conflict_with_canonical'
    # `CONFLICT_RESOLVED` — likewise retained for historical event audit. Emitted by
    # the former `resolve_conflict` confidence-nudge tool, removed in the SAC
    # soft-tier kill (a wrong memory is now corrected with `supersede_memory`,
    # not nudged). No code emits this anymore.
    CONFLICT_RESOLVED = 'conflict_resolved'
    SYNTHESIZED = 'synthesized'
    STRENGTH_DECAYED = 'strength_decayed'
    DORMANCY = 'dormancy'
    REVIVED = 'revived'
    RESOLVED = 'resolved'
    BLOCKED = 'blocked'
    # Historical store-upgrade audit events. These remain valid ledger values
    # even though the one-time commands that produced them are retired.
    MIGRATION_TO_ENCRYPTED_SUCCEEDED = 'migration_to_encrypted_succeeded'
    MIGRATION_TO_ENCRYPTED_FAILED = 'migration_to_encrypted_failed'
    # Emitted by the one-shot epistemic backfill migration when a mislabeled
    # agent write is re-stamped imported -> agent_authored, so the
    # trust-pedigree rewrite is audited.
    EPISTEMIC_RECLASSIFIED = 'epistemic_reclassified'
    # Historical event value retained for stores that recorded the
    # workspace-attribution migration. Its synthetic record id identifies a
    # store-wide migration rather than an ordinary memory record.
    WORKSPACE_ATTRIBUTED = 'workspace_attributed'
    # Emitted by the content migration when an original record is replaced
    # by its rewritten successor(s) — the original survives with
    # a closed validity interval and a parent link; never deleted.
    SUPERSEDED = 'superseded'
    # Emitted when a record's routing facets are re-derived from its
    # existing content (classifier re-stamp); declared types are preserved
    # as provenance so the rewrite of routing authority is audited.
    RESTAMPED = 'restamped'
    # Emitted by the SAC revert primitive when a supersession is undone — the
    # target is restored from its pre-supersession
    # snapshot and any authored replacement is cycled back. Carries the
    # `correction_id` so a revert is matched to exactly one prior SUPERSEDED
    # event and is idempotent (a second revert is refused).
    CORRECTION_REVERTED = 'correction_reverted'
    # Emitted by the SAC annotate verb — a non-mutating signal (stale /
    # confirmed / rejected / corrected / grounded / conflicts_with / custom)
    # recorded against a generated memory. Lifecycle/trust are untouched; the
    # signal is denormalised onto the record's metadata for O(1) recall surfacing
    # and audited here. Replaces flag_conflict's CONFLICT_WITH_CANONICAL sidecar.
    ANNOTATED = 'annotated'
    SOURCE_WITHDRAWN = 'source_withdrawn'
    HOLD_CREATED = 'hold_created'
    HOLD_RELEASED = 'hold_released'
    HOLD_REVALIDATION_FAILED = 'hold_revalidation_failed'


class MemoryEdgeType(str, Enum):
    COACTIVATED = 'coactivated'


TIER_DEFAULT_STRENGTH = {
    MemoryTier.SHORT: 0.55,
    MemoryTier.LONG: 0.82,
}

TIER_DEFAULT_HALF_LIFE_HOURS = {
    # Gentle rank-decay favoring recency; decay never auto-deletes (records
    # move to dormant attention, remain recoverable, and only `forget` removes them).
    # SHORT covers a multi-week follow-up, LONG stays high-ranked across
    # release cycles. APT tunes within the ceiling.
    MemoryTier.SHORT: 1080.0,
    MemoryTier.LONG: 8760.0,
}


# Tier derivation provenance. Tier is an importance view of one owned
# revision, never a semantic-type projection: classifier facets describe what
# a passage does and cannot set importance. Without an explicit pin — and
# until a separately evaluated automatic importance policy is promoted — every
# new revision takes the conservative short derivation. Existing records
# written before this contract carry `tier_derivation=None` (legacy value,
# preserved as-is and restamp-safe).
TIER_DERIVATION_PIN = 'pin'
TIER_DERIVATION_CONSERVATIVE_SHORT = 'conservative-short.v1'


# Canonical generated-memory bodies are exact once accepted. This is a hard
# safety ceiling, not a tier-dependent truncation budget. Its value coincides
# with the native-memory source intake boundary so a parser fallback can still
# preserve one admitted source verbatim; the two remain separate policies and
# neither derives from the other.
MAX_MEMORY_CONTENT_BYTES = 200 * 1024


def validate_memory_content(
    content: str,
    max_bytes: int = MAX_MEMORY_CONTENT_BYTES,
) -> str:
    """Return exact accepted content or refuse it before any mutation."""

    if not isinstance(content, str):
        raise TypeError(
            f'memory content must be a string, not {type(content).__name__}'
        )
    max_bytes = int(max_bytes)
    if max_bytes <= 0:
        raise ValueError('memory content limit must be a positive byte count')
    content_bytes = len(content.encode('utf-8'))
    if content_bytes > max_bytes:
        raise ValueError(
            f'memory content is {content_bytes} UTF-8 bytes and exceeds the '
            f'{max_bytes}-byte memory content limit; split it into coherent '
            'records or store it as a source document for parser-managed chunking'
        )
    return content


def parse_time(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not value:
        return utc_now()
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def normalize_content(content: str) -> str:
    return ' '.join((content or '').split())


def normalize_query(query: str) -> str:
    """Lowercase + whitespace-collapse for the candidate→active promotion gate.

    The candidate-promotion gate counts distinct queries per record after
    this normalisation. Keep this single source of truth — recall-side wiring
    that feeds queries into `MemoryStore.activate(..., query=...)` MUST
    use the same helper, otherwise the gate's notion of "distinct" drifts.
    """
    return ' '.join((query or '').lower().split())


def memory_id(content: str) -> str:
    """Content-addressed record id over normalized content ALONE.

    Deliberately tier-FREE and workspace-FREE: the same insight written
    across workspaces is ONE memory that reinforces, not N fragments.
    Workspace attribution lives on `MemoryRecord.workspace_id` as provenance
    only, never narrowing identity or ranking. Tier is likewise per-revision
    importance metadata and an id encoding it would orphan the record on any
    tier change.
    """
    key = normalize_content(content).lower()
    return 'mem_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


def correction_revision_identity(record_id: str, content: str) -> str:
    """Stable identity for one logical memory body's correction revision."""

    payload = (
        'correction_revision.v1\n'
        + str(record_id)
        + '\n'
        + normalize_content(content)
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def memory_edge_id(source_id: str, target_id: str, edge_type: MemoryEdgeType | str = MemoryEdgeType.COACTIVATED) -> str:
    edge_type = MemoryEdgeType(edge_type)
    if edge_type in MemoryEdge.SYMMETRIC_TYPES:
        left, right = sorted([source_id, target_id])
    else:
        left, right = source_id, target_id
    key = f'{edge_type.value}\n{left}\n{right}'
    return 'edge_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


@dataclass(frozen=True)
class ProjectionObligation:
    """One pending write→retrieval-index projection unit of work.

    Emitted from the encrypted store's durable ``projection_outbox`` table and
    consumed by the projection drainer, which is deliberately duck-typed over
    this shape.
    """

    seq: int
    record_id: str
    op: str
    enqueued_at: str
    attempts: int
    last_error: str | None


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
        self.schema_version = _require_current_schema_value(
            self.schema_version,
            kind='edge',
        )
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
        schema_version = _require_current_payload_schema(data, kind='edge')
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
    attention: Attention = Attention.CANDIDATE
    origin: Origin = Origin.AUTHORED
    origin_subtype: str | None = 'agent'
    content_types: list[str] = field(default_factory=lambda: ['observation'])
    facet_confidence: float | None = None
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
    # Retained for future receipt-backed candidate establishment. Capped FIFO in
    # `MemoryStore.activate()` so a re-recall loop
    # cannot bloat the record. An empty list means no query-backed recall yet.
    distinct_recall_queries: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    content_type: str | None = None
    zone: str = 'unanchored'
    code_anchors: list[dict[str, Any]] = field(default_factory=list)
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    observed_at: datetime | None = None
    superseded_at: datetime | None = None
    # Classifier stamp provenance. facet_posteriors is None only when
    # classification was unavailable and the record degraded to observation;
    # otherwise it carries the full per-facet probability map so re-thresholding
    # is a metadata operation. classifier_version/tau_version pin the producing
    # artifact and threshold table. declared_types preserves source/caller labels
    # as provenance only; those labels never gain routing authority.
    facet_posteriors: dict[str, float] | None = None
    classifier_version: str | None = None
    tau_version: str | None = None
    declared_types: list[str] | None = None
    # Origin workspace (ws-<base32>) the memory was written under, stamped at
    # `remember` time from the active workspace. NULL when no workspace is active
    # (single-repo, or global mode with no `daecore use` pointer). It NEVER acts
    # as a recall filter or ranking prior: memory is exempt from the corpus
    # workspace membership filter, local boost, and foreign relevance floor.
    # The corpus posture therefore cannot change memory candidates or ordering.
    workspace_id: str | None = None
    corroboration_count: int = 1
    correction_revision_identity: str | None = None
    # Tier provenance: `tier_pinned` marks an explicit revision-scoped pin
    # (caller-supplied at a pin-capable write surface); `tier_derivation`
    # names the derivation version that produced an automatic value, or None
    # for records written before derivation provenance existed. Pins and
    # derivation stay on the exact revision that earned them — a restamp
    # never rewrites tier, and a correction successor derives fresh.
    tier_pinned: bool = False
    tier_derivation: str | None = None
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.schema_version = _require_current_schema_value(
            self.schema_version,
            kind='record',
        )
        self.tier = MemoryTier(self.tier)
        self.tier_pinned = bool(self.tier_pinned)
        if self.tier_derivation is not None:
            self.tier_derivation = str(self.tier_derivation)
        self.attention = Attention(self.attention)
        self.origin = Origin(self.origin)
        self.origin_subtype = normalize_origin_subtype(
            self.origin,
            self.origin_subtype,
            allow_reserved=(self.origin is Origin.AUTHORED),
        )
        if self.strength is None:
            self.strength = TIER_DEFAULT_STRENGTH[self.tier]
        if self.base_half_life_hours is None:
            self.base_half_life_hours = TIER_DEFAULT_HALF_LIFE_HOURS[self.tier]
        self.strength = max(0.0, min(1.0, float(self.strength)))
        self.base_half_life_hours = max(1.0, float(self.base_half_life_hours))
        self.content_types = validate_content_types(self.content_types)
        self.content_type = primary_content_type(self.content_types)
        self.facet_posteriors = _normalize_facet_posteriors(
            self.facet_posteriors
        )
        self.facet_confidence = derive_facet_confidence(
            self.content_types,
            self.facet_posteriors,
            self.classifier_version,
            self.tau_version,
        )
        self.valid_at = self.valid_at or self.created_at
        self.observed_at = self.observed_at or self.created_at
        self.corroboration_count = max(1, int(self.corroboration_count))
        if self.correction_revision_identity is None:
            self.correction_revision_identity = correction_revision_identity(
                self.id,
                self.content,
            )
        if self.superseded_by is not None:
            self.superseded_at = self.superseded_at or self.invalid_at or self.updated_at
            self.invalid_at = self.invalid_at or self.superseded_at
        elif self.superseded_at is not None:
            raise ValueError('superseded_at requires superseded_by')

    @property
    def is_current(self) -> bool:
        return self.invalid_at is None and self.superseded_by is None

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'id': self.id,
            'content': self.content,
            'tier': self.tier.value,
            'tier_pinned': self.tier_pinned,
            'tier_derivation': self.tier_derivation,
            'attention': self.attention.value,
            'origin': self.origin.value,
            'origin_subtype': self.origin_subtype,
            'content_types': list(self.content_types),
            'facet_confidence': self.facet_confidence,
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
            'content_type': self.content_type,
            'zone': self.zone,
            'code_anchors': list(self.code_anchors),
            'valid_at': format_time(self.valid_at) if self.valid_at else None,
            'invalid_at': format_time(self.invalid_at) if self.invalid_at else None,
            'observed_at': format_time(self.observed_at) if self.observed_at else None,
            'superseded_at': format_time(self.superseded_at) if self.superseded_at else None,
            'facet_posteriors': dict(self.facet_posteriors) if self.facet_posteriors else None,
            'classifier_version': self.classifier_version,
            'tau_version': self.tau_version,
            'declared_types': list(self.declared_types) if self.declared_types else None,
            'workspace_id': self.workspace_id,
            'corroboration_count': self.corroboration_count,
            'correction_revision_identity': self.correction_revision_identity,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        schema_version = _require_current_payload_schema(data, kind='record')
        content_types = _require_content_types(data)
        record = cls(
            id=data['id'],
            content=data['content'],
            tier=MemoryTier(data['tier']),
            tier_pinned=bool(data.get('tier_pinned', False)),
            tier_derivation=data.get('tier_derivation'),
            attention=Attention(data['attention']),
            origin=Origin(data['origin']),
            origin_subtype=data.get('origin_subtype'),
            content_types=content_types,
            facet_confidence=(
                float(data['facet_confidence'])
                if data.get('facet_confidence') is not None else None
            ),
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
            content_type=data.get('content_type'),
            zone=data.get('zone') or 'unanchored',
            code_anchors=list(data.get('code_anchors') or []),
            valid_at=parse_time(data.get('valid_at')) if data.get('valid_at') else None,
            invalid_at=parse_time(data.get('invalid_at')) if data.get('invalid_at') else None,
            observed_at=parse_time(data.get('observed_at')) if data.get('observed_at') else parse_time(data.get('created_at')),
            superseded_at=parse_time(data.get('superseded_at')) if data.get('superseded_at') else None,
            facet_posteriors=(
                dict(data['facet_posteriors'])
                if isinstance(data.get('facet_posteriors'), dict)
                else None
            ),
            classifier_version=data.get('classifier_version'),
            tau_version=data.get('tau_version'),
            declared_types=(
                list(data['declared_types'])
                if isinstance(data.get('declared_types'), list) else None
            ),
            workspace_id=data.get('workspace_id'),
            corroboration_count=max(1, int(data.get('corroboration_count', 1))),
            correction_revision_identity=data.get('correction_revision_identity'),
            schema_version=schema_version,
        )
        from daecore.memory.validation import validate_record

        validate_record(record)
        return record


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

    def __post_init__(self) -> None:
        self.schema_version = _require_current_schema_value(
            self.schema_version,
            kind='event',
        )
        self.event_type = MemoryEventType(self.event_type)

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
        schema_version = _require_current_payload_schema(data, kind='event')
        return cls(
            record_id=data['record_id'],
            event_type=MemoryEventType(data['event_type']),
            created_at=parse_time(data.get('created_at')),
            reason=data.get('reason'),
            delta_strength=float(data.get('delta_strength', 0.0)),
            half_life_multiplier=float(data.get('half_life_multiplier', 1.0)),
            coactivated_ids=list(data.get('coactivated_ids') or []),
            metadata=dict(data.get('metadata') or {}),
            schema_version=schema_version,
        )
