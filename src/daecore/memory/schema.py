"""Schemas for generated Daecore memory records and activation events."""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, ClassVar

from daecore.memory.coordinates import (
    CLASSIFIER_FACETS,
    DEFAULT_ACTION_VECTOR,
    DEFAULT_MEMORY_KIND,
    ActionVector,
    ContentType,
    EpistemicClass,
    LifecycleState,
    ValidationStatus,
    primary_content_type,
)
from daecore.time_utils import format_time, utc_now

# Schema-version constant for the memory-record JSONL format.
# See docs/schema-versioning.md for the three-version coordination rules.
# v3: classifier stamp provenance (facet_posteriors + classifier/tau versions
# + declared_types). Additive — v2 records read in with all four as None.
# v4: replaces the overloaded confidence value with optional
# facet_confidence, derived exclusively from a complete classifier stamp.
MEMORY_SCHEMA_VERSION = 4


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
    types: list[str] | tuple[str, ...] | set[str] | None,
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
    primary = primary_content_type(types)
    if primary is None:
        return False
    if primary == ContentType.OBSERVATION.value:
        return all(facet in facet_posteriors for facet in CLASSIFIER_FACETS)
    return primary in facet_posteriors


def derive_facet_confidence(
    types: list[str] | tuple[str, ...] | set[str] | None,
    facet_posteriors: dict[str, float] | None,
    classifier_version: str | None,
    tau_version: str | None,
) -> float | None:
    """Return the primary facet's posterior for one complete stamp.

    ``facet_confidence`` is classifier metadata, not a general trust score.
    Incomplete stamps produce ``None`` so reclassification can repair the
    row.  A complete ``observation`` residual stamp also produces ``None``
    because observation is not a classifier facet and has no posterior of its
    own.  The legacy ``confidence`` value is never used as a fallback.
    """
    normalized = _normalize_facet_posteriors(facet_posteriors)
    if not has_complete_facet_stamp(
        types, normalized, classifier_version, tau_version,
    ):
        return None
    primary = primary_content_type(types)
    if primary == ContentType.OBSERVATION.value:
        return None
    return normalized[primary]


def _coerce_persisted_facet_posteriors(
    raw_value: Any,
) -> tuple[dict[str, float] | None, bool]:
    """Fail soft on one malformed persisted stamp at the read boundary."""
    if raw_value is None:
        return None, False
    if not isinstance(raw_value, dict):
        return None, True
    try:
        return _normalize_facet_posteriors(raw_value), False
    except (TypeError, ValueError, OverflowError):
        return None, True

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
    # `CONFLICT_WITH_CANONICAL` — retained only to read events written before
    # the SAC soft-tier removal. It was emitted by the former `flag_conflict`
    # tool, now removed; recording a memory↔canonical disagreement is done with
    # `annotate_memory` (class `conflicts_with`). No code emits this anymore;
    # the member stays so `from_dict` can still read historical events.
    CONFLICT_WITH_CANONICAL = 'conflict_with_canonical'
    # `CONFLICT_RESOLVED` — likewise retained for back-compat reading. Emitted by
    # the former `resolve_conflict` confidence-nudge tool, removed in the SAC
    # soft-tier kill (a wrong memory is now corrected with `supersede_memory`,
    # not nudged). No code emits this anymore.
    CONFLICT_RESOLVED = 'conflict_resolved'
    SYNTHESIZED = 'synthesized'
    DECAYED = 'decayed'
    EXPIRED = 'expired'
    ARCHIVED = 'archived'
    RESOLVED = 'resolved'
    BLOCKED = 'blocked'
    # Migration-specific event types — emitted by the
    # ``migrate-to-encrypted`` verb on verify-pass and verify-fail.
    # These carry a first-class enum member so the Archon reconciler
    # can match on ``event_type`` without inspecting ``metadata``.
    # The synthetic ``record_id='__migration_to_encrypted__'`` is
    # intentional — migration events are not tied to a memory record.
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
    # lifecycle_state='superseded' and a parent link; never deleted.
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


class MemoryEdgeType(str, Enum):
    COACTIVATED = 'coactivated'


TIER_DEFAULT_STRENGTH = {
    MemoryTier.SHORT: 0.55,
    MemoryTier.LONG: 0.82,
}

TIER_DEFAULT_HALF_LIFE_HOURS = {
    # Gentle rank-decay favoring recency; decay never auto-deletes (records
    # demote to DECAYED, still retrievable, and only `forget` removes them).
    # SHORT covers a multi-week follow-up, LONG stays high-ranked across
    # release cycles. APT tunes within the ceiling.
    MemoryTier.SHORT: 1080.0,
    MemoryTier.LONG: 8760.0,
}


# Type → tier auto-routing default. Types not in this mapping fall back to
# SHORT so unknown / agent-coined types decay at the same
# rate as observations. Multi-type records take the max tier across mapped
# types — durability is union-like (if any type warrants long-term storage,
# the whole record does). Caller-passed `tier=` always wins.
TYPE_TO_TIER_DEFAULT: dict[str, MemoryTier] = {
    'trap':        MemoryTier.LONG,     # failure modes are evergreen
    'decision':    MemoryTier.LONG,     # ADR-style rationale
    'constraint':  MemoryTier.LONG,     # invariants and conventions are evergreen
    'mechanism':   MemoryTier.LONG,     # architectural shape, evergreen
    'procedure':   MemoryTier.LONG,     # runbooks and operational steps, evergreen
    'observation': MemoryTier.SHORT,    # generic notes
}

# Tier ordering for max-tier resolution on multi-type records. Higher index
# = more durable. SHORT < LONG.
_TIER_RANK = {MemoryTier.SHORT: 0, MemoryTier.LONG: 1}

_LOG = logging.getLogger('daecore.memory.schema')
_READ_COERCION_LOGGED: set[str] = set()


def _emit_read_coercion(record_id: str, coerced: list[str]) -> None:
    """Surface a read-time repair of a legacy record (a retired enum value or a
    malformed ``invalid_at < valid_at`` interval, or an invalid persisted
    posterior map that `validate_record` would otherwise reject). De-duplicated
    per distinct coerced-field-set per process:
    a full-store read of thousands of legacy rows logs ONCE per KIND of repair,
    not per row — enough signal that stored fields were auto-migrated (and, on
    the JSONL backend, will persist on the next write) without flooding output.
    Telemetry only; never raises."""
    try:
        key = ','.join(sorted(coerced))
        if key in _READ_COERCION_LOGGED:
            return
        _READ_COERCION_LOGGED.add(key)
        _LOG.warning(
            'read-coercion: repaired legacy field(s) [%s] on stored record %s '
            '(and others like it); run `daecore memory reclassify --all` to re-stamp. '
            'Same-kind repairs are not re-logged this process.',
            key, record_id,
        )
    except Exception:  # noqa: BLE001 — telemetry must never break a read
        pass


def tier_for_types(types: list[str]) -> MemoryTier:
    """Resolve the auto-routed tier for a (possibly multi-valued) types list.

    Unknown / unmapped types fall back to SHORT — the floor of the 2-tier
    decay spine. Across multiple types, take the highest-rank tier so
    durability is union-like (any LONG-warranting type lifts the record).
    """
    best = MemoryTier.SHORT
    for t in types:
        candidate = TYPE_TO_TIER_DEFAULT.get(t, MemoryTier.SHORT)
        if _TIER_RANK[candidate] > _TIER_RANK[best]:
            best = candidate
    return best


TIER_CONTENT_BYTE_LIMITS = {
    MemoryTier.SHORT: 4096,
    MemoryTier.LONG: 8192,
}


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
    and a soft ranking prior, never narrowing identity. Tier is likewise
    derived metadata (classifier stamps, re-threshold passes, decay can all
    move it) and an id encoding it would orphan the record on every re-stamp.
    """
    key = normalize_content(content).lower()
    return 'mem_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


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

    Emitted by both memory backends (durable ``projection_outbox`` table on
    the encrypted store, in-memory queue on the JSONL store) and consumed by
    the projection drainer, which is deliberately duck-typed over this shape.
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
    # This trust label distinguishes server stamps from caller overrides.
    source_origin: str = 'unknown'
    # `types` is multi-valued because the routing facets (TRAP / DECISION /
    # CONSTRAINT / MECHANISM / PROCEDURE) are not
    # mutually exclusive — a single record can be both a trap and a decision.
    # `record.type` (single-value read alias) returns `types[0]` for
    # backward-compat with single-value readers (resolver, training exporter).
    # The primary read alias preserves single-value reader compatibility.
    types: list[str] = field(default_factory=lambda: ['observation'])
    # Classifier posterior for the primary stamped facet.  This is recomputed
    # in ``__post_init__`` from the complete stamp below, so callers cannot use
    # this field as a trust override. Missing/incomplete stamps and complete
    # observation-residual stamps yield None.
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
    # Drives the candidate→active promotion gate. Capped FIFO in
    # `MemoryStore.activate()` so a re-recall loop
    # cannot bloat the record. Empty list = legacy record / never recalled
    # with a query.
    distinct_recall_queries: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Multi-axis coordinate fields for the persisted record schema.
    # Stored as enum-value strings so JSONL round-trip stays native.
    content_type: str | None = None
    epistemic_class: str | None = None
    lifecycle_state: str = 'active'
    validation_status: str = 'unverified'
    action_vector: str | None = None
    memory_kind: str | None = None
    zone: str = 'unanchored'
    code_anchors: list[dict[str, Any]] = field(default_factory=list)
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    observed_at: datetime | None = None
    superseded_at: datetime | None = None
    # Classifier stamp provenance (None on records whose types were declared
    # by a caller rather than inferred). facet_posteriors carries the FULL
    # per-facet probability map so re-thresholding is a metadata operation;
    # classifier_version/tau_version pin which artifact and threshold table
    # produced the stamp. declared_types preserves the caller/legacy-declared
    # type list as provenance once a re-stamp replaces it for routing.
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
    # Number of DISTINCT origin workspaces (distinct workspace_id) that
    # independently wrote this exact content. With
    # the content-only `memory_id`, the same insight from two repos collapses
    # onto one record; this counts how many such origins corroborated it. It is
    # an OBSERVED signal only — it does NOT feed facet confidence and nothing
    # reads it for ranking yet; it is
    # available for future ranking. Min 1 (the record's own first write). The
    # set of seen origins is tracked in `metadata['corroboration_origins']`
    # (capped) so the live reinforce path increments only on a genuinely new
    # origin.
    corroboration_count: int = 1
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.strength is None:
            self.strength = TIER_DEFAULT_STRENGTH[self.tier]
        if self.base_half_life_hours is None:
            self.base_half_life_hours = TIER_DEFAULT_HALF_LIFE_HOURS[self.tier]
        self.strength = max(0.0, min(1.0, float(self.strength)))
        self.base_half_life_hours = max(1.0, float(self.base_half_life_hours))
        # Empty types list collapses to ['observation'] so downstream
        # `record.types[0]` and tier_for_types() always have a value.
        if not self.types:
            self.types = ['observation']
        self.facet_posteriors = _normalize_facet_posteriors(
            self.facet_posteriors
        )
        self.facet_confidence = derive_facet_confidence(
            self.types,
            self.facet_posteriors,
            self.classifier_version,
            self.tau_version,
        )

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
            'epistemic_class': self.epistemic_class,
            'lifecycle_state': self.lifecycle_state,
            'validation_status': self.validation_status,
            'action_vector': self.action_vector,
            'memory_kind': self.memory_kind,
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
        facet_posteriors, posteriors_coerced = _coerce_persisted_facet_posteriors(
            data.get('facet_posteriors')
        )

        # Backfill cascade for v1 records reading into the v2 schema.
        # Provenance string → EpistemicClass derivation table.
        provenance = (data.get('metadata') or {}).get('_daecore_provenance', '')
        legacy_epistemic_class = data.get('epistemic_class')
        legacy_schema = schema_version < MEMORY_SCHEMA_VERSION
        legacy_refuted = False
        if legacy_schema and (provenance == 'refuted' or legacy_epistemic_class == 'refuted'):
            # Legacy epistemic_class=refuted moves to lifecycle_state=refuted + fallback class.
            legacy_refuted = True
            epistemic_default = EpistemicClass.IMPORTED.value
        elif provenance in {member.value for member in EpistemicClass}:
            epistemic_default = provenance
        elif provenance.startswith('imported:'):
            epistemic_default = EpistemicClass.IMPORTED.value
        elif provenance == 'manual-source':
            epistemic_default = EpistemicClass.CONFIRMED.value
        elif provenance == 'user_confirmed':
            # Legacy provenance literal (the pre-rename epistemic value). A record
            # that derived its class from provenance (no explicit epistemic_class
            # field) must map to the renamed class, not fall through to the
            # fail-closed catch-all and silently drop out of the Salience floor.
            epistemic_default = EpistemicClass.CONFIRMED.value
        elif provenance == 'auto-detected':
            epistemic_default = EpistemicClass.OBSERVED_RUNTIME.value
        elif provenance.startswith('daecore_remember:'):
            epistemic_default = EpistemicClass.AGENT_AUTHORED.value
        elif provenance == 'derived_synthesis':
            epistemic_default = EpistemicClass.DERIVED_SYNTHESIS.value
        elif provenance == 'generated_synth':
            epistemic_default = EpistemicClass.GENERATED_SYNTH.value
        elif provenance == 'advisory_synth':
            epistemic_default = EpistemicClass.ADVISORY_SYNTH.value
        else:
            # Fail-closed: unrecognized provenance gets the lowest-trust class,
            # so unknown-origin records never inherit unearned trust. Normal
            # agent writes carry an explicit epistemic_class and skip this path.
            epistemic_default = EpistemicClass.DERIVED_SYNTHESIS.value

        explicit_content_type = data.get('content_type')
        content_type_str = explicit_content_type or record_types[0]
        try:
            ct_enum = ContentType(content_type_str)
        except ValueError:
            # A persisted record can carry a content_type retired by a later
            # schema (the pre-5-facet 'design' is the known case). from_dict is
            # a READ boundary — it already coerces legacy `type`/`kind` and a
            # whole legacy epistemic-class cascade above — so a single retired
            # value must never make the store unreadable: read_records()
            # deserializes EVERY row, so one bad record would poison the entire
            # store (recall, reclassify, list — all crash). Coerce to the
            # OBSERVATION residual; `reclassify --all` re-stamps it to a live
            # facet. Fresh writes never reach here (the classifier emits a valid
            # ContentType, and validate_record still enforces the enum on the
            # write path — see tests/memory/test_validation.py).
            ct_enum = ContentType.OBSERVATION
            content_type_str = ContentType.OBSERVATION.value

        action_vector_default = DEFAULT_ACTION_VECTOR.get(
            ct_enum, ActionVector.INFORM).value
        memory_kind_default = DEFAULT_MEMORY_KIND.get(ct_enum, None)
        memory_kind_default_value = (
            memory_kind_default.value if memory_kind_default else None
        )

        epistemic_class = epistemic_default if legacy_refuted else (
            data.get('epistemic_class') or epistemic_default
        )
        # Rename migration: the pre-rename 'user_confirmed' literal is no longer a
        # valid EpistemicClass value. Remap on read so stores written before the
        # rename stay readable (validate_record below would otherwise reject them);
        # records re-persist as 'confirmed' on next write.
        if epistemic_class == 'user_confirmed':
            epistemic_class = EpistemicClass.CONFIRMED.value
        if epistemic_class in {
            EpistemicClass.CANONICAL.value,
            EpistemicClass.CONFIRMED.value,
            EpistemicClass.OBSERVED_RUNTIME.value,
            EpistemicClass.EXPERTISE_CANONICAL.value,
        }:
            validation_default = ValidationStatus.EMPIRICALLY_VALIDATED.value
        else:
            validation_default = ValidationStatus.UNVERIFIED.value

        lifecycle = data.get('lifecycle_state')
        if lifecycle is None:
            lifecycle = LifecycleState.REFUTED.value if legacy_refuted else LifecycleState.ACTIVE.value

        record = cls(
            id=data['id'],
            content=data['content'],
            tier=MemoryTier(data['tier']),
            state=MemoryState(data.get('state', 'active')),
            source=data.get('source', 'agent'),
            source_origin=data.get('source_origin', 'unknown'),
            types=record_types,
            # Do not read the legacy ``confidence`` key here.  The value mixed
            # classifier evidence with trust mutations and is not migration
            # authority; __post_init__ recomputes from the complete stamp.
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
            content_type=content_type_str,
            epistemic_class=epistemic_class,
            lifecycle_state=lifecycle,
            validation_status=data.get('validation_status') or validation_default,
            action_vector=data.get('action_vector') or action_vector_default,
            memory_kind=data.get('memory_kind') or memory_kind_default_value,
            zone=data.get('zone') or 'unanchored',
            code_anchors=list(data.get('code_anchors') or []),
            valid_at=parse_time(data.get('valid_at')) if data.get('valid_at') else None,
            invalid_at=parse_time(data.get('invalid_at')) if data.get('invalid_at') else None,
            observed_at=parse_time(data.get('observed_at')) if data.get('observed_at') else parse_time(data.get('created_at')),
            superseded_at=parse_time(data.get('superseded_at')) if data.get('superseded_at') else None,
            facet_posteriors=facet_posteriors,
            classifier_version=data.get('classifier_version'),
            tau_version=data.get('tau_version'),
            declared_types=(
                list(data['declared_types'])
                if isinstance(data.get('declared_types'), list) else None
            ),
            workspace_id=data.get('workspace_id'),
            corroboration_count=max(1, int(data.get('corroboration_count', 1))),
        )
        from daecore.memory.validation import (
            coerce_record_for_read,
            validate_record,
        )
        # Read boundary: repair anything the strict validator would reject on a
        # row persisted under an older schema — a retired enum value (content_type
        # 'design' / epistemic_class 'refuted') OR a malformed temporal interval
        # (invalid_at < valid_at) — BEFORE validating, so one legacy row can't
        # make the whole store unreadable. `reclassify --all` re-stamps coerced
        # facets; the write path stays strict. `coerced` is surfaced for
        # telemetry (a silent, durably-persisted rewrite of stored fields).
        coerced = ['facet_posteriors'] if posteriors_coerced else []
        coerced.extend(coerce_record_for_read(record))
        if coerced:
            _emit_read_coercion(record.id, coerced)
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
        schema_version = int(data.get('schema_version', MEMORY_SCHEMA_VERSION))
        if schema_version > MEMORY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported memory event schema_version {schema_version}; "
                f"this runtime supports <= {MEMORY_SCHEMA_VERSION}"
            )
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
