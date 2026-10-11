"""Schemas for generated Daecore memory records and typed lifecycle events."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from daecore.evidence_identity import (
    EvidenceKind,
    require_canonical_kind,
)
from daecore.memory.records.contracts import (
    ANNOTATIONS_STORED_CAP,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
    correction_revision_identity,
    memory_event_id,
)
from daecore.memory.records.coordinates import (
    Governance,
    Origin,
    _normalize_facet_posteriors,
    derive_facet_confidence,
    governance,
    normalize_origin_subtype,
    primary_content_type,
    validate_content_types,
)
from daecore.memory.records.lifecycle import (
    LIFECYCLE_POLICY_ID,
    Attention,
    MemoryTier,
    TierMode,
    dormancy_deadline,
    tier_for_mode,
)
from daecore.memory.records.metadata import (
    validate_annotation_change_metadata,
    validate_annotation_event_metadata,
)
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.time_utils import (
    format_time,
    utc_now,
)

# Independent payload-validator revision for record-hold revalidation. Schema
# and validator semantics move separately: a validator-only fix must still
# cause held rows to be reconsidered without pretending the payload changed.
MEMORY_RECORD_VALIDATOR_REVISION = 9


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


def _require_content_types(data: dict[str, Any]) -> list[str]:
    """Read the required, closed current-schema facet set."""

    if 'content_types' not in data:
        raise ValueError("memory record payload is missing content_types")
    return validate_content_types(data['content_types'])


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
    return workspace_origins(record.workspace_id, origins)


def workspace_origins(workspace_id, corroboration_origins) -> frozenset:
    """The same origin set for records and metadata-only read projections."""
    return frozenset({workspace_id, *(o for o in corroboration_origins or () if isinstance(o, str))})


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
    # UTF-8 is never shorter than the number of Unicode code points. Reject a
    # clearly oversized body before encoding it, so an attacker-controlled
    # multi-megabyte string cannot allocate another equally large byte buffer.
    if len(content) > max_bytes:
        raise ValueError(
            f'memory content exceeds the {max_bytes}-byte memory content limit; '
            'split it into coherent records or store it as a source document '
            'for parser-managed chunking'
        )
    content_bytes = len(content.encode('utf-8'))
    if content_bytes > max_bytes:
        raise ValueError(
            f'memory content is {content_bytes} UTF-8 bytes and exceeds the '
            f'{max_bytes}-byte memory content limit; split it into coherent '
            'records or store it as a source document for parser-managed chunking'
        )
    if not content or content.isspace():
        raise ValueError('memory content must contain non-whitespace text')
    return content


def parse_time(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not value:
        return utc_now()
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _payload_time(data: dict[str, Any], name: str, *, kind: str) -> datetime:
    """Persisted chronology must be present; creation defaults cannot repair history."""
    value = data.get(name)
    if not isinstance(value, str | datetime) or not value:
        raise ValueError(f'memory {kind} payload is missing {name}')
    return parse_time(value)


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
    # A classification stage binds the exact incarnation and content
    # revision it was queued for; publication stages carry no binding.
    incarnation_id: str | None = None
    content_revision: str | None = None


def revision_is_current(*, invalid_at, superseded_by, pending_winner_for) -> bool:
    """Current revision state, shared by records and compact metadata reads."""
    return invalid_at is None and superseded_by is None and pending_winner_for is None


def classification_eligible(record: MemoryRecord) -> bool:
    """A current or pending correction body may be stamped; a retired one may not."""
    return record.is_current or record.pending_winner_for is not None


@dataclass
class MemoryRecord:
    id: str
    content: str
    # Opaque identity of this exact stored incarnation. Content-derived
    # ``mem_`` ids intentionally repeat when a user remembers the same text
    # again; this token does not. Permanent erasure can therefore fence the
    # historical row while admitting a later, deliberate re-creation without
    # trusting wall-clock ordering.
    incarnation_id: str = field(default_factory=lambda: secrets.token_hex(32))
    origin: Origin = Origin.AUTHORED
    origin_subtype: str | None = 'agent'
    content_types: list[str] = field(default_factory=lambda: ['observation'])
    facet_confidence: float | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    linked_memory_ids: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    content_type: str | None = None
    invalid_at: datetime | None = None
    # Set while a correction's winner is minted but not yet committed.
    # A crash leaves the row unreachable rather than indistinguishable
    # from a deliberate retire, which `invalid_at` alone could not say.
    pending_winner_for: str | None = None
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
    # `remember` time from the workspace the writing request resolved to. NULL
    # when that request resolved to none — an unattributed memory is honest, an
    # invented one is not. It NEVER acts as a recall filter or ranking prior:
    # memory is exempt from the corpus workspace membership filter, local
    # boost, and foreign relevance floor. The corpus posture therefore cannot
    # change memory candidates or ordering.
    workspace_id: str | None = None
    corroboration_count: int = 1
    correction_revision_identity: str | None = None
    # Citations this owned body asserts, materialized from its
    # ``citations_changed`` events, and the opaque token of that set.
    # ``None`` for the token means the set was never changed.
    citations: list[dict[str, Any]] = field(default_factory=list)
    citations_revision: str | None = None
    # Owned-memory lifecycle materialization — projections of the single
    # event-derived lifecycle (`memory/records/lifecycle.py`), recomputed by every
    # lifecycle writer and always revalidatable against the typed events.
    # ``dormant_at`` is the exact instant dormancy takes (or took) effect;
    # attention and effective tier derive from these fields plus the clock.
    # Imported/mirrored records carry no Daecore lifecycle: all None.
    tier_mode: TierMode | None = None
    dormant_at: datetime | None = None
    auto_long_until: datetime | None = None
    dormancy_basis_event_id: str | None = None
    dormancy_basis_event_type: str | None = None
    dormancy_basis_event_at: datetime | None = None
    lifecycle_policy_id: str | None = None
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.schema_version = _require_current_schema_value(
            self.schema_version,
            kind='record',
        )
        self.origin = Origin(self.origin)
        self.origin_subtype = normalize_origin_subtype(
            self.origin,
            self.origin_subtype,
            allow_reserved=(self.origin is Origin.AUTHORED),
        )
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
        self.corroboration_count = max(1, int(self.corroboration_count))
        if self.correction_revision_identity is None:
            self.correction_revision_identity = correction_revision_identity(
                self.id,
                self.content,
            )
        if self.superseded_by is not None:
            self.invalid_at = self.invalid_at or self.updated_at
        if self.is_owned:
            # A new owned revision starts auto, effectively short, and active:
            # creation is itself the first qualifying anchor. Writers that
            # replay richer histories overwrite these defaults explicitly.
            if self.tier_mode is None:
                self.tier_mode = TierMode.AUTO
            else:
                self.tier_mode = TierMode(self.tier_mode)
            if self.dormant_at is None:
                # The same deadline `derive_lifecycle` computes from a lone
                # CREATED anchor, so a record built with an explicit pin is
                # never briefly inconsistent with its own derivation.
                self.dormant_at = self.created_at + dormancy_deadline(
                    tier_for_mode(self.tier_mode, auto_long=False),
                )
            if self.dormancy_basis_event_type is None:
                self.dormancy_basis_event_type = MemoryEventType.CREATED.value
            if self.dormancy_basis_event_at is None:
                self.dormancy_basis_event_at = self.created_at
            if self.lifecycle_policy_id is None:
                self.lifecycle_policy_id = LIFECYCLE_POLICY_ID
        else:
            # Mirrored content has no Daecore tier, attention, or lineage;
            # the external source owns its lifecycle.
            self.tier_mode = None
            self.dormant_at = None
            self.auto_long_until = None
            self.dormancy_basis_event_id = None
            self.dormancy_basis_event_type = None
            self.dormancy_basis_event_at = None
            self.lifecycle_policy_id = None

    @property
    def is_current(self) -> bool:
        # A winner minted but not yet committed has no closed interval — its
        # fence is `pending_winner_for`. It is not a current revision, and
        # nothing may serve it until the correction that mints it commits.
        return revision_is_current(invalid_at=self.invalid_at, superseded_by=self.superseded_by,
                                   pending_winner_for=self.pending_winner_for)

    @property
    def is_owned(self) -> bool:
        """Whether Daecore owns this record's lifecycle and lineage."""
        return governance(self.origin) is Governance.OWNED

    def effective_tier(self, now: datetime | None = None) -> MemoryTier | None:
        """Derived short/long tier at ``now``; None for mirrored records."""
        if self.tier_mode is None:
            return None
        at = now or utc_now()
        auto_long = self.auto_long_until is not None and at < self.auto_long_until
        return tier_for_mode(self.tier_mode, auto_long=auto_long)

    def attention_state(self, now: datetime | None = None) -> Attention | None:
        """Derived active/dormant state at ``now``; None for mirrored records."""
        if self.dormant_at is None:
            return None
        at = now or utc_now()
        return Attention.ACTIVE if at < self.dormant_at else Attention.DORMANT

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'id': self.id,
            'incarnation_id': self.incarnation_id,
            'content': self.content,
            'origin': self.origin.value,
            'origin_subtype': self.origin_subtype,
            'content_types': list(self.content_types),
            'facet_confidence': self.facet_confidence,
            'created_at': format_time(self.created_at),
            'updated_at': format_time(self.updated_at),
            'linked_memory_ids': list(self.linked_memory_ids),
            'evidence': dict(self.evidence),
            'superseded_by': self.superseded_by,
            'metadata': dict(self.metadata),
            'content_type': self.content_type,
            'invalid_at': format_time(self.invalid_at) if self.invalid_at else None,
            'pending_winner_for': self.pending_winner_for,
            'facet_posteriors': dict(self.facet_posteriors) if self.facet_posteriors else None,
            'classifier_version': self.classifier_version,
            'tau_version': self.tau_version,
            'declared_types': list(self.declared_types) if self.declared_types else None,
            'workspace_id': self.workspace_id,
            'corroboration_count': self.corroboration_count,
            'correction_revision_identity': self.correction_revision_identity,
            'citations': [dict(entry) for entry in self.citations],
            'citations_revision': self.citations_revision,
            'tier_mode': self.tier_mode.value if self.tier_mode else None,
            'dormant_at': format_time(self.dormant_at) if self.dormant_at else None,
            'auto_long_until': (
                format_time(self.auto_long_until) if self.auto_long_until else None
            ),
            'dormancy_basis_event_id': self.dormancy_basis_event_id,
            'dormancy_basis_event_type': self.dormancy_basis_event_type,
            'dormancy_basis_event_at': (
                format_time(self.dormancy_basis_event_at)
                if self.dormancy_basis_event_at
                else None
            ),
            'lifecycle_policy_id': self.lifecycle_policy_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        schema_version = _require_current_payload_schema(data, kind='record')
        content_types = _require_content_types(data)
        record = cls(
            id=data['id'],
            incarnation_id=data['incarnation_id'],
            content=data['content'],
            origin=Origin(data['origin']),
            origin_subtype=data.get('origin_subtype'),
            content_types=content_types,
            facet_confidence=(
                float(data['facet_confidence'])
                if data.get('facet_confidence') is not None else None
            ),
            created_at=_payload_time(data, 'created_at', kind='record'),
            updated_at=_payload_time(data, 'updated_at', kind='record'),
            linked_memory_ids=list(data.get('linked_memory_ids') or []),
            evidence=dict(data.get('evidence') or {}),
            superseded_by=data.get('superseded_by'),
            metadata=dict(data.get('metadata') or {}),
            content_type=data.get('content_type'),
            invalid_at=parse_time(data.get('invalid_at')) if data.get('invalid_at') else None,
            pending_winner_for=data.get('pending_winner_for'),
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
            citations=[dict(entry) for entry in (data.get('citations') or [])],
            citations_revision=data.get('citations_revision'),
            tier_mode=(
                TierMode(data['tier_mode']) if data.get('tier_mode') else None
            ),
            dormant_at=(
                parse_time(data['dormant_at']) if data.get('dormant_at') else None
            ),
            auto_long_until=(
                parse_time(data['auto_long_until'])
                if data.get('auto_long_until')
                else None
            ),
            dormancy_basis_event_id=data.get('dormancy_basis_event_id'),
            dormancy_basis_event_type=data.get('dormancy_basis_event_type'),
            dormancy_basis_event_at=(
                parse_time(data['dormancy_basis_event_at'])
                if data.get('dormancy_basis_event_at')
                else None
            ),
            lifecycle_policy_id=data.get('lifecycle_policy_id'),
            schema_version=schema_version,
        )
        from daecore.memory.records.validation import validate_record

        validate_record(record)
        return record


@dataclass
class MemoryEvent:
    record_id: str
    event_type: MemoryEventType
    created_at: datetime = field(default_factory=utc_now)
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=memory_event_id)
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.created_at, datetime):
            raise ValueError('memory event created_at must be a datetime')
        from daecore.memory.records.authoring import validate_event_attribution

        validate_event_attribution(self.metadata)
        self.schema_version = _require_current_schema_value(
            self.schema_version,
            kind='event',
        )
        self.event_type = MemoryEventType(self.event_type)
        require_canonical_kind(
            self.event_id,
            EvidenceKind.EVENT,
            operation='durable lifecycle-event storage',
        )
        require_canonical_kind(
            self.record_id,
            (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
            operation='durable lifecycle-event storage',
        )
        if 'created_pending_correction' in self.metadata:
            if (self.event_type is not MemoryEventType.CREATED
                    or type(self.metadata['created_pending_correction']) is not bool):
                raise ValueError('created_pending_correction must be a boolean on a created event')
        raw_tier_mode = self.metadata.get('tier_mode')
        if (
            self.event_type is MemoryEventType.TIER_MODE_CHANGED
            and raw_tier_mode is None
        ):
            raise ValueError('tier_mode_changed event is missing tier_mode')
        if raw_tier_mode is not None:
            TierMode(str(raw_tier_mode))
        if self.event_type is MemoryEventType.ANNOTATED:
            validate_annotation_event_metadata(self.metadata, event_id=self.event_id)
        elif self.event_type in (
            MemoryEventType.ANNOTATION_EDITED, MemoryEventType.ANNOTATION_WITHDRAWN,
        ):
            validate_annotation_change_metadata(
                self.metadata, event_id=self.event_id,
                withdrawal=self.event_type is MemoryEventType.ANNOTATION_WITHDRAWN,
            )
        elif self.event_type is MemoryEventType.CITATIONS_CHANGED:
            from daecore.memory.records.citations import validate_citations_event_metadata

            validate_citations_event_metadata(self.metadata, record_id=self.record_id)
        elif self.event_type is MemoryEventType.SUPERSEDED and 'reason_citations' in self.metadata:
            from daecore.memory.records.citations import validate_citation_entries

            validate_citation_entries(self.metadata['reason_citations'], record_id=None)
        elif self.event_type is MemoryEventType.ARRIVED:
            if set(self.metadata) != {'lifecycle_credit', 'current', 'tier_mode', 'active_annotation_ids'}:
                raise ValueError('arrived event must contain its received state and lifecycle credit')
            if any(type(self.metadata[key]) is not bool for key in ('lifecycle_credit', 'current')):
                raise ValueError('arrived current and lifecycle_credit must be booleans')
            if self.metadata['lifecycle_credit'] and not self.metadata['current']:
                raise ValueError('an inactive arrival cannot receive lifecycle credit')
            TierMode(self.metadata['tier_mode'])
            pointers = self.metadata['active_annotation_ids']
            if not isinstance(pointers, list) or len(pointers) > ANNOTATIONS_STORED_CAP:
                raise ValueError('arrived active_annotation_ids exceeds the note bound')
            for pointer in pointers:
                require_canonical_kind(pointer, EvidenceKind.EVENT, operation='arrival note membership')
            if len(set(pointers)) != len(pointers):
                raise ValueError('arrived active_annotation_ids must be unique')

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'event_id': self.event_id,
            'record_id': self.record_id,
            'event_type': self.event_type.value,
            'created_at': format_time(self.created_at),
            'reason': self.reason,
            'metadata': dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEvent:
        schema_version = _require_current_payload_schema(data, kind='event')
        if not str(data.get('event_id') or '').strip():
            raise ValueError('memory event payload is missing event_id')
        return cls(
            record_id=data['record_id'],
            event_type=MemoryEventType(data['event_type']),
            created_at=_payload_time(data, 'created_at', kind='event'),
            reason=data.get('reason'),
            metadata=dict(data.get('metadata') or {}),
            event_id=str(data['event_id']),
            schema_version=schema_version,
        )
