"""Schemas for Daecore memory records and their typed events."""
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
    DUPLICATE_ARRIVAL_OUTCOME,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
    correction_revision_identity,
    duplicate_arrival_metadata,
    is_revision_token,
    memory_event_id,
    memory_id,
)
from daecore.memory.records.coordinates import (
    Governance,
    Origin,
    governance,
    normalize_origin_subtype,
)
from daecore.memory.records.succession import SuccessionEndpoint
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.time_utils import (
    format_time,
    utc_now,
)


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
        raise ValueError(content_too_long(f'at least {len(content)}', max_bytes))
    content_bytes = len(content.encode('utf-8'))
    if content_bytes > max_bytes:
        raise ValueError(content_too_long(str(content_bytes), max_bytes))
    if not content or content.isspace():
        raise ValueError('memory content must contain non-whitespace text')
    return content


def content_too_long(size: str, max_bytes: int) -> str:
    """The refusal of a memory body over ``max_bytes``, stating its ``size`` in UTF-8 bytes."""
    return (f'memory content is {size} UTF-8 bytes and exceeds the {max_bytes}-byte memory content limit; '
            'keep the claim and its reason, and cite a document for the detail or split it into coherent records')


def memory_text_window(config):
    """How many tokens the embedding model reads from new memory text, and its passage window.

    Returns ``(count, limit)``: ``count(text)`` is the text's token count with the embedding prefix and
    special tokens, as the embedding model encodes a passage. A memory is one search passage, so text past
    the window would be cut from its meaning and from the related-memories check. Reads only the
    tokenizers setup prepared; never downloads or loads a model.
    """
    from daecore.inference.model.registry import get_embed_spec
    from daecore.inference.passage_geometry import (
        PassageGeometryError,
        prepared_retrieval_tokenizer,
    )

    try:
        tokenizer = prepared_retrieval_tokenizer(str(config.embedder_model))
    except PassageGeometryError as exc:
        raise ValueError(f'new memory text cannot be measured because {exc}; run `daecore setup` to finish '
                         'setup, or `daecore update --models` to repair the models') from exc
    spec = get_embed_spec(str(config.embedder_model))
    if spec is None:
        raise ValueError(f'the embedding model {config.embedder_model!r} is not registered by this release')
    return (lambda text: len(tokenizer.encode(spec.document_prefix + text))), spec.max_seq_len


def content_over_window(tokens: int, limit: int) -> str:
    """The refusal of new memory text longer than one search passage."""
    return (f'memory content is {tokens} tokens and exceeds the {limit}-token limit of one search passage; '
            'save one memory for each claim, and cite a document for the detail')


def validate_new_memory_text(content: str, *, config, held=None) -> str:
    """Return memory text as given, or refuse it: new text fits one search passage (``memory_text_window``).
    Text a stored memory already holds, which ``held`` answers for a memory id, is no new text: an exact
    repeat or a readoption of a longer memory saved before the limit is accepted up to the store's ceiling."""
    content = validate_memory_content(content)
    count, limit = memory_text_window(config)
    tokens = count(content)
    if tokens > limit and (held is None or not held(memory_id(content))):
        raise ValueError(content_over_window(tokens, limit))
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


def revision_is_current(*, invalid_at, superseded_by, pending_winner_for) -> bool:
    """Current revision state, shared by records and compact metadata reads."""
    return invalid_at is None and superseded_by is None and pending_winner_for is None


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
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    evidence: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    succession: SuccessionEndpoint | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    invalid_at: datetime | None = None
    # The exact correction currently closing this record. Dates and repeated
    # content IDs cannot distinguish successive decisions about the same memory.
    closed_by: str | None = None
    # Set while a correction's winner is minted but not yet committed.
    # A crash leaves the row unreachable rather than indistinguishable
    # from a deliberate retire, which `invalid_at` alone could not say.
    pending_winner_for: str | None = None
    # Origin workspace (ws-<base32>) the memory was written under, stamped at
    # `remember` time from the workspace the writing request resolved to. NULL
    # when that request resolved to none — an unattributed memory is honest, an
    # invented one is not. It NEVER acts as a recall filter or ranking prior:
    # memory is exempt from the corpus workspace membership filter, local
    # boost, and foreign relevance floor. The corpus posture therefore cannot
    # change memory candidates or ordering.
    workspace_id: str | None = None
    correction_revision_identity: str | None = None
    # Citations this owned body asserts, materialized from its
    # ``citations_changed`` events, and the opaque token of that set.
    # ``None`` for the token means the set was never changed.
    citations: list[dict[str, Any]] = field(default_factory=list)
    citations_revision: str | None = None
    schema_version: int = MEMORY_SCHEMA_VERSION

    # Read with the body from correction history. A decision captures its participants' prior values.
    linked_memory_ids: list[str] = field(default_factory=list, init=False, repr=False, compare=False)
    correction_dates: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)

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
        if self.correction_revision_identity is None:
            self.correction_revision_identity = correction_revision_identity(
                self.id,
                self.content,
            )
        if self.superseded_by is not None:
            self.invalid_at = self.invalid_at or self.updated_at

    @property
    def is_current(self) -> bool:
        # A winner minted but not yet committed has no closed interval — its
        # fence is `pending_winner_for`. It is not a current revision, and
        # nothing may serve it until the correction that mints it commits.
        return revision_is_current(invalid_at=self.invalid_at, superseded_by=self.superseded_by,
                                   pending_winner_for=self.pending_winner_for)

    @property
    def is_owned(self) -> bool:
        """Whether this is saved memory, whose lineage Daecore owns, rather than a mirrored import."""
        return governance(self.origin) is Governance.OWNED

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'id': self.id,
            'incarnation_id': self.incarnation_id,
            'content': self.content,
            'origin': self.origin.value,
            'origin_subtype': self.origin_subtype,
            'created_at': format_time(self.created_at),
            'updated_at': format_time(self.updated_at),
            'evidence': dict(self.evidence),
            'superseded_by': self.superseded_by,
            'succession': self.succession.to_dict() if self.succession is not None else None,
            'metadata': dict(self.metadata),
            'invalid_at': format_time(self.invalid_at) if self.invalid_at else None,
            'closed_by': self.closed_by,
            'pending_winner_for': self.pending_winner_for,
            'workspace_id': self.workspace_id,
            'correction_revision_identity': self.correction_revision_identity,
            'citations': [dict(entry) for entry in self.citations],
            'citations_revision': self.citations_revision,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        schema_version = _require_current_payload_schema(data, kind='record')
        if 'linked_memory_ids' in data:
            raise ValueError('replacement links belong to correction history')
        if 'closed_by' not in data:
            raise ValueError('memory record payload is missing closed_by')
        if 'succession' not in data:
            raise ValueError('memory record payload is missing succession')
        closed_by = data['closed_by']
        if closed_by is not None and not data.get('invalid_at'):
            raise ValueError('a closed_by correction requires its recorded retirement time')
        record = cls(
            id=data['id'],
            incarnation_id=data['incarnation_id'],
            content=data['content'],
            origin=Origin(data['origin']),
            origin_subtype=data.get('origin_subtype'),
            created_at=_payload_time(data, 'created_at', kind='record'),
            updated_at=_payload_time(data, 'updated_at', kind='record'),
            evidence=dict(data.get('evidence') or {}),
            superseded_by=data.get('superseded_by'),
            succession=(SuccessionEndpoint.from_dict(data['succession'])
                        if data['succession'] is not None else None),
            metadata=dict(data.get('metadata') or {}),
            invalid_at=parse_time(data.get('invalid_at')) if data.get('invalid_at') else None,
            closed_by=closed_by,
            pending_winner_for=data.get('pending_winner_for'),
            workspace_id=data.get('workspace_id'),
            correction_revision_identity=data.get('correction_revision_identity'),
            citations=[dict(entry) for entry in (data.get('citations') or [])],
            citations_revision=data.get('citations_revision'),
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

    @classmethod
    def duplicate_arrival(cls, record_id: str, *, export_id: str, device: str, at: datetime) -> MemoryEvent:
        """An export offered wording kept on this device. This history is no new assertion."""
        return cls(record_id, MemoryEventType.REINFORCED, created_at=at,
                   metadata={'outcome': DUPLICATE_ARRIVAL_OUTCOME, 'import_id': export_id, 'from': device})

    @property
    def is_duplicate_arrival(self) -> bool:
        return duplicate_arrival_metadata(self.event_type, self.metadata)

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
        self._validate_participation()
        if self.metadata.get('outcome') == DUPLICATE_ARRIVAL_OUTCOME:
            if (not self.is_duplicate_arrival or self.metadata.keys() != {'outcome', 'import_id', 'from'}
                    or not isinstance(self.metadata['from'], str)
                    or not self.metadata['from'] or not is_revision_token(self.metadata['import_id'])):
                raise ValueError('a duplicate arrival requires an export identity and a device')
        require_canonical_kind(
            self.event_id,
            EvidenceKind.EVENT,
            operation='durable memory-event storage',
        )
        require_canonical_kind(
            self.record_id,
            (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
            operation='durable memory-event storage',
        )
        if 'created_pending_correction' in self.metadata:
            if (self.event_type is not MemoryEventType.CREATED
                    or type(self.metadata['created_pending_correction']) is not bool):
                raise ValueError('created_pending_correction must be a boolean on a created event')
        if self.event_type is MemoryEventType.CITATIONS_CHANGED:
            from daecore.memory.records.citation_validation import validate_citations_event_metadata

            validate_citations_event_metadata(self.metadata, record_id=self.record_id)
        elif self.event_type is MemoryEventType.ARRIVED:
            from daecore.memory.records.contracts import ANNOTATIONS_CAP

            if set(self.metadata) != {'current', 'carried_notes'}:
                raise ValueError('arrived event must contain its received state and carried notes')
            if type(self.metadata['current']) is not bool:
                raise ValueError('arrived current must be a boolean')
            carried = self.metadata['carried_notes']
            if (not isinstance(carried, list) or len(carried) > ANNOTATIONS_CAP
                    or not all(is_revision_token(item) for item in carried) or carried != sorted(set(carried))):
                raise ValueError('arrived carried_notes must be sorted, distinct note revisions')

    def _validate_participation(self) -> None:
        if self.event_type is MemoryEventType.READOPTED:
            if self.reason is not None or self.metadata:
                raise ValueError('readoption facts belong to its decision')
        elif self.event_type in (MemoryEventType.CORRECTION_PARTICIPANT, MemoryEventType.SUPERSEDED,
                                 MemoryEventType.CANCELED_CORRECTION, MemoryEventType.CORRECTION_REVERTED):
            if self.reason is not None or self.metadata:
                raise ValueError('participation is recorded by the decision slot and carries no reason or metadata')

    def to_dict(self) -> dict[str, Any]:
        # Writers can amend events before committing them. A participation entry must still contain only a reference.
        self._validate_participation()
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
