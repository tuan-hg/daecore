"""Strict validation for the current generated-memory record schema."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from daecore.evidence_identity import (
    EvidenceIdentityError,
    EvidenceKind,
    derive,
    require_canonical_kind,
)
from daecore.memory.records.citations import (
    validate_citation_entries,
    validate_citations_revision,
)
from daecore.memory.records.continuity_provenance import (
    CONTINUITY_PROVENANCE_KEY,
    CONTINUITY_TRANSFER_SUBTYPE,
    validate_continuity_provenance,
)
from daecore.memory.records.contracts import (
    ALTERNATE_PHRASINGS_KEY,
    MemoryEventType,
    correction_revision_identity,
    memory_id,
)
from daecore.memory.records.coordinates import (
    Origin,
    TierMode,
    normalize_origin_subtype,
)
from daecore.memory.records.lifecycle import LIFECYCLE_POLICY_ID
from daecore.memory.records.metadata import (
    validate_alternate_phrasings,
    validate_annotation_collections,
)
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY
from daecore.memory.records.succession import SuccessionEndpoint

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord


class RecordValidationError(ValueError):
    """A current record violates a durable coordinate invariant."""


class RecordIdentityMismatchError(RecordValidationError):
    """A record's typed identity does not match its authoritative preimage."""


def validate_record(record: MemoryRecord) -> None:
    """Validate one current record without coercion or legacy fallbacks."""

    if re.fullmatch(r'[0-9a-f]{64}', str(record.incarnation_id)) is None:
        raise RecordValidationError(
            'incarnation_id must be a 256-bit lowercase hexadecimal token'
        )

    try:
        origin = Origin(record.origin)
        normalize_origin_subtype(
            origin,
            record.origin_subtype,
            allow_reserved=(origin is Origin.AUTHORED),
        )
    except ValueError as exc:
        raise RecordValidationError(str(exc)) from exc
    # Creation may carry a different installation's clock. Local chronology
    # is fenced against retained events and receipt by require_write_time;
    # the two payload dates alone cannot validate a transferred retirement.
    if record.pending_winner_for is not None and (
        record.invalid_at is not None or record.superseded_by is not None
    ):
        raise RecordValidationError(
            'a pending correction winner cannot be closed or superseded'
        )
    if record.pending_winner_for is not None:
        require_canonical_kind(record.pending_winner_for, EvidenceKind.MEMORY,
                               operation='pending correction winner')
        if origin is not Origin.AUTHORED or record.pending_winner_for == record.id:
            raise RecordValidationError('a pending winner must be owned and name another memory')
    if record.closed_by is not None:
        try:
            require_canonical_kind(record.closed_by, EvidenceKind.CORRECTION, operation='effective correction ownership')
        except EvidenceIdentityError as exc:
            raise RecordValidationError(str(exc)) from exc
        if origin is not Origin.AUTHORED or record.invalid_at is None or record.pending_winner_for is not None:
            raise RecordValidationError('only a retired owned record can have a closing correction')
    if record.is_owned and record.invalid_at is not None and record.succession is None:
        raise RecordValidationError('a closed owned memory requires its surviving succession state')
    if record.succession is not None:
        route = record.succession
        if (not isinstance(route, SuccessionEndpoint) or not record.is_owned or record.invalid_at is None
                or record.pending_winner_for is not None or route.target_id != record.superseded_by
                or route.target_id == record.id):
            raise RecordValidationError('the surviving succession disagrees with the retained retirement')
    if re.fullmatch(r'[0-9a-f]{64}', str(record.correction_revision_identity or '')) is None:
        raise RecordValidationError(
            'correction_revision_identity must be a SHA-256 hex digest'
        )
    if origin is Origin.AUTHORED:
        expected_kind = EvidenceKind.MEMORY
    elif origin is Origin.IMPORTED:
        expected_kind = EvidenceKind.IMPORTED
    else:
        raise RecordValidationError(
            f'{origin.value} evidence belongs in the corpus projection, not '
            'the canonical memory store'
        )
    try:
        require_canonical_kind(
            record.id,
            expected_kind,
            operation='canonical memory storage',
        )
    except EvidenceIdentityError as exc:
        raise RecordValidationError(str(exc)) from exc
    if origin is Origin.AUTHORED:
        expected_id = memory_id(record.content)
    else:
        source_uid = record.metadata.get(IMPORTED_SOURCE_UID_KEY)
        if not isinstance(source_uid, str) or not source_uid.strip():
            raise RecordValidationError(
                'imported memory requires the source identity that minted it'
            )
        if source_uid != source_uid.strip():
            raise RecordValidationError(
                'imported memory source identity must not have surrounding whitespace'
            )
        expected_id = derive(EvidenceKind.IMPORTED, source_uid)
    if record.id != expected_id:
        raise RecordIdentityMismatchError(
            'record identity must derive from its canonical content or imported '
            'source identity'
        )
    if origin is Origin.IMPORTED:
        from daecore.memory.records.origin_rights import (
            SOURCE_ID_KEY,
            mirrored_header_length,
        )
        from daecore.source_identity import is_native_source_id

        if not is_native_source_id(record.metadata.get(SOURCE_ID_KEY)):
            raise RecordValidationError('imported memory requires its locally minted source identity')
        try:
            mirrored_header_length(record)
        except ValueError as exc:
            raise RecordValidationError(str(exc)) from exc
    expected_revision = correction_revision_identity(record.id, record.content)
    if record.correction_revision_identity != expected_revision:
        raise RecordValidationError(
            'correction_revision_identity must derive from this exact record '
            'identity and content'
        )
    try:
        for linked in record.linked_memory_ids:
            require_canonical_kind(
                linked,
                (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
                operation='durable linked-memory storage',
            )
        if record.superseded_by is not None:
            require_canonical_kind(
                record.superseded_by,
                EvidenceKind.MEMORY,
                operation='durable supersession storage',
            )
        if record.dormancy_basis_event_id is not None:
            require_canonical_kind(
                record.dormancy_basis_event_id,
                EvidenceKind.EVENT,
                operation='durable lifecycle materialization',
            )
    except EvidenceIdentityError as exc:
        raise RecordValidationError(str(exc)) from exc
    if record.is_owned:
        try:
            TierMode(record.tier_mode)
        except ValueError as exc:
            raise RecordValidationError(str(exc)) from exc
        if record.dormant_at is None:
            raise RecordValidationError(
                'owned memory requires a materialized dormancy deadline'
            )
        if not record.dormancy_basis_event_type:
            raise RecordValidationError(
                'owned memory requires its dormancy basis event type'
            )
        try:
            MemoryEventType(record.dormancy_basis_event_type)
        except ValueError as exc:
            raise RecordValidationError(
                'owned memory dormancy basis must name a current event type'
            ) from exc
        if record.dormancy_basis_event_at is None:
            raise RecordValidationError(
                'owned memory requires its dormancy basis event timestamp'
            )
        if record.lifecycle_policy_id != LIFECYCLE_POLICY_ID:
            raise RecordValidationError(
                'owned memory requires the current lifecycle policy identity '
                f'{LIFECYCLE_POLICY_ID!r}'
            )
    else:
        # Mirrored content carries no Daecore lifecycle; the schema layer
        # strips these on construction, so any survivor is a producer bug.
        for field_name in (
            'tier_mode',
            'dormant_at',
            'auto_long_until',
            'dormancy_basis_event_id',
            'dormancy_basis_event_type',
            'dormancy_basis_event_at',
            'lifecycle_policy_id',
        ):
            if getattr(record, field_name) is not None:
                raise RecordValidationError(
                    'mirrored memory must not carry owned lifecycle field '
                    f'{field_name!r}'
                )
        if record.metadata.get(ALTERNATE_PHRASINGS_KEY):
            # Phrasings record suppressed owned writes and folded native
            # duplicates; a mirror has neither, so a survivor is a producer bug.
            raise RecordValidationError('mirrored memory must not carry alternate phrasings')
    # Deserialization normalizes an absent/null metadata field to ``{}``.
    # Inside the durable record contract, metadata itself is always an object;
    # accepting None only here would fail later at serialization.
    try:
        validate_annotation_collections(record.metadata)
    except (TypeError, ValueError) as exc:
        raise RecordValidationError(f'invalid annotation metadata: {exc}') from exc
    try:
        validate_citation_entries(record.citations, record_id=record.id)
        validate_citations_revision(record.citations_revision)
    except (TypeError, ValueError, EvidenceIdentityError) as exc:
        raise RecordValidationError(f'invalid citations: {exc}') from exc
    if not record.is_owned and (record.citations or record.citations_revision is not None):
        raise RecordValidationError('mirrored memory cannot assert citations')
    try:
        validate_alternate_phrasings(record.metadata, content=record.content)
    except (TypeError, ValueError) as exc:
        raise RecordValidationError(f'invalid alternate phrasings: {exc}') from exc
    _validate_continuity_fields(record)


def _validate_continuity_fields(record: MemoryRecord) -> None:
    """Keep converted-native provenance closed, bounded, and owned-only.

    A record written by continuity transfer must carry exactly one bounded
    description of the native memory it came from, and no other origin may
    borrow that producer identity. A pre-existing owned record that merely
    absorbed native duplicates keeps its own producer and carries the same
    bounded description.
    """

    provenance = record.metadata.get(CONTINUITY_PROVENANCE_KEY)
    converted = record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE
    if converted and not record.is_owned:
        raise RecordValidationError(
            'only owned memory may carry the continuity-transfer producer'
        )
    if converted and provenance is None:
        raise RecordValidationError(
            'continuity-transfer memory requires its converted-native provenance'
        )
    if provenance is None:
        return
    if not record.is_owned:
        raise RecordValidationError(
            'mirrored memory must not carry continuity-transfer provenance'
        )
    try:
        validate_continuity_provenance(provenance)
    except (TypeError, ValueError) as exc:
        raise RecordValidationError(f'invalid continuity provenance: {exc}') from exc


__all__ = [
    'RecordIdentityMismatchError',
    'RecordValidationError',
    'validate_record',
]
