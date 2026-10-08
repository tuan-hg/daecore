"""Behavioural tests for validate_record cross-field schema enforcement."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.evidence_identity import abbreviate
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    TierMode,
)
from daecore.memory.records.validation import RecordValidationError, validate_record
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import evt_ref, imp_ref, mem_ref
from tests._helpers.records import make_record, source_id_fixture


def _base() -> MemoryRecord:
    return make_record(
        'c', tier_mode=TierMode.PINNED_LONG, content_types=['trap'],
    )


def test_valid_record_passes() -> None:
    validate_record(_base())  # no raise


@pytest.mark.parametrize('field', ['created_at', 'updated_at'])
@pytest.mark.parametrize('value', [None, '', False])
def test_persisted_record_dates_cannot_default_to_the_read_time(field, value):
    payload = _base().to_dict()
    payload[field] = value
    with pytest.raises(ValueError, match=field):
        MemoryRecord.from_dict(payload)


def test_record_metadata_is_a_required_object() -> None:
    rec = _base()
    rec.metadata = None  # type: ignore[assignment] - exercise the runtime boundary

    with pytest.raises(RecordValidationError, match='metadata must be an object'):
        validate_record(rec)


@pytest.mark.parametrize('key', ['annotations', 'annotations_stale'])
def test_annotation_storage_has_one_closed_additive_note_shape(key: str) -> None:
    rec = _base()
    rec.metadata[key] = [make_annotation(
        'Additional context without rewriting the memory.', event_id=evt_ref('annotation'),
        at='2026-08-29T00:00:00Z',
    )]
    validate_record(rec)

    rec.metadata[key][0]['class'] = 'confirmed'
    with pytest.raises(RecordValidationError, match='exactly event_id'):
        validate_record(rec)


@pytest.mark.parametrize(
    'timestamp',
    ['', '   ', 'not-a-time', '2026-08-29T00:00:00', '2026-08-29T00:00:00+00:00'],
)
def test_annotation_storage_requires_a_canonical_timestamp(timestamp: str) -> None:
    rec = _base()
    rec.metadata['annotations'] = [make_annotation(
        'Additional context without rewriting the memory.', event_id=evt_ref('annotation'), at=timestamp,
    )]

    with pytest.raises(RecordValidationError, match='timestamp'):
        validate_record(rec)


def test_annotation_storage_rejects_duplicate_event_links_across_collections() -> None:
    note = make_annotation(
        'Additional context without rewriting the memory.', event_id=evt_ref('annotation'),
        at='2026-08-29T00:00:00Z',
    )
    rec = _base()
    rec.metadata['annotations'] = [dict(note)]
    rec.metadata['annotations_stale'] = [dict(note)]

    with pytest.raises(RecordValidationError, match='more than once'):
        validate_record(rec)


def test_annotated_event_refuses_the_retired_classified_shape() -> None:
    with pytest.raises(ValueError, match='exactly content'):
        MemoryEvent(
            record_id=mem_ref('annotated'),
            event_type=MemoryEventType.ANNOTATED,
            metadata={
                'annotation_class': 'confirmed',
                'content': 'Checked.',
                'citations': [],
                'revision': 'a' * 32,
                'client': 'test',
                'model': None,
                'session': None,
            },
        )


def test_annotated_event_revision_must_derive_from_its_own_event() -> None:
    with pytest.raises(ValueError, match='derive from its own event'):
        MemoryEvent(
            record_id=mem_ref('annotated'),
            event_type=MemoryEventType.ANNOTATED,
            metadata={
                'content': 'Checked.',
                'citations': [],
                'revision': 'a' * 32,
                'client': 'test',
                'model': None,
                'session': None,
            },
        )

def test_unknown_content_type_raises() -> None:
    rec = _base()
    rec.content_type = 'unknown_type'
    with pytest.raises(RecordValidationError, match='ContentType'):
        validate_record(rec)


def test_unknown_tier_mode_raises() -> None:
    # Attention is no longer a stored field to validate; the stored lifecycle
    # input is the tier MODE, and an unrecognized one must fail loud rather
    # than derive a tier from a token nothing owns.
    rec = _base()
    rec.tier_mode = 'limbo'
    with pytest.raises(RecordValidationError, match='TierMode'):
        validate_record(rec)


def test_owned_memory_requires_its_materialized_lifecycle() -> None:
    for field_name in (
        'dormant_at',
        'dormancy_basis_event_type',
        'dormancy_basis_event_at',
        'lifecycle_policy_id',
    ):
        rec = _base()
        assert rec.is_owned
        setattr(rec, field_name, None)
        with pytest.raises(RecordValidationError, match='owned memory requires'):
            validate_record(rec)


def test_unknown_origin_raises() -> None:
    rec = _base()
    rec.origin = 'summoned'
    with pytest.raises(RecordValidationError, match='Origin'):
        validate_record(rec)


def test_open_origin_without_subtype_raises() -> None:
    # authored / imported are open-subtype origins; a null subtype is invalid.
    rec = _base()
    rec.origin_subtype = None
    with pytest.raises(RecordValidationError, match='subtype'):
        validate_record(rec)


def test_declared_origin_with_subtype_raises() -> None:
    # The pairing rule from the other side: declared carries no subtype.
    rec = _base()
    rec.origin = Origin.DECLARED
    rec.origin_subtype = 'claude'
    with pytest.raises(RecordValidationError, match='subtype'):
        validate_record(rec)


def test_corpus_origins_never_enter_the_canonical_memory_store() -> None:
    for origin, subtype in (
        (Origin.DECLARED, None),
        (Origin.DISCOVERED, 'cascade'),
    ):
        rec = _base()
        rec.origin = origin
        rec.origin_subtype = subtype
        with pytest.raises(RecordValidationError, match='corpus projection'):
            validate_record(rec)


def test_types_outside_routing_facets_raise() -> None:
    # Construction folds/diverts unknown declared labels, so only a direct
    # mutation can produce a non-facet routing list — validation rejects it.
    rec = _base()
    rec.content_types = ['nonsense']
    with pytest.raises(RecordValidationError, match='routing facets'):
        validate_record(rec)


def test_facet_confidence_must_match_the_stamp() -> None:
    # facet_confidence is derived classifier metadata; a free-standing value
    # with no complete stamp behind it is rejected.
    rec = _base()
    rec.facet_confidence = 0.9
    with pytest.raises(RecordValidationError, match='facet_confidence'):
        validate_record(rec)


def test_payload_dates_alone_do_not_reject_a_transferred_retirement() -> None:
    rec = _base()
    rec.created_at = datetime(2026, 5, 1, tzinfo=UTC)
    rec.invalid_at = datetime(2026, 4, 1, tzinfo=UTC)
    # Receipt can precede a preserved foreign creation date. The real local
    # write fence is exercised in test_write_chronology; a payload has no
    # event history from which to infer an installation's clock boundary.
    validate_record(rec)


def test_invalid_at_equal_to_created_at_is_valid() -> None:
    # A revision closed at the instant it opened is an empty but legal
    # interval: [t, t) contains no instant, so nothing ever reads it as live.
    rec = _base()
    rec.invalid_at = rec.created_at
    validate_record(rec)  # no raise


@pytest.mark.parametrize('closed_by', ['invalid_at', 'superseded_by'])
def test_pending_winner_cannot_also_be_closed_or_superseded(closed_by: str) -> None:
    rec = _base()
    rec.pending_winner_for = mem_ref('correction-target')
    validate_record(rec)
    setattr(rec, closed_by, rec.created_at if closed_by == 'invalid_at' else mem_ref('winner'))
    with pytest.raises(RecordValidationError, match='pending correction winner'):
        validate_record(rec)


def test_correction_revision_identity_must_be_sha256_hex() -> None:
    rec = _base()
    rec.correction_revision_identity = 'not-a-digest'
    with pytest.raises(RecordValidationError, match='correction_revision_identity'):
        validate_record(rec)


def test_every_direct_record_reference_is_full_width_and_correctly_typed() -> None:
    rec = _base()
    rec.linked_memory_ids = [abbreviate(mem_ref('linked'))]
    with pytest.raises(RecordValidationError, match='abbreviation'):
        validate_record(rec)


def test_authored_identity_must_match_the_exact_content() -> None:
    rec = _base()
    rec.content = 'different content under the original identity'

    with pytest.raises(RecordValidationError, match='record identity must derive'):
        validate_record(rec)


def test_imported_identity_requires_and_matches_its_source_identity() -> None:
    rec = make_record('source-owned text', origin=Origin.IMPORTED, origin_subtype='claude')
    del rec.metadata[IMPORTED_SOURCE_UID_KEY]
    with pytest.raises(RecordValidationError, match='requires the source identity'):
        validate_record(rec)

    rec = make_record('source-owned text', origin=Origin.IMPORTED, origin_subtype='claude')
    rec.metadata[IMPORTED_SOURCE_UID_KEY] = 'a different source identity'
    with pytest.raises(RecordValidationError, match='record identity must derive'):
        validate_record(rec)

    rec = make_record('source-owned text', origin=Origin.IMPORTED, origin_subtype='claude')
    rec.metadata[IMPORTED_SOURCE_UID_KEY] = (
        ' ' + rec.metadata[IMPORTED_SOURCE_UID_KEY]
    )
    with pytest.raises(RecordValidationError, match='surrounding whitespace'):
        validate_record(rec)

    for value in (None, '', 'imported:codex', 'src_' + 'g' * 32):
        rec = make_record('source-owned text', origin=Origin.IMPORTED, origin_subtype='codex')
        rec.metadata['_daecore_source_id'] = value
        with pytest.raises(RecordValidationError, match='locally minted source identity'):
            validate_record(rec)

    rec = _base()
    rec.superseded_by = imp_ref('source-owned-winner')
    with pytest.raises(RecordValidationError, match='accepts mem_'):
        validate_record(rec)

    rec = _base()
    rec.dormancy_basis_event_id = abbreviate(evt_ref('basis'))
    with pytest.raises(RecordValidationError, match='abbreviation'):
        validate_record(rec)


def test_null_optional_fields_are_valid() -> None:
    # Nullable fields in the current record contract.
    rec = _base()
    rec.invalid_at = None
    rec.facet_posteriors = None
    rec.classifier_version = None
    rec.tau_version = None
    rec.declared_types = None
    rec.workspace_id = None
    rec.last_activated_at = None
    validate_record(rec)  # no raise — optional fields permitted nullable


def test_alternate_phrasings_are_bounded_distinct_wordings() -> None:
    from daecore.memory.records.contracts import ALTERNATE_PHRASINGS_CAP, ALTERNATE_PHRASINGS_KEY

    rec = _base()
    rec.metadata[ALTERNATE_PHRASINGS_KEY] = ['C', ' c ']
    validate_record(rec)

    for bad, message in (
        ('not a list', 'must be a list'),
        ([''], 'non-empty strings'),
        ([{'nested': 'junk'}], 'non-empty strings'),
        (['same', 'same'], 'distinct wordings'),
        (['c'], 'distinct wordings'),
        (['x' * (200 * 1024 + 1)], 'content limit'),
        ([f'wording {index}' for index in range(ALTERNATE_PHRASINGS_CAP + 1)], 'at most'),
    ):
        rec.metadata[ALTERNATE_PHRASINGS_KEY] = bad
        with pytest.raises(RecordValidationError, match=message):
            validate_record(rec)


def test_mirrored_memory_never_carries_alternate_phrasings() -> None:
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.records.contracts import ALTERNATE_PHRASINGS_KEY

    uid = 'native:abc'
    at = datetime(2026, 6, 1, tzinfo=UTC)
    rec = MemoryRecord(
        id=derive(EvidenceKind.IMPORTED, uid),
        content='Mirrored.',
        origin=Origin.IMPORTED,
        origin_subtype='codex',
        content_types=['observation'],
        metadata={IMPORTED_SOURCE_UID_KEY: uid, '_daecore_source_id': source_id_fixture()},
        created_at=at,
        updated_at=at,
    )
    validate_record(rec)

    rec.metadata[ALTERNATE_PHRASINGS_KEY] = ['mirrored.']
    with pytest.raises(RecordValidationError, match='alternate phrasings'):
        validate_record(rec)
