"""Converted-native provenance is small, closed, and descriptive only.

A memory that arrived through continuity transfer keeps one bounded record of
where its wording came from. Nothing in that shape is live source authority --
no consent key, source id, path, parser, workspace, or watcher state -- and
carrying it never changes what may be done to the record.
"""
from __future__ import annotations

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.continuity_provenance import (
    CONTINUITY_NATIVE_RECORDS_KEY,
    CONTINUITY_PROVENANCE_KEY,
    CONTINUITY_TRANSFER_SUBTYPE,
    describe_continuity_provenance,
    validate_continuity_provenance,
)
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import correction_rights
from daecore.memory.records.validation import RecordValidationError, validate_record
from tests._helpers.records import make_record, source_id_fixture

GOOD = {
    'schema_version': 1,
    'kinds': ['claude-code', 'codex'],
    'first_seen_at': '2026-01-02T03:04:05Z',
    'last_seen_at': '2026-05-06T07:08:09Z',
    'combined': 3,
}


def _converted(**overrides):
    record = make_record('A memory that moved here from another device.')
    record.origin = Origin.AUTHORED
    record.origin_subtype = CONTINUITY_TRANSFER_SUBTYPE
    record.metadata = {CONTINUITY_PROVENANCE_KEY: {**GOOD, **overrides}}
    return record


def test_the_shape_is_exactly_five_bounded_fields() -> None:
    assert validate_continuity_provenance(GOOD) == GOOD
    for bad in (
        {**GOOD, 'consent_key': 'imported:codex'},
        {**GOOD, 'source_path': 'C:/old/notes.md'},
        {**GOOD, 'workspace_id': 'ws-old'},
        {key: value for key, value in GOOD.items() if key != 'combined'},
    ):
        with pytest.raises(ValueError):
            validate_continuity_provenance(bad)


@pytest.mark.parametrize('change', [
    {CONTINUITY_NATIVE_RECORDS_KEY: True},
    {CONTINUITY_NATIVE_RECORDS_KEY: 0},
    {'workspace_id': 'ws-unexplained'},
])
def test_unknown_absorption_shape_cannot_hide_later_author_work(store, canonical_store_authority, change):
    from daecore.memory.correction import (
        CorrectionDependencyError,
        revert_correction,
        supersede_record,
    )
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_revisions import reviewed_revisions

    target = store.remember('The earlier policy.').record
    winner = store.remember('The independently saved policy.', author=MemoryAuthor(workspace_id='ws-original')).record
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='An accidental correction.', author=MemoryAuthor(workspace_id='ws-correction'),
        expected_revisions=reviewed_revisions(store, target.id, winner=winner),
    ), replacement=Replacement(winner))
    store.database.commit_record_events([store.get(winner.id)], [MemoryEvent(
        record_id=winner.id, event_type=MemoryEventType.REINFORCED,
        metadata={CONTINUITY_NATIVE_RECORDS_KEY: 1, 'lifecycle_credit': False, **change},
    )])
    before = [record.to_dict() for record in store.list_records(include_inactive=True)]
    events = store.list_events()
    with pytest.raises(CorrectionDependencyError, match='provenance cannot be reconstructed'):
        revert_correction(store, correction['correction_id'])
    assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
    assert store.list_events() == events


@pytest.mark.parametrize('bad', [
    {'schema_version': 2},
    {'kinds': []},
    {'kinds': ['codex', 'claude-code']},
    {'kinds': ['codex', 'codex']},
    {'kinds': ['x' * 65]},
    {'combined': 0},
    {'combined': True},
    {'first_seen_at': '2026-05-06T07:08:09Z', 'last_seen_at': '2026-01-02T03:04:05Z'},
    {'first_seen_at': '2026-01-02T03:04:05+00:00'},
    {'first_seen_at': 'yesterday'},
])
def test_every_out_of_contract_value_is_refused(bad: dict) -> None:
    with pytest.raises(ValueError):
        validate_continuity_provenance({**GOOD, **bad})


def test_a_converted_record_validates_and_keeps_full_owned_rights() -> None:
    record = _converted()
    validate_record(record)
    assert record.is_owned is True
    assert correction_rights(origin=record.origin.value) == (True, True, True)


def test_the_producer_and_the_provenance_require_each_other() -> None:
    missing = make_record('An authored memory with no transfer provenance.')
    missing.origin_subtype = CONTINUITY_TRANSFER_SUBTYPE
    missing.metadata = {}
    with pytest.raises(RecordValidationError, match='requires its converted-native'):
        validate_record(missing)

    malformed = _converted(combined=-1)
    with pytest.raises(RecordValidationError, match='invalid continuity provenance'):
        validate_record(malformed)


def test_mirrored_memory_may_not_carry_transfer_provenance() -> None:
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY
    from daecore.memory.records.schema import MemoryRecord

    source_uid = 'native:abc'
    record = MemoryRecord(
        id=derive(EvidenceKind.IMPORTED, source_uid),
        content='A mirrored note.',
        origin=Origin.IMPORTED,
        origin_subtype='codex',
        metadata={
            IMPORTED_SOURCE_UID_KEY: source_uid,
            '_daecore_source_id': source_id_fixture(),
            CONTINUITY_PROVENANCE_KEY: GOOD,
        },
    )
    with pytest.raises(RecordValidationError, match='must not carry continuity'):
        validate_record(record)


def test_the_rendered_sentence_is_descriptive_and_names_no_source() -> None:
    converted = describe_continuity_provenance(GOOD, converted=True)
    absorbed = describe_continuity_provenance(GOOD, converted=False)

    assert 'converted from native memory on a previous device' in converted
    assert 'also carries native history from a previous device' in absorbed
    for sentence in (converted, absorbed):
        assert 'claude-code, codex' in sentence
        assert 'combined from 3 native records' in sentence
        assert 'annotated, superseded, merged, tiered, and forgotten' in sentence
        assert 'consent' not in sentence
        assert 'source' not in sentence.replace('sources', '')


def test_sightings_show_through_the_renderer_given_and_as_stored_without_one() -> None:
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    provenance = {**GOOD, 'first_seen_at': '2026-01-02T03:04:05.250000Z'}
    assert validate_continuity_provenance(provenance) == provenance
    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    assert 'first seen 2026-01-01T22:04:05-05:00, last seen 2026-05-06T02:08:09-05:00.' in (
        describe_continuity_provenance(provenance, converted=True, show=local.show))
    assert 'first seen 2026-01-02T03:04:05.250000Z, last seen 2026-05-06T07:08:09Z.' in (
        describe_continuity_provenance(provenance, converted=True))
