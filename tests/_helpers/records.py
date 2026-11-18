"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Any

from daecore.memory.records.contracts import (
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY, SOURCE_ID_KEY
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.memory.records.succession import TERMINAL_SUCCESSION, SuccessionEndpoint
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import imp_ref


def source_id_fixture(consent_key: str = 'imported:codex') -> str:
    """A synthetic local identity shared by a record and its consent fixture.

    Production identities are random and persisted by discovery; tests of
    that handoff must use the real producer instead of this constructor.
    """
    return 'src_' + hashlib.sha256(('test-source:' + consent_key).encode()).hexdigest()[:32]


def make_record(
    content: str = "a durable observation",
    *,
    successor: MemoryRecord | None = None,
    **overrides: Any,
) -> MemoryRecord:
    """Build one valid current-schema record; ``overrides`` set any field.

    Tier and attention are derived, so construction stamps the deadlines the
    derivation would. A test that needs a long record sets ``auto_long_until``
    in the future through ``overrides``; a dormant one sets ``dormant_at`` in
    the past.
    """

    if successor is not None:
        overrides['superseded_by'] = successor.id
        overrides['succession'] = SuccessionEndpoint('successor', successor.id, successor.incarnation_id)
    origin = overrides.get('origin')
    imported = getattr(origin, 'value', origin) == 'imported'
    if imported:
        metadata = dict(overrides.pop('metadata', {}) or {})
        metadata.setdefault(
            IMPORTED_SOURCE_UID_KEY,
            f'daecore.test-fixture/imp/{content}',
        )
        metadata.setdefault(
            '_daecore_source_consent_key',
            'imported:codex',
        )
        metadata.setdefault('_daecore_source_kind', 'codex')
        metadata.setdefault(SOURCE_ID_KEY, source_id_fixture(metadata['_daecore_source_consent_key']))
        # Every real mirror carries the hash of the passage it reflects; a
        # citation to a mirror binds it, so a fixture without one is a state
        # the importer cannot produce.
        metadata.setdefault(
            '_daecore_chunk_hash',
            'sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest(),
        )
        overrides['metadata'] = metadata
    default_id = (
        imp_ref(content)
        if imported
        else memory_id(content)
    )
    if not imported and overrides.get('invalid_at') is not None and overrides.get('superseded_by') is None:
        overrides.setdefault('succession', TERMINAL_SUCCESSION)
    return MemoryRecord(
        id=overrides.pop("id", default_id),
        content=content,
        **overrides,
    )


def make_arrival_event(record: MemoryRecord, *, at: datetime | None = None) -> MemoryEvent:
    """An arrival with the memory's received state, as a destination records it."""
    from daecore.memory.records.annotations import active_annotations

    return MemoryEvent(record_id=record.id, event_type=MemoryEventType.ARRIVED, created_at=at or record.created_at,
                       metadata={'current': record.is_current, 'lifecycle_credit': record.is_current,
                                 'tier_mode': record.tier_mode.value,
                                 'carried_notes': sorted(note['revision'] for note in active_annotations(record))})


def make_created_event(
    record_id: str,
    *,
    at: datetime | None = None,
    reason: str = 'seeded',
) -> MemoryEvent:
    """Build the creation event paired with an exact test record."""
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.CREATED,
        created_at=at or utc_now(),
        reason=reason,
    )


def remember_long(store, content: str, *, now=None, **kwargs):
    """Create through ``remember``, then earn long retention the product's way.

    Automatic promotion needs credited top-rank deliveries on
    ``AUTO_PROMOTION_DISTINCT_DATES`` distinct UTC days, so the record is
    written before the first one and the last one lands at ``now``.
    """
    from daecore.memory.records.lifecycle import AUTO_PROMOTION_DISTINCT_DATES
    from daecore.time_utils import format_time

    now = now or utc_now()
    first = now - timedelta(days=AUTO_PROMOTION_DISTINCT_DATES - 1)
    record = store.remember(content, now=first - timedelta(hours=1), **kwargs).record
    for day in range(AUTO_PROMOTION_DISTINCT_DATES):
        at = first + timedelta(days=day)
        occurrence_id = f'promotion-{day}-{record.id}'
        store.record_return(
            response_id=occurrence_id,
            occurrence={'schema_version': 1, 'occurrence_id': occurrence_id,
                        'created_at': format_time(at)},
            links=[{'memory_id': record.id, 'revision_identity': record.correction_revision_identity,
                    'incarnation_id': record.incarnation_id, 'kind': 'owned_memory',
                    'final_rank': 1, 'score_kind': 'hybrid_fused', 'lifecycle_credit': True}],
            now=at,
        )
    return store.get(record.id)


def make_superseded_event(
    target_id: str,
    *,
    winner_id: str | None,
    at: datetime,
    correction_id: str,
    authored: bool,
) -> MemoryEvent:
    """An old target entry recording whether the decision created its replacement."""
    from tests._helpers.historical_memory_event import HistoricalEvent

    return HistoricalEvent(
        record_id=target_id,
        event_type=MemoryEventType.SUPERSEDED,
        created_at=at,
        reason='seeded supersession',
        metadata={
            'correction_id': correction_id,
            'target_id': target_id,
            'winner_id': winner_id,
            'replacement_created': authored,
            'winner_activated': False,
        },
    )


def lifecycle_events_for(records: list[MemoryRecord]) -> list[MemoryEvent]:
    """Earlier writer inputs for test records whose current or retired state is known.

    A fixture has no correction request to replay. It supplies the replacement's original creation time to
    distinguish a replacement created for the correction from one that was already present.
    """
    from daecore.memory.correction import new_correction_id

    created_at_by_id = {record.id: record.created_at for record in records}
    events = [
        make_created_event(record.id, at=record.created_at)
        for record in records
    ]
    corrections: dict[tuple[str | None, datetime], str] = {}
    for record in records:
        if record.invalid_at is None or record.pending_winner_for is not None:
            continue
        key = (record.superseded_by, record.invalid_at)
        events.append(make_superseded_event(
            record.id,
            winner_id=record.superseded_by,
            at=record.invalid_at,
            correction_id=corrections.setdefault(key, new_correction_id()),
            authored=(
                record.superseded_by is not None
                and created_at_by_id.get(record.superseded_by) == record.invalid_at
            ),
        ))
    return events


def commit_test_records(database, records, events=()) -> None:
    """Seed a historical snapshot. Use the public edit for tests of withdrawal or queued projection work."""
    from dataclasses import replace

    values = [
        # A retirement without a replacement ends the record's succession, as a real one does.
        replace(record, succession=TERMINAL_SUCCESSION)
        if record.is_owned and record.invalid_at is not None and record.superseded_by is None
        and record.succession is None else record
        for record in (records.values() if isinstance(records, dict) else records)
    ]
    from tests._helpers.correction_conversion import seed_converted_database

    notices = {(event.record_id, event.created_at) for event in events if event.event_type is MemoryEventType.SUPERSEDED}
    implied = [event for event in lifecycle_events_for(values) if event.event_type is not MemoryEventType.SUPERSEDED
               or (event.record_id, event.created_at) not in notices]
    seed_converted_database(database, values, [*implied, *events])


__all__ = [
    "commit_test_records",
    "lifecycle_events_for",
    "make_arrival_event",
    "make_created_event",
    "make_record",
    "make_superseded_event",
    "remember_long",
    "source_id_fixture",
]
