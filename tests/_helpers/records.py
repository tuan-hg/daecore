"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from daecore.memory.records.contracts import (
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.lifecycle import TierMode
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY, SOURCE_ID_KEY
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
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
    tier_mode: TierMode = TierMode.AUTO,
    content_types: list[str] | None = None,
    **overrides: Any,
) -> MemoryRecord:
    """Build one valid current-schema record; ``overrides`` set any field.

    Tier and attention are derived, so a record is described by its tier MODE
    and its construction stamps the deadlines the derivation would. A test
    that needs a dormant record sets ``dormant_at`` in the past through
    ``overrides``.
    """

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
    return MemoryRecord(
        id=overrides.pop("id", default_id),
        content=content,
        tier_mode=tier_mode,
        content_types=content_types if content_types is not None else ["observation"],
        **overrides,
    )


def make_created_event(
    record_id: str,
    *,
    at: datetime | None = None,
    reason: str = 'seeded',
    tier_mode: TierMode | str | None = None,
) -> MemoryEvent:
    """Build the creation event paired with an exact test record.

    ``tier_mode`` goes where the engine puts it: a creation event's metadata is
    where the initial mode is derived FROM, so a pin seeded only on the record
    would be re-derived away the moment anything materializes lifecycle.
    """
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.CREATED,
        created_at=at or utc_now(),
        reason=reason,
        metadata=(
            {} if tier_mode is None
            else {'tier_mode': getattr(tier_mode, 'value', tier_mode)}
        ),
    )


def remember_long(store, content: str, *, now=None, **kwargs):
    """Create through ``remember``, then apply the real long-retention action."""
    record = store.remember(content, now=now, **kwargs).record
    return store.set_tier_mode(
        record.id,
        TierMode.PINNED_LONG,
        now=now,
        reason='test fixture long-retention pin',
    )


def make_superseded_event(
    target_id: str,
    *,
    winner_id: str | None,
    at: datetime,
    correction_id: str,
    authored: bool,
) -> MemoryEvent:
    """Build the event a supersession writes — the record of a closed interval.

    ``authored`` says the correction minted its own winner, which is what opens
    that winner's interval here rather than at its creation.
    """
    return MemoryEvent(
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
    """The events the product would have written for this exact record state.

    History is read from the append-only log rather than from the record
    columns, so a fixture seeding a closed validity interval has to seed the
    supersession that closed it. A winner the correction MINTED is the one
    whose creation instant IS the supersession instant — the single ``now``
    both sides of a real correction share — which is what tells it apart from
    a pre-existing record the new content collapsed onto.
    """
    from daecore.memory.correction import new_correction_id

    created_at_by_id = {record.id: record.created_at for record in records}
    events = [
        make_created_event(
            record.id, at=record.created_at, tier_mode=record.tier_mode,
        )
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


def commit_test_records(backend, records, events=()) -> None:
    """Persist test records, with the history they imply, in one transaction."""
    values = list(records.values() if isinstance(records, dict) else records)
    backend.commit_record_events(values, [*lifecycle_events_for(values), *events])


__all__ = [
    "commit_test_records",
    "lifecycle_events_for",
    "make_created_event",
    "make_record",
    "make_superseded_event",
    "remember_long",
    "source_id_fixture",
]
