"""Exact canceled effects shared by lifecycle, citations and correction history.

This reduction depends only on event contracts, not record snapshots or writer
provenance. Callers retain append order, including across foreign clocks.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.contracts import MemoryEventType

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent


class CorrectionHistoryError(ValueError):
    """Retained facts cannot establish one complete correction occurrence."""


def _canceled_ids(events: list[MemoryEvent], key: str, kind: MemoryEventType, *, at=None) -> frozenset[str]:
    """Exact correction-owned effects canceled in this subject's history.

    Neither matching text nor a bare correction label can cancel an independent
    assertion. The inverse and effect must share their operation header and subject.
    Delivery and arrival events can never enter this set.
    """
    by_id = {event.event_id: event for event in events}
    positions = {event.event_id: index for index, event in enumerate(events)}
    canceled: set[str] = set()
    for event in events:
        if at is not None and event.created_at > at:
            continue
        value = event.metadata.get(key)
        if value is None:
            continue
        if (event.event_type is not MemoryEventType.CORRECTION_REVERTED or not isinstance(value, dict)
                or set(value) != {'operation_head', 'event_ids'}):
            raise CorrectionHistoryError('a canceled assertion lacks its typed inverse')
        require_canonical_kind(value['operation_head'], EvidenceKind.EVENT, operation='canceled assertion owner')
        identities = value['event_ids']
        if (not isinstance(identities, list) or any(not isinstance(identity, str) for identity in identities)
                or len(set(identities)) != len(identities)):
            raise CorrectionHistoryError('canceled effects must be distinct event identities')
        for identity in identities:
            require_canonical_kind(identity, EvidenceKind.EVENT, operation='canceled effect')
        for identity in value['event_ids']:
            effect = by_id.get(identity)
            if (effect is None or effect.event_type is not kind
                    or effect.record_id != event.record_id
                    or effect.metadata.get('correction_id') != event.metadata.get('correction_id')
                    or positions[effect.event_id] >= positions[event.event_id]):
                raise CorrectionHistoryError('an inverse cannot cancel an unbound assertion')
            if kind is MemoryEventType.REAFFIRMED and effect.metadata.get('operation_head') != value['operation_head']:
                raise CorrectionHistoryError('an inverse cannot cancel another operation\'s attention')
            if kind is MemoryEventType.CITATIONS_CHANGED and effect.metadata.get('operation') != 'correction':
                raise CorrectionHistoryError('an inverse cannot cancel an independent citation edit')
            canceled.add(identity)
    return frozenset(canceled)


def canceled_assertion_ids(events: list[MemoryEvent], *, at=None) -> frozenset[str]:
    return _canceled_ids(events, 'canceled_assertions', MemoryEventType.REAFFIRMED, at=at)


def canceled_citation_ids(events: list[MemoryEvent]) -> frozenset[str]:
    return _canceled_ids(events, 'canceled_citations', MemoryEventType.CITATIONS_CHANGED)


def owning_correction(effect: MemoryEvent) -> str:
    """The correction an owned effect on a replacement belongs to; an effect that names none raises."""
    return effect.metadata['correction_id']


def citation_cancelers(events: list[MemoryEvent]) -> set[str]:
    """The corrections whose undo, in this subject's history, took back citation changes they made."""
    return {event.metadata['correction_id'] for event in events
            if event.event_type is MemoryEventType.CORRECTION_REVERTED and 'canceled_citations' in event.metadata}


__all__ = ['CorrectionHistoryError', 'canceled_assertion_ids', 'canceled_citation_ids', 'citation_cancelers',
           'owning_correction']
