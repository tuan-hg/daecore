"""Read correction state from retained records and their authoritative events.

Successor traversal reports why it stopped. Callers supply the record reader
appropriate to their visibility boundary and keep their own response shapes.
The canonical backend owns indexed relationship/event queries; this module
owns their interpretation, shared with correction eligibility checks.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent, MemoryRecord


@dataclass(frozen=True)
class SuccessorResolution:
    """Last available record and the reason traversal stopped there.

    A next record withheld by the supplied reader is never included. Only ``current``
    establishes a current endpoint; the other states must not imply one.
    """

    state: Literal['current', 'retired', 'pending', 'unavailable', 'cycle', 'limit_reached']
    last_available: MemoryRecord


def _retained_state(record: MemoryRecord) -> Literal['current', 'pending', 'retired']:
    if record.is_current:
        return 'current'
    return 'pending' if record.pending_winner_for else 'retired'


def resolve_successor(
    record: MemoryRecord,
    read_record: Callable[[str], MemoryRecord | None],
    *,
    max_hops: int | None = None,
) -> SuccessorResolution:
    """Follow one effective successor path without changing records or events.

    ``max_hops`` bounds successor reads, not the initial record. An available
    terminal is conclusive even when the final permitted read reached it.
    A reader's errors propagate; an unreadable store is not an absent edge.
    """
    seen = {record.id}
    current = record
    hops = 0
    while True:
        successor = current.superseded_by
        if not successor:
            return SuccessorResolution(_retained_state(current), current)
        if successor in seen:
            return SuccessorResolution('cycle', current)
        if max_hops is not None and hops >= max_hops:
            return SuccessorResolution('limit_reached', current)
        replacement = read_record(successor)
        if replacement is None:
            return SuccessorResolution('unavailable', current)
        seen.add(successor)
        current = replacement
        hops += 1


def matches_correction_revision(
    record: MemoryRecord,
    event: MemoryEvent,
    winner_id: str | None,
) -> bool:
    """Whether the record is still closed by this exact correction event."""
    return (
        not record.is_current
        and record.invalid_at == event.created_at
        and record.superseded_by == winner_id
    )


def current_memory_state(
    backend: Any, observation, *, include_correction: bool = True, correction: MemoryEvent | None = None,
) -> dict[str, Any]:
    """Body-free current state for a changed retry or an exact retired re-save.

    An explicitly supplied event retains the caller's observation boundary.
    Otherwise attribute a correction through the record's authorship and event,
    never just a winner's birth marker.
    """
    from daecore.memory.consent import imported_record_is_eligible

    record = observation.record

    def read_available(record_id: str) -> MemoryRecord | None:
        replacement = backend.get_record(record_id)
        return replacement if replacement is not None and imported_record_is_eligible(replacement) else None

    state: dict[str, Any] = {
        'id': record.id,
        'memory_revision': observation.memory_revision,
        'state': _retained_state(record),
    }
    resolution = resolve_successor(record, read_available)
    if resolution.state == 'current' and resolution.last_available.id != record.id:
        state['replaced_by'] = resolution.last_available.id
    if correction is not None:
        state.update(correction_id=correction.metadata['correction_id'], reason=correction.reason,
                     correction_action='reverted' if correction.event_type == MemoryEventType.CORRECTION_REVERTED else 'applied')
    elif include_correction:
        author = next((entry for entry in reversed(author_chain(record))
                       if entry.get('action') in ('superseded', 'reverted')), None)
        if author and (correction_id := author.get('correction_id')):
            for event in reversed(backend.correction_events(correction_id)):
                meta = event.metadata or {}
                applied = (event.event_type == MemoryEventType.SUPERSEDED and event.record_id == record.id
                           and matches_correction_revision(record, event, meta.get('winner_id')))
                reverted = (event.event_type == MemoryEventType.CORRECTION_REVERTED
                            and author['action'] == 'reverted'
                            and (event.record_id == record.id or meta.get('winner_id') == record.id))
                if applied or reverted:
                    state.update(correction_id=correction_id, reason=event.reason,
                                 correction_action='reverted' if reverted else 'applied')
                    break
    return state
