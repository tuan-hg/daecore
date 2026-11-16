"""Read a memory's correction state for review and replies.

Successor traversal reports why it stopped. Callers supply the record reader
appropriate to their visibility boundary and keep their own response shapes.
Correction history itself is interpreted by the correction-history package.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import READOPTION_MAX_HOPS, MemoryEventType
from daecore.memory.records.correction_history.replay import owns_retirement
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    ObservedMemory,
    require_observed_revision,
    retirement_revision,
)
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    successor_matches,
)
from daecore.time_utils import format_time


@dataclass(frozen=True)
class RetirementReview:
    """One observed retirement and the complete path its adoption depends on."""

    path: tuple[ObservedMemory, ...]
    resolution: SuccessorResolution
    facts: dict[str, Any]

    @property
    def token(self) -> str | None:
        return self.facts.get('retirement_revision')


def review_retirement(database: Any, record_id: str, *, expected_revision: str | None = None) -> RetirementReview:
    """Read the body state, retirement reason and path from one committed snapshot."""
    with database.query_snapshot(frozen=True) as reader:
        first = reader.observe_record(record_id)
        require_observed_revision(first.memory_revision if first else None, expected_revision)
        if first is None:
            raise MemoryRevisionError('not_found', 'The retained memory is unavailable; inspect its id again.')
        return retirement_review(reader, first)


def retirement_review(reader, first: ObservedMemory) -> RetirementReview:
    """The same review inside a caller-owned canonical snapshot."""
    path = [first]

    def read_next(identity):
        observed = reader.observe_record(identity)
        if observed is not None:
            path.append(observed)
            return observed.record
        return None

    record = first.record
    resolution = resolve_successor(record, read_next, max_hops=READOPTION_MAX_HOPS)
    facts = {
        'id': record.id, 'memory_revision': first.memory_revision,
        'state': _retained_state(record), 'resolution': resolution.state,
    }
    if record.invalid_at is not None:
        facts['retired_at'] = format_time(record.invalid_at)
    if record.superseded_by is not None:
        facts['replaced_by'] = record.superseded_by
    if resolution.state == 'current' and resolution.last_available.id != record.id:
        facts['current_id'] = resolution.last_available.id
    complete_history = _review_retirement_history(reader, path, record, facts)
    if not complete_history:
        facts['readoption_blocked'] = 'retirement_history_unavailable'
    latest = reader.latest_transition_for_record(record.id)
    if latest is not None and latest[1].event_type is MemoryEventType.READOPTED:
        facts['adoption'] = adoption_fact(latest[1])
    eligible = (complete_history and resolution.state == 'retired' and all(
        item.record.is_owned and item.record.invalid_at is not None and not item.record.pending_winner_for
        for item in path
    ))
    if eligible:
        facts['retirement_revision'] = retirement_revision(tuple(path))
    return RetirementReview(tuple(path), resolution, facts)


def _review_retirement_history(reader, path, record, facts):
    """Every closed period needs its own decision, even along a surviving route."""
    complete_history = True
    for item in path:
        closed = item.record
        if closed.closed_by is None:
            continue
        event = reader.retirement_event(closed.id, closed.closed_by)
        if event is None or not owns_retirement(closed, event):
            complete_history = False
        elif closed.id == record.id:
            facts.update(correction_id=record.closed_by, reason=event.reason)
    return complete_history


def adoption_fact(event: MemoryEvent) -> dict[str, Any]:
    """Keep a later adoption separate from the retirement whose time it preserves."""
    return {'event_id': event.event_id, 'memory_id': event.record_id,
            'at': format_time(event.created_at), 'reason': event.reason}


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
        route = current.succession
        if not current.is_current and not current.pending_winner_for and route is None:
            return SuccessorResolution('unavailable', current)
        if route == UNAVAILABLE_SUCCESSION:
            return SuccessorResolution('unavailable', current)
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
        if not successor_matches(current, replacement):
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
    return owns_retirement(record, event) and record.superseded_by == winner_id


def current_memory_state(
    database: Any, observation, *, include_correction: bool = True, correction: MemoryEvent | None = None,
) -> dict[str, Any]:
    """Body-free current state for a changed retry or an exact retired re-save.

    An explicitly supplied event retains the caller's observation boundary.
    Otherwise attribute a correction through the record's authorship and event,
    never just a winner's birth marker.
    """
    from daecore.memory.consent import imported_record_is_eligible

    record = observation.record

    def read_available(record_id: str) -> MemoryRecord | None:
        replacement = database.get_record(record_id)
        return replacement if replacement is not None and imported_record_is_eligible(replacement) else None

    state: dict[str, Any] = {
        'id': record.id,
        'memory_revision': observation.memory_revision,
        'state': _retained_state(record),
    }
    resolution = resolve_successor(record, read_available)
    if resolution.state == 'current' and resolution.last_available.id != record.id:
        state['replaced_by'] = resolution.last_available.id
    if correction is not None and correction.event_type is MemoryEventType.READOPTED:
        state['adoption'] = adoption_fact(correction)
    elif correction is not None:
        state.update(_correction_fact(correction))
    elif include_correction:
        latest = database.latest_transition_for_record(record.id)
        if latest is not None and latest[1].event_type is MemoryEventType.READOPTED:
            state['adoption'] = adoption_fact(latest[1])
            return state
        latest_correction = _authored_correction(database, record)
        if latest_correction is not None:
            state.update(_correction_fact(latest_correction))
    return state


def _correction_fact(event):
    return {'correction_id': event.metadata['correction_id'], 'reason': event.reason,
            'correction_action': 'reverted' if event.event_type == MemoryEventType.CORRECTION_REVERTED else 'applied'}


def _authored_correction(database, record):
    author = next((entry for entry in reversed(author_chain(record))
                   if entry.get('action') in ('superseded', 'reverted')), None)
    if not author or not (correction_id := author.get('correction_id')):
        return None
    for event in reversed(database.correction_events(correction_id)):
        if _matches_authored_correction(record, author, event):
            return event
    return None


def _matches_authored_correction(record, author, event):
    meta = event.metadata or {}
    applied = (event.event_type == MemoryEventType.SUPERSEDED and event.record_id == record.id
               and matches_correction_revision(record, event, meta.get('winner_id')))
    reverted = (event.event_type == MemoryEventType.CORRECTION_REVERTED
                and author['action'] == 'reverted'
                and (event.record_id == record.id or meta.get('winner_id') == record.id))
    return applied or reverted
