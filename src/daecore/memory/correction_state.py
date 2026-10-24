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
from daecore.time_utils import format_time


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
        and record.closed_by == event.metadata.get('correction_id')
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


def correction_state_conflicts(records: dict[str, MemoryRecord], events: list[MemoryEvent]) -> set[str]:
    """Replay effective transitions without treating every old edge as current.

    Retained occurrences establish periods. A later reopening or a complete
    inverse supersedes their effective fields without erasing those occurrences.
    Legacy history keeps its recorded facts; it never gains an invented snapshot.
    """
    from daecore.memory.records.correction_occurrences import (
        WinnerDisposition,
        canceled_operation_effects,
        owned_winner_effects,
        read_occurrence,
        retirement_state,
    )

    groups, histories = {}, {}
    faults = set()
    for event in events:
        histories.setdefault(event.record_id, []).append(event)
        if event.event_type not in {MemoryEventType.SUPERSEDED, MemoryEventType.CORRECTION_REVERTED}:
            continue
        identity = event.metadata.get('correction_id')
        if identity is None and event.event_type is MemoryEventType.SUPERSEDED and not {
            'operation_head', 'mode',
        } & event.metadata.keys():
            # Retained generic retirement notifications never promised an
            # operation snapshot. They do not establish correction authority.
            continue
        if not isinstance(identity, str):
            faults.add(event.event_id)
            continue
        groups.setdefault(identity, []).append(event)
    occurrences = {}
    for identity, group in groups.items():
        try:
            occurrence = read_occurrence(group)
            if occurrence.complete:
                history = histories.get(occurrence.winner_id, [])
                owned_winner_effects(occurrence, history)
                if occurrence.canceled:
                    canceled_operation_effects(occurrence, group, history)
            occurrences[identity] = occurrence
        except (ValueError, TypeError, KeyError, StopIteration):
            faults.add(identity)

    expected, instances, opened = {}, {}, set()
    current = {'invalid_at': None, 'superseded_by': None, 'closed_by': None}

    def state(snapshot):
        if not isinstance(snapshot, dict) or not {'invalid_at', 'superseded_by'} <= snapshot.keys():
            raise ValueError('missing retirement snapshot')
        return {key: snapshot.get(key) for key in current}

    for event in events:
        identity = event.metadata.get('correction_id')
        occurrence = occurrences.get(identity) if isinstance(identity, str) else None
        if occurrence is None:
            continue
        winner = occurrence.winner_id
        try:
            if event.event_type is MemoryEventType.SUPERSEDED:
                before = state(event.metadata['snapshot'])
                if before != current or event.record_id in expected and expected[event.record_id] != before:
                    faults.add(identity)
                expected[event.record_id] = {'invalid_at': format_time(event.created_at),
                                              'superseded_by': winner, 'closed_by': identity}
                instances[event.record_id] = event.metadata['snapshot'].get('incarnation_id')
                if identity not in opened and winner is not None:
                    opened.add(identity)
                    disposition = occurrence.winner_disposition
                    if occurrence.winner_before is not None and winner in expected:
                        if expected[winner] != state(occurrence.winner_before):
                            faults.add(identity)
                    if disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
                        expected[winner] = dict(current)
                        instances[winner] = occurrence.winner_incarnation_id
                    elif disposition is WinnerDisposition.REUSED_CURRENT and winner in expected and expected[winner] != current:
                        faults.add(identity)
            elif event.event_type is MemoryEventType.CORRECTION_REVERTED:
                if event.metadata.get('role') == 'winner':
                    after = state(event.metadata.get('state_after'))
                    if occurrence.winner_disposition is WinnerDisposition.REUSED_CURRENT:
                        if winner in expected and expected[winner] != after:
                            faults.add(identity)
                    else:
                        if occurrence.winner_disposition is WinnerDisposition.REOPENED_RETIRED and occurrence.winner_before is not None:
                            if after != state(occurrence.winner_before):
                                faults.add(identity)
                        elif occurrence.winner_disposition is WinnerDisposition.CREATED and after != {
                            'invalid_at': format_time(event.created_at), 'superseded_by': None, 'closed_by': None,
                        }:
                            faults.add(identity)
                        expected[winner] = after
                else:
                    source = next(item for item in occurrence.targets if item.record_id == event.record_id)
                    after = state(source.metadata['snapshot'])
                    if not occurrence.legacy and state(event.metadata.get('state_after')) != after:
                        faults.add(identity)
                    if expected.get(event.record_id) != {
                        'invalid_at': format_time(source.created_at), 'superseded_by': winner, 'closed_by': identity,
                    }:
                        faults.add(identity)
                    expected[event.record_id] = after
                    # Earlier producers retained a created winner and could give
                    # it a reverse pointer. Preserve that historical evidence.
                    if (occurrence.legacy and occurrence.winner_disposition is WinnerDisposition.CREATED
                            and winner is not None and expected.get(winner) == current):
                        expected[winner] = {'invalid_at': format_time(event.created_at), 'closed_by': None,
                                            'superseded_by': event.record_id if occurrence.mode == 'replace' else None}
        except (ValueError, TypeError, KeyError, StopIteration):
            faults.add(identity)
    for identity, desired in expected.items():
        record = records.get(identity)
        if (record is None or retirement_state(record) != desired
                or instances.get(identity) is not None and record.incarnation_id != instances[identity]):
            faults.add(identity)
    for record in records.values():
        if record.closed_by is not None:
            occurrence = occurrences.get(record.closed_by)
            if occurrence is None or not any(
                event.record_id == record.id and matches_correction_revision(record, event, occurrence.winner_id)
                for event in occurrence.targets
            ):
                faults.add(record.id)
    return faults
