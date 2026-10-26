"""Read correction state from retained records and their authoritative events.

Successor traversal reports why it stopped. Callers supply the record reader
appropriate to their visibility boundary and keep their own response shapes.
The canonical backend owns indexed relationship/event queries; this module
owns their interpretation, shared with correction eligibility checks.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import READOPTION_MAX_HOPS, MemoryEventType
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    ObservedMemory,
    require_observed_revision,
    retirement_revision,
)
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    erasure_succession,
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


def review_retirement(backend: Any, record_id: str, *, expected_revision: str | None = None) -> RetirementReview:
    """Read the body state, retirement reason and path from one committed snapshot."""
    with backend.query_snapshot(frozen=True) as reader:
        first = reader.observe_record(record_id)
        require_observed_revision(first.memory_revision if first else None, expected_revision)
        if first is None:
            raise MemoryRevisionError('readoption_unavailable', 'The retained memory is unavailable; inspect its id again.')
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
        'history': {'tool': 'inspect', 'id': record.id, 'include': ['events']},
    }
    if record.invalid_at is not None:
        facts['retired_at'] = format_time(record.invalid_at)
    if record.superseded_by is not None:
        facts['replaced_by'] = record.superseded_by
    if resolution.state == 'current' and resolution.last_available.id != record.id:
        facts['current_id'] = resolution.last_available.id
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


def owns_retirement(record: MemoryRecord, event: MemoryEvent) -> bool:
    """Keep the original closing decision separate from a surviving route."""
    return (
        not record.is_current
        and record.closed_by == event.metadata.get('correction_id')
        and record.invalid_at == event.created_at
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
    if correction is not None and correction.event_type is MemoryEventType.READOPTED:
        state['adoption'] = adoption_fact(correction)
    elif correction is not None:
        state.update(correction_id=correction.metadata['correction_id'], reason=correction.reason,
                     correction_action='reverted' if correction.event_type == MemoryEventType.CORRECTION_REVERTED else 'applied')
    elif include_correction:
        latest = backend.latest_transition_for_record(record.id)
        if latest is not None and latest[1].event_type is MemoryEventType.READOPTED:
            state['adoption'] = adoption_fact(latest[1])
            return state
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


@dataclass(frozen=True)
class _Retirement:
    invalid_at: str | None
    superseded_by: str | None
    closed_by: str | None
    succession: SuccessionEndpoint | None
    route_known: bool = True

    def agrees(self, other, *, partial: bool = False) -> bool:
        if other is None or (self.invalid_at, self.closed_by) != (other.invalid_at, other.closed_by):
            return False
        if partial and (not self.route_known or not other.route_known
                        or self.succession == UNAVAILABLE_SUCCESSION or other.succession == UNAVAILABLE_SUCCESSION):
            # Erasure can remove a historical relationship. It cannot remove
            # the distinction between an open and a closed validity period.
            return True
        return (self.superseded_by, self.succession) == (other.superseded_by, other.succession)


def correction_state_conflicts(records: dict[str, MemoryRecord], events: list[MemoryEvent]) -> set[str]:
    """Replay effective transitions without treating every old edge as current.

    Retained occurrences establish periods. A later reopening or a complete
    inverse supersedes their effective fields without erasing those occurrences.
    Legacy history keeps its recorded facts; it never gains an invented snapshot.
    """
    from daecore.memory.records.correction_occurrences import (
        CORRECTION_HISTORY_TYPES,
        WinnerDisposition,
        canceled_operation_effects,
        owned_winner_effects,
        read_occurrence,
        reopening_instance,
        retirement_state,
        validate_adoption_event,
    )

    groups, histories = {}, {}
    faults = set()
    for event in events:
        histories.setdefault(event.record_id, []).append(event)
        if event.event_type not in CORRECTION_HISTORY_TYPES | {MemoryEventType.CORRECTION_REVERTED}:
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
    current = _Retirement(None, None, None, None)

    def state(snapshot):
        if not isinstance(snapshot, dict) or not {'invalid_at', 'superseded_by'} <= snapshot.keys():
            raise ValueError('missing retirement snapshot')
        value = snapshot.get('succession')
        return _Retirement(snapshot['invalid_at'], snapshot['superseded_by'], snapshot.get('closed_by'),
                           SuccessionEndpoint.from_dict(value) if value is not None else None,
                           'succession' in snapshot or snapshot['invalid_at'] is None)

    def closed_state(event, occurrence):
        winner, incarnation = occurrence.winner_id, occurrence.winner_incarnation_id
        known = winner is None or incarnation is not None
        redacted = event.metadata.get('winner_erased') or erasure_succession(event.metadata) is not None
        route = (UNAVAILABLE_SUCCESSION if redacted else TERMINAL_SUCCESSION
                 if winner is None else SuccessionEndpoint('successor', winner, incarnation) if known else None)
        return _Retirement(format_time(event.created_at), None if redacted else winner,
                           occurrence.correction_id, route, known)

    # Administrative routing is a current-state overlay. Applying it while
    # replaying earlier decisions would rewrite their historical preimages.
    surviving_routes = {
        (event.record_id, event.metadata.get('correction_id'), format_time(event.created_at)): route
        for event in events if event.event_type is MemoryEventType.SUPERSEDED
        and (route := erasure_succession(event.metadata)) is not None
    }

    for event in events:
        if event.event_type is MemoryEventType.READOPTED:
            try:
                validate_adoption_event(event.metadata, subject=event.record_id)
                path = event.metadata['path']
                for prior in path:
                    if 'id' not in prior:
                        continue
                    identity = prior['id']
                    if ((identity in expected and not expected[identity].agrees(state(prior), partial=True))
                            or (identity in instances and instances[identity] != prior['incarnation_id'])):
                        faults.add(event.event_id)
                    # The committed snapshot proves the state reviewed at this
                    # adoption, even if an earlier event was removed by erasure.
                    expected[identity] = state(prior)
                    instances[identity] = prior['incarnation_id']
                expected[event.record_id] = current
                terminal = path[-1]
                if len(path) > 1 and 'id' in terminal:
                    expected[terminal['id']] = replace(
                        state(terminal), superseded_by=event.record_id,
                        succession=SuccessionEndpoint('successor', event.record_id, path[0]['incarnation_id']),
                    )
            except (ValueError, TypeError, KeyError):
                faults.add(event.event_id)
            continue
        identity = event.metadata.get('correction_id')
        occurrence = occurrences.get(identity) if isinstance(identity, str) else None
        try:
            opened_instance = reopening_instance(event)
            if opened_instance is not None:
                if occurrence is None and event.metadata.get('operation_head_erased') is not True:
                    faults.add(event.event_id)
                else:
                    expected[event.record_id] = current
                    instances[event.record_id] = opened_instance
            if occurrence is None:
                continue
            winner = occurrence.winner_id
            if event.event_type in CORRECTION_HISTORY_TYPES:
                before = state(event.metadata['snapshot'])
                if not before.agrees(current) or event.record_id in expected and not expected[event.record_id].agrees(before):
                    faults.add(identity)
                expected[event.record_id] = closed_state(event, occurrence)
                instances[event.record_id] = event.metadata['snapshot'].get('incarnation_id')
                if identity not in opened and winner is not None:
                    opened.add(identity)
                    disposition = occurrence.winner_disposition
                    if occurrence.winner_before is not None and winner in expected:
                        if not expected[winner].agrees(state(occurrence.winner_before), partial=True):
                            faults.add(identity)
                    if disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
                        expected[winner] = current
                        instances[winner] = occurrence.winner_incarnation_id
                    elif disposition is WinnerDisposition.REUSED_CURRENT and winner in expected and not expected[winner].agrees(current):
                        faults.add(identity)
            elif event.event_type is MemoryEventType.CORRECTION_REVERTED:
                if event.metadata.get('role') == 'winner':
                    after = state(event.metadata.get('state_after'))
                    if occurrence.winner_disposition is WinnerDisposition.REUSED_CURRENT:
                        if winner in expected and not expected[winner].agrees(after, partial=True):
                            faults.add(identity)
                    else:
                        if occurrence.winner_disposition is WinnerDisposition.REOPENED_RETIRED and occurrence.winner_before is not None:
                            if not after.agrees(state(occurrence.winner_before), partial=True):
                                faults.add(identity)
                        elif occurrence.winner_disposition is WinnerDisposition.CREATED and not after.agrees(
                            _Retirement(format_time(event.created_at), None, None, TERMINAL_SUCCESSION),
                            partial=occurrence.legacy,
                        ):
                            faults.add(identity)
                        expected[winner] = after
                else:
                    source = next(item for item in occurrence.targets if item.record_id == event.record_id)
                    after = state(source.metadata['snapshot'])
                    if not occurrence.legacy and not state(event.metadata.get('state_after')).agrees(after, partial=True):
                        faults.add(identity)
                    if not closed_state(source, occurrence).agrees(expected.get(event.record_id), partial=True):
                        faults.add(identity)
                    expected[event.record_id] = after
                    # Earlier producers retained a created winner and could give
                    # it a reverse pointer. Preserve that historical evidence.
                    if (occurrence.legacy and occurrence.winner_disposition is WinnerDisposition.CREATED
                            and winner is not None and current.agrees(expected.get(winner))):
                        expected[winner] = _Retirement(format_time(event.created_at),
                            event.record_id if occurrence.mode == 'replace' else None, None, None, False)
        except (ValueError, TypeError, KeyError, StopIteration):
            faults.add(identity)
    for identity, desired in expected.items():
        record = records.get(identity)
        route = surviving_routes.get((identity, desired.closed_by, desired.invalid_at))
        if route is not None and (desired.succession == UNAVAILABLE_SUCCESSION or not desired.route_known):
            desired = replace(desired, superseded_by=route.target_id, succession=route, route_known=True)
        if (record is None or not desired.agrees(state(retirement_state(record)), partial=not desired.route_known)
                or instances.get(identity) is not None and record.incarnation_id != instances[identity]):
            faults.add(identity)
    for record in records.values():
        if record.closed_by is not None:
            occurrence = occurrences.get(record.closed_by)
            if occurrence is None or not any(
                event.record_id == record.id and owns_retirement(record, event)
                for event in occurrence.targets
            ):
                faults.add(record.id)
    return faults
