"""Read correction state from retained records and their authoritative events.

Successor traversal reports why it stopped. Callers supply the record reader
appropriate to their visibility boundary and keep their own response shapes.
The canonical database owns indexed relationship/event queries; this module
owns their interpretation, shared with correction eligibility checks.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import READOPTION_MAX_HOPS, MemoryEventType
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


def review_retirement(database: Any, record_id: str, *, expected_revision: str | None = None) -> RetirementReview:
    """Read the body state, retirement reason and path from one committed snapshot."""
    with database.query_snapshot(frozen=True) as reader:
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


def owns_retirement(record: MemoryRecord, event: MemoryEvent) -> bool:
    """Keep the original closing decision separate from a surviving route."""
    return (
        not record.is_current
        and record.closed_by == event.metadata.get('correction_id')
        and record.invalid_at == event.created_at
    )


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


@dataclass(frozen=True)
class _Retirement:
    invalid_at: str | None
    superseded_by: str | None
    closed_by: str | None
    succession: SuccessionEndpoint | None
    route_known: bool = True

    @property
    def route_comparable(self) -> bool:
        return self.route_known and self.succession != UNAVAILABLE_SUCCESSION

    def agrees(self, other, *, partial: bool = False) -> bool:
        if other is None:
            return False
        if (self.invalid_at, self.closed_by) != (other.invalid_at, other.closed_by):
            return False
        # Missing routing evidence can relax a relationship comparison, never
        # the distinction between an open and a closed validity period.
        if partial and not all((self.route_comparable, other.route_comparable)):
            return True
        return (self.superseded_by, self.succession) == (other.superseded_by, other.succession)

    def with_surviving_route(self, route):
        if route is None or self.route_comparable:
            return self
        return replace(self, superseded_by=route.target_id, succession=route, route_known=True)


def correction_state_conflicts(records: dict[str, MemoryRecord], events: list[MemoryEvent]) -> set[str]:
    """Replay retained decisions, then compare their effective state with records.

    Later reopening and undo supersede effective fields, never history. Erasure
    routes apply only to the final comparison, not historical preimages.
    """
    faults: set[str] = set()
    occurrences = _read_correction_history(events, faults)
    replay = _CorrectionReplay(occurrences, faults)
    for event in events:
        replay.apply(event)
    replay.compare_records(records, events)
    return faults


def _group_correction_history(events, faults):
    groups, histories = {}, {}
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
    return groups, histories


def _read_correction_history(events, faults):
    groups, histories = _group_correction_history(events, faults)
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

    return occurrences


def _retirement_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not {'invalid_at', 'superseded_by'} <= snapshot.keys():
        raise ValueError('missing retirement snapshot')
    value = snapshot.get('succession')
    return _Retirement(snapshot['invalid_at'], snapshot['superseded_by'], snapshot.get('closed_by'),
                       SuccessionEndpoint.from_dict(value) if value is not None else None,
                       'succession' in snapshot or snapshot['invalid_at'] is None)


def _closed_retirement(event, occurrence):
    winner, incarnation = occurrence.winner_id, occurrence.winner_incarnation_id
    known = winner is None or incarnation is not None
    redacted = event.metadata.get('winner_erased') or erasure_succession(event.metadata) is not None
    route = (UNAVAILABLE_SUCCESSION if redacted else TERMINAL_SUCCESSION
             if winner is None else SuccessionEndpoint('successor', winner, incarnation) if known else None)
    return _Retirement(format_time(event.created_at), None if redacted else winner,
                       occurrence.correction_id, route, known)


_UNOBSERVED_INSTANCE = object()


@dataclass(frozen=True)
class _ExpectedMemory:
    """Validity and exact-instance knowledge belonging to the same replay step."""

    retirement: _Retirement
    incarnation: object = _UNOBSERVED_INSTANCE

    def agrees_with_instance(self, incarnation):
        if self.incarnation is _UNOBSERVED_INSTANCE or incarnation is _UNOBSERVED_INSTANCE:
            return True
        return self.incarnation == incarnation

    def matches_record(self, record, route):
        if record is None:
            return False
        desired = self.retirement.with_surviving_route(route)
        actual = _retirement_snapshot(retirement_state(record))
        if not desired.agrees(actual, partial=not desired.route_known):
            return False
        # A historical null instance supplies no constraint on today's record.
        # Adoption compares that same observed null strictly with its preimage.
        if self.incarnation is None:
            return True
        return self.agrees_with_instance(record.incarnation_id)


class _ReplayState:
    """Retain one expectation per record, including what is not yet known.

    `permits` admits an unobserved preimage. `matches` requires an established
    period. Updating validity alone never discards previously learned identity.
    """

    def __init__(self):
        self._records: dict[str, _ExpectedMemory] = {}

    def __contains__(self, identity):
        return identity in self._records

    def remember(self, identity, retirement, *, incarnation=_UNOBSERVED_INSTANCE):
        previous = self._records.get(identity)
        if incarnation is _UNOBSERVED_INSTANCE and previous is not None:
            incarnation = previous.incarnation
        self._records[identity] = _ExpectedMemory(retirement, incarnation)

    def permits(self, identity, retirement, *, partial=False, incarnation=_UNOBSERVED_INSTANCE):
        previous = self._records.get(identity)
        if previous is None:
            return True
        if not previous.retirement.agrees(retirement, partial=partial):
            return False
        return previous.agrees_with_instance(incarnation)

    def matches(self, identity, retirement, *, partial=False):
        if identity not in self._records:
            return False
        return self._records[identity].retirement.agrees(retirement, partial=partial)

    def conflicts(self, records, surviving_routes):
        for identity, expectation in self._records.items():
            desired = expectation.retirement
            route = surviving_routes.get((identity, desired.closed_by, desired.invalid_at))
            if not expectation.matches_record(records.get(identity), route):
                yield identity


class _CorrectionReplay:
    """One ordered replay owns expected periods, exact instances and faults."""

    def __init__(self, occurrences, faults):
        self.occurrences = occurrences
        self.faults = faults
        self.state = _ReplayState()
        self.opened: set[str] = set()
        self.current = _Retirement(None, None, None, None)

    def apply(self, event):
        if event.event_type is MemoryEventType.READOPTED:
            try:
                self._adopt(event)
            except (ValueError, TypeError, KeyError):
                self.faults.add(event.event_id)
            return
        identity = event.metadata.get('correction_id')
        occurrence = self.occurrences.get(identity) if isinstance(identity, str) else None
        try:
            self._reopen(event, occurrence)
            if occurrence is None:
                return
            if event.event_type in CORRECTION_HISTORY_TYPES:
                self._close_target(event, occurrence, identity)
            elif event.event_type is MemoryEventType.CORRECTION_REVERTED:
                if event.metadata.get('role') == 'winner':
                    self._undo_winner(event, occurrence, identity)
                else:
                    self._undo_target(event, occurrence, identity)
        except (ValueError, TypeError, KeyError, StopIteration):
            self.faults.add(identity)

    def _adopt(self, event):
        validate_adoption_event(event.metadata, subject=event.record_id)
        path = event.metadata['path']
        for prior in path:
            if 'id' not in prior:
                continue
            identity = prior['id']
            before = _retirement_snapshot(prior)
            if not self.state.permits(identity, before, partial=True, incarnation=prior['incarnation_id']):
                self.faults.add(event.event_id)
            # The committed snapshot proves the state reviewed at this
            # adoption, even if an earlier event was removed by erasure.
            self.state.remember(identity, before, incarnation=prior['incarnation_id'])
        self.state.remember(event.record_id, self.current)
        terminal = path[-1]
        if len(path) > 1 and 'id' in terminal:
            self.state.remember(terminal['id'], replace(
                _retirement_snapshot(terminal), superseded_by=event.record_id,
                succession=SuccessionEndpoint('successor', event.record_id, path[0]['incarnation_id']),
            ))

    def _reopen(self, event, occurrence):
        opened_instance = reopening_instance(event)
        if opened_instance is not None:
            if occurrence is None and event.metadata.get('operation_head_erased') is not True:
                self.faults.add(event.event_id)
            else:
                self.state.remember(event.record_id, self.current, incarnation=opened_instance)

    def _close_target(self, event, occurrence, identity):
        before = _retirement_snapshot(event.metadata['snapshot'])
        if not before.agrees(self.current) or not self.state.permits(event.record_id, before):
            self.faults.add(identity)
        self.state.remember(event.record_id, _closed_retirement(event, occurrence),
                            incarnation=event.metadata['snapshot'].get('incarnation_id'))
        if identity not in self.opened and occurrence.winner_id is not None:
            self._open_winner(occurrence, identity)

    def _open_winner(self, occurrence, identity):
        winner = occurrence.winner_id
        self.opened.add(identity)
        disposition = occurrence.winner_disposition
        if occurrence.winner_before is not None and winner in self.state:
            if not self.state.permits(winner, _retirement_snapshot(occurrence.winner_before), partial=True):
                self.faults.add(identity)
        if disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
            self.state.remember(winner, self.current, incarnation=occurrence.winner_incarnation_id)
        elif disposition is WinnerDisposition.REUSED_CURRENT and not self.state.permits(winner, self.current):
            self.faults.add(identity)

    def _undo_winner(self, event, occurrence, identity):
        winner = occurrence.winner_id
        after = _retirement_snapshot(event.metadata.get('state_after'))
        if occurrence.winner_disposition is WinnerDisposition.REUSED_CURRENT:
            if not self.state.permits(winner, after, partial=True):
                self.faults.add(identity)
            return
        if occurrence.winner_disposition is WinnerDisposition.REOPENED_RETIRED and occurrence.winner_before is not None:
            if not after.agrees(_retirement_snapshot(occurrence.winner_before), partial=True):
                self.faults.add(identity)
        elif occurrence.winner_disposition is WinnerDisposition.CREATED and not after.agrees(
            _Retirement(format_time(event.created_at), None, None, TERMINAL_SUCCESSION),
            partial=occurrence.legacy,
        ):
            self.faults.add(identity)
        self.state.remember(winner, after)

    def _undo_target(self, event, occurrence, identity):
        winner = occurrence.winner_id
        source = next(item for item in occurrence.targets if item.record_id == event.record_id)
        after = _retirement_snapshot(source.metadata['snapshot'])
        if not occurrence.legacy and not _retirement_snapshot(event.metadata.get('state_after')).agrees(after, partial=True):
            self.faults.add(identity)
        if not self.state.matches(event.record_id, _closed_retirement(source, occurrence), partial=True):
            self.faults.add(identity)
        self.state.remember(event.record_id, after)
        # Earlier producers retained a created winner and could give
        # it a reverse pointer. Preserve that historical evidence.
        if (occurrence.legacy and occurrence.winner_disposition is WinnerDisposition.CREATED
                and winner is not None and self.state.matches(winner, self.current)):
            self.state.remember(winner, _Retirement(format_time(event.created_at),
                event.record_id if occurrence.mode == 'replace' else None, None, None, False))

    def compare_records(self, records, events):
        # Administrative routes are current-state overlays; applying them while
        # replaying earlier decisions would rewrite their historical preimages.
        surviving_routes = {
            (event.record_id, event.metadata.get('correction_id'), format_time(event.created_at)): route
            for event in events if event.event_type is MemoryEventType.SUPERSEDED
            and (route := erasure_succession(event.metadata)) is not None
        }
        self.faults.update(self.state.conflicts(records, surviving_routes))
        self._check_retirement_owners(records)

    def _check_retirement_owners(self, records):
        for record in records.values():
            if record.closed_by is not None:
                occurrence = self.occurrences.get(record.closed_by)
                if occurrence is None or not any(
                    event.record_id == record.id and owns_retirement(record, event)
                    for event in occurrence.targets
                ):
                    self.faults.add(record.id)
