"""Replay retained correction decisions and compare their effect with stored records.

Later reopening and undo change effective state, never history. Erasure routes
apply only to the final comparison, not to historical preimages.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    erasure_succession,
)
from daecore.time_utils import format_time

from ._contracts import CORRECTION_HISTORY_TYPES, WinnerDisposition
from ._validation import reopening_instance, validate_adoption_event
from .occurrences import (
    canceled_operation_effects,
    owned_winner_effects,
    read_occurrence,
    retirement_state,
)


def owns_retirement(record: MemoryRecord, event: MemoryEvent) -> bool:
    """Keep the original closing decision separate from a surviving route."""
    return (
        not record.is_current
        and record.closed_by == event.metadata.get('correction_id')
        and record.invalid_at == event.created_at
    )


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
