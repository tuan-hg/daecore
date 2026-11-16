"""Replay retained correction decisions and compare their effect with stored records.

Later reopening and undo change effective state, never history. Erasure routes
apply only to the final comparison, not to historical preimages.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time

from ._contracts import WinnerDisposition
from .entries import HistoryEntry
from .occurrences import retirement_state
from .operations import UNKNOWN, CorrectionHistory, Operation, owns_retirement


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
    entries = [HistoryEntry(event) for event in events]
    corrections = _read_correction_history(entries, faults)
    replay = _CorrectionReplay(corrections, faults)
    for entry in entries:
        replay.apply(entry)
    replay.compare_records(records, entries)
    return faults


@dataclass(frozen=True)
class _Correction:
    """A correction's proved facts and its retained retired-target entries, in append order."""

    operation: Operation
    targets: tuple[HistoryEntry, ...]


def _group_correction_history(entries, faults):
    groups, histories = {}, {}
    for entry in entries:
        histories.setdefault(entry.memory_id, []).append(entry.event)
        if entry.kind not in ('applied', 'canceled', 'reverted'):
            continue
        # Retained generic retirement notifications never promised an
        # operation snapshot. They do not establish correction authority.
        if entry.is_bare_retirement_notice:
            continue
        identity = entry.correction_ref
        if not isinstance(identity, str):
            faults.add(entry.event_id)
            continue
        groups.setdefault(identity, []).append(entry)
    return groups, histories


def _read_correction_history(entries, faults):
    groups, histories = _group_correction_history(entries, faults)
    corrections = {}
    for identity, group in groups.items():
        try:
            history = CorrectionHistory(identity, [entry.event for entry in group])
            operation = history.operation()
            if operation.complete:
                winner_history = histories.get(operation.winner_id, [])
                history.owned_effects(winner_history)
                if operation.canceled:
                    history.canceled_effects(winner_history)
            corrections[identity] = _Correction(
                operation, tuple(entry for entry in group if entry.kind in ('applied', 'canceled')))
        except (ValueError, TypeError, KeyError, StopIteration):
            faults.add(identity)

    return corrections


def _retirement_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not {'invalid_at', 'superseded_by'} <= snapshot.keys():
        raise ValueError('missing retirement snapshot')
    value = snapshot.get('succession')
    return _Retirement(snapshot['invalid_at'], snapshot['superseded_by'], snapshot.get('closed_by'),
                       SuccessionEndpoint.from_dict(value) if value is not None else None,
                       'succession' in snapshot or snapshot['invalid_at'] is None)


def _closed_retirement(entry, operation):
    winner, incarnation = operation.winner_id, operation.winner_incarnation
    known = winner is None or incarnation is not None
    redacted = entry.replacement_redacted
    route = (UNAVAILABLE_SUCCESSION if redacted else TERMINAL_SUCCESSION
             if winner is None else SuccessionEndpoint('successor', winner, incarnation) if known else None)
    return _Retirement(format_time(entry.at), None if redacted else winner,
                       operation.correction_id, route, known)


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

    def __init__(self, corrections, faults):
        self.corrections = corrections
        self.faults = faults
        self.state = _ReplayState()
        self.opened: set[str] = set()
        self.current = _Retirement(None, None, None, None)

    def apply(self, entry):
        if entry.kind == 'readopted':
            try:
                self._adopt(entry)
            except (ValueError, TypeError, KeyError):
                self.faults.add(entry.event_id)
            return
        identity = entry.correction_ref
        correction = self.corrections.get(identity) if isinstance(identity, str) else None
        try:
            self._reopen(entry, correction)
            if correction is None:
                return
            if entry.kind in ('applied', 'canceled'):
                self._close_target(entry, correction, identity)
            elif entry.kind == 'reverted':
                if entry.restores_replacement:
                    self._undo_winner(entry, correction.operation, identity)
                else:
                    self._undo_target(entry, correction, identity)
        except (ValueError, TypeError, KeyError, StopIteration):
            self.faults.add(identity)

    def _adopt(self, entry):
        path = entry.adoption_path()
        for prior in path:
            if 'id' not in prior:
                continue
            identity = prior['id']
            before = _retirement_snapshot(prior)
            if not self.state.permits(identity, before, partial=True, incarnation=prior['incarnation_id']):
                self.faults.add(entry.event_id)
            # The committed snapshot proves the state reviewed at this
            # adoption, even if an earlier event was removed by erasure.
            self.state.remember(identity, before, incarnation=prior['incarnation_id'])
        self.state.remember(entry.memory_id, self.current)
        terminal = path[-1]
        if len(path) > 1 and 'id' in terminal:
            self.state.remember(terminal['id'], replace(
                _retirement_snapshot(terminal), superseded_by=entry.memory_id,
                succession=SuccessionEndpoint('successor', entry.memory_id, path[0]['incarnation_id']),
            ))

    def _reopen(self, entry, correction):
        opened_instance = entry.reopened_instance()
        if opened_instance is not None:
            if correction is None and not entry.description_erased:
                self.faults.add(entry.event_id)
            else:
                self.state.remember(entry.memory_id, self.current, incarnation=opened_instance)

    def _close_target(self, entry, correction, identity):
        before = _retirement_snapshot(entry.preimage)
        if not before.agrees(self.current) or not self.state.permits(entry.memory_id, before):
            self.faults.add(identity)
        self.state.remember(entry.memory_id, _closed_retirement(entry, correction.operation),
                            incarnation=entry.preimage.get('incarnation_id'))
        if identity not in self.opened and correction.operation.winner_id is not None:
            self._open_winner(correction.operation, identity)

    def _open_winner(self, operation, identity):
        winner = operation.winner_id
        self.opened.add(identity)
        disposition = operation.disposition
        before = operation.winner.preimage
        if before is not None and winner in self.state:
            if not self.state.permits(winner, _retirement_snapshot(before), partial=True):
                self.faults.add(identity)
        if disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
            self.state.remember(winner, self.current, incarnation=operation.winner_incarnation)
        elif disposition is WinnerDisposition.REUSED_CURRENT and not self.state.permits(winner, self.current):
            self.faults.add(identity)

    def _undo_winner(self, entry, operation, identity):
        winner = operation.winner_id
        before = operation.winner.preimage if operation.winner is not None else None
        after = _retirement_snapshot(entry.state_after)
        if operation.disposition is WinnerDisposition.REUSED_CURRENT:
            if not self.state.permits(winner, after, partial=True):
                self.faults.add(identity)
            return
        if operation.disposition is WinnerDisposition.REOPENED_RETIRED and before is not None:
            if not after.agrees(_retirement_snapshot(before), partial=True):
                self.faults.add(identity)
        elif operation.disposition is WinnerDisposition.CREATED and not after.agrees(
            _Retirement(format_time(entry.at), None, None, TERMINAL_SUCCESSION),
            # Undos written before corrections were described need not record the replacement's route.
            partial=operation.description is UNKNOWN,
        ):
            self.faults.add(identity)
        self.state.remember(winner, after)

    def _undo_target(self, entry, correction, identity):
        operation = correction.operation
        winner = operation.winner_id
        source = next(item for item in correction.targets if item.memory_id == entry.memory_id)
        after = _retirement_snapshot(source.preimage)
        if (operation.description is not UNKNOWN
                and not _retirement_snapshot(entry.state_after).agrees(after, partial=True)):
            self.faults.add(identity)
        if not self.state.matches(entry.memory_id, _closed_retirement(source, operation), partial=True):
            self.faults.add(identity)
        self.state.remember(entry.memory_id, after)
        # Earlier producers retained a created winner and could give
        # it a reverse pointer. Preserve that historical evidence.
        if (operation.description is UNKNOWN and operation.disposition is WinnerDisposition.CREATED
                and winner is not None and self.state.matches(winner, self.current)):
            self.state.remember(winner, _Retirement(format_time(entry.at),
                entry.memory_id if operation.kind == 'replace' else None, None, None, False))

    def compare_records(self, records, entries):
        # Administrative routes are current-state overlays; applying them while
        # replaying earlier decisions would rewrite their historical preimages.
        surviving_routes = {
            (entry.memory_id, entry.correction_ref, format_time(entry.at)): route
            for entry in entries if entry.kind == 'applied' and (route := entry.erasure_route) is not None
        }
        self.faults.update(self.state.conflicts(records, surviving_routes))
        self._check_retirement_owners(records)

    def _check_retirement_owners(self, records):
        for record in records.values():
            if record.closed_by is not None:
                correction = self.corrections.get(record.closed_by)
                if correction is None or not any(
                    entry.memory_id == record.id and owns_retirement(record, entry.correction_ref, entry.at)
                    for entry in correction.targets
                ):
                    self.faults.add(record.id)
