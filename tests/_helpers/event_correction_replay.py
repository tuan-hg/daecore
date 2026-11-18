"""Independent reader for comparing correction decisions with the original event representation in tests."""
from __future__ import annotations

from collections.abc import Iterator

from daecore.memory.records.correction_history.derivation import (
    Correction,
    DerivedState,
    History,
    RouteObservation,
    compare,
    derive,
)
from daecore.memory.records.correction_history.operations import UNKNOWN, Operation
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time
from tests._helpers.event_correction_operation import CorrectionHistory
from tests._helpers.event_history_entry import HistoryEntry


def correction_state_conflicts(records: dict[str, MemoryRecord], events: list[MemoryEvent]) -> set[str]:
    """Every correction, entry and record whose stored state disagrees with retained history."""
    return compare(derive(decode(events)), records).conflicts


def decode(events: list[MemoryEvent]) -> History:
    """The derivation's facts from stored entries in append order; a group that cannot be proved is a fault."""
    entries = [HistoryEntry(event) for event in events]
    faults: set = set()
    groups, histories = _group_correction_history(entries, faults)
    corrections, closing = {}, {}
    for identity, group in groups.items():
        try:
            history = CorrectionHistory(identity, [entry.event for entry in group])
            assessment = history.assessment()
            operation = assessment.operation
            if assessment.complete:
                winner_history = histories.get(operation.winner_id, [])
                history.owned_effects(winner_history)
                if assessment.canceled:
                    history.canceled_effects(winner_history)
        except (ValueError, TypeError, KeyError, StopIteration):
            faults.add(identity)
            continue
        targets = {id(entry): _ClosingEntry(entry.event, operation) for entry in group if entry.step == 'close'}
        closing.update(targets)
        older = assessment.description is UNKNOWN
        # History written before corrections were described recorded no undo states, and its undo kept the
        # replacement it had created.
        corrections[identity] = Correction(operation, tuple(targets.values()), undo_records_states=not older,
                                           undo_retains_created_winner=older)
    steps = tuple(closing.get(id(entry), entry) for entry in entries)
    return History(corrections, steps, _RecordedRoutes(entries), frozenset(faults))


class _ClosingEntry(HistoryEntry):
    """A retired target's entry of an accepted correction, which knows what that correction made of its target."""

    __slots__ = ('operation',)

    def __init__(self, event: MemoryEvent, operation: Operation) -> None:
        super().__init__(event)
        self.operation = operation

    def closed(self) -> DerivedState:
        """The state the correction gave this target; an unknown replacement leaves the route unknown, a forgotten
        one leaves it unavailable."""
        operation = self.operation
        winner, incarnation = operation.winner_id, operation.winner_incarnation
        known = winner is None or incarnation is not None
        redacted = self.replacement_redacted
        route = (UNAVAILABLE_SUCCESSION if redacted else TERMINAL_SUCCESSION
                 if winner is None else SuccessionEndpoint('successor', winner, incarnation) if known else None)
        return DerivedState(format_time(self.at), None if redacted else winner, operation.public_id, route, known)


class _RecordedRoutes:
    """The routes forgetting recorded on retired targets' entries, read each time the comparison asks for them."""

    def __init__(self, entries: list[HistoryEntry]) -> None:
        self._entries = entries

    def __iter__(self) -> Iterator[RouteObservation]:
        for entry in self._entries:
            if entry.kind == 'applied' and (route := entry.erasure_route) is not None:
                yield RouteObservation(entry.memory_id, entry.correction_ref, format_time(entry.at), route)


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


__all__ = ['correction_state_conflicts', 'decode']
