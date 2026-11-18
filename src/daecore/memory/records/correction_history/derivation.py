"""One derivation of what every memory's retirement state should be, from typed correction facts.

The derivation walks a timeline of steps in append order: a correction retiring each target (the first that reaches
it also opens the replacement), an undo restoring a target or its replacement, an assertion reopening a retired
replacement, a readoption, a staged replacement abandoned. It resolves each final period's route from its evidence.
It never reads stored entries. A decoder supplies the steps, including older history formats as explicit facts. Damaged
evidence is a fault reported under the identity it belongs to, at the step that needed it; it is never read as an
unknown value. What a step leaves unknown stays explicit: a route that cannot be compared, an instance the step did
not observe.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time

from .contracts import WinnerDisposition
from .operations import UNKNOWN, UNOBSERVED, Operation, owns_retirement
from .snapshots import retirement_state

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

_FAULTS = (ValueError, TypeError, KeyError, StopIteration)


@dataclass(frozen=True)
class DerivedState:
    """A memory's retirement state: when it stopped being current, what closed it, what replaced it, its route.

    ``route_known`` is False when the evidence never established the route; such a state still fixes the period.
    ``closing`` names the operation that closed the period when it has no public correction id (an abandoned
    staging, for one); a period is identified by it, or else by ``closed_by``. A decoded memory exposes
    the public correction ID. Its database row also holds the local closing operation key.
    """

    invalid_at: str | None
    superseded_by: str | None
    closed_by: str | None
    succession: SuccessionEndpoint | None
    route_known: bool = True
    closing: Any = None

    @property
    def period(self) -> tuple[Any, str | None]:
        """The closed validity period this state is in: its closing operation and its retirement time."""
        return (self.closing if self.closing is not None else self.closed_by, self.invalid_at)

    @property
    def route_comparable(self) -> bool:
        return self.route_known and self.succession != UNAVAILABLE_SUCCESSION

    def agrees(self, other: DerivedState | None, *, partial: bool = False, stored: bool = False) -> bool:
        """Whether ``other`` is the same period; ``partial`` relaxes only a route either side cannot compare.

        ``stored`` says ``other`` came from a decoded memory, which exposes the period's public owner.
        """
        if other is None:
            return False
        if (self.invalid_at, self.closed_by) != (other.invalid_at, other.closed_by):
            return False
        if not stored and self.period != other.period:
            return False
        # Missing routing evidence can relax a relationship comparison, never
        # the distinction between an open and a closed validity period.
        if partial and not all((self.route_comparable, other.route_comparable)):
            return True
        return (self.superseded_by, self.succession) == (other.superseded_by, other.succession)

    def with_surviving_route(self, route: SuccessionEndpoint | None) -> DerivedState:
        """This state with a route forgetting recorded, when its own route cannot be compared."""
        if route is None or self.route_comparable:
            return self
        return self.with_route(route)

    def with_route(self, route: SuccessionEndpoint) -> DerivedState:
        return replace(self, superseded_by=route.target_id, succession=route, route_known=True)

    def at_observed_period(self, prior: DerivedState) -> DerivedState:
        """Bind a public-only snapshot to the period observed when the snapshot was taken."""
        if (self.closing is None and prior.closing is not None
                and prior.agrees(self, partial=True, stored=True)):
            return replace(self, closing=prior.closing)
        return self

    @classmethod
    def from_captured(cls, captured: Any) -> DerivedState:
        """The state a correction captured for a participant; a capture without one raises."""
        if not isinstance(captured, dict) or not {'invalid_at', 'superseded_by'} <= captured.keys():
            raise ValueError('missing retirement snapshot')
        value = captured.get('succession')
        return cls(captured['invalid_at'], captured['superseded_by'], captured.get('closed_by'),
                   SuccessionEndpoint.from_dict(value) if value is not None else None,
                   'succession' in captured or captured['invalid_at'] is None)


OPEN = DerivedState(None, None, None, None)


def observed(instance: Any) -> Any:
    """An instance a step recorded: a recorded null is an instance that is unknown, not one the step did not see."""
    return UNKNOWN if instance is None else instance


@dataclass(frozen=True)
class AdoptionSlot:
    """One position of a readoption's reviewed path: a memory as it stood, or an erased position."""

    memory_id: str | None
    instance: Any
    before: DerivedState | None

    @property
    def erased(self) -> bool:
        return self.memory_id is None


class Step(Protocol):
    """One timeline entry as the derivation reads it; a fact the entry cannot supply raises when asked for.

    A decoder implements the facts its steps' kinds use. ``fault_ref`` names what a fault in the step is reported
    under: a stored entry, or an operation that has no entry of its own.
    """

    fault_ref: Any
    memory_id: str
    at: datetime
    correction_ref: Any
    step: Literal['close', 'unknown_retirement', 'undo_target', 'undo_replacement', 'adopt', 'abandon', 'other']
    description_erased: bool

    def reopened_instance(self) -> str | None: ...
    def before(self) -> DerivedState: ...
    def captured_instance(self) -> Any: ...
    def closed(self) -> DerivedState: ...
    def after(self) -> DerivedState: ...
    def path(self) -> list[AdoptionSlot]: ...
    def staged_instance(self) -> Any: ...
    def created_at(self) -> str: ...


@dataclass(frozen=True)
class Correction:
    """A correction's proved facts, the steps that retired its targets in append order, and what its undo records.

    ``undo_records_states``: its undo entries record the state each one left, so they are checked against it.
    ``undo_retains_created_winner``: its undo kept the replacement it had created, closed and possibly pointing back
    at the restored target, instead of removing it; set for history written before corrections were described.
    """

    operation: Operation
    targets: tuple[Step, ...]
    undo_records_states: bool = True
    undo_retains_created_winner: bool = False
    created_winner_closing: Any = None


@dataclass(frozen=True)
class RouteObservation:
    """A route forgetting recorded for one closed period, without a time or position of its own."""

    memory_id: str
    closing: Any
    invalid_at: str
    route: SuccessionEndpoint
    instance: Any = UNOBSERVED


@dataclass(frozen=True)
class History:
    """Everything the derivation reads: accepted corrections, the ordered timeline, recorded routes, and the faults
    found while reading them. Recorded routes resolve the final periods after replay.

    ``scope`` names the memories a history was read for. Such a history holds every decision that names one of
    them and no other, so it establishes those memories' states and nothing about the other memories its decisions
    name. Without a scope the history is the whole store's.
    """

    corrections: Mapping[str, Correction]
    steps: tuple[Step, ...]
    observations: Iterable[RouteObservation]
    faults: frozenset[Any]
    scope: frozenset[str] | None = None


@dataclass(frozen=True)
class _Expected:
    """What the derivation knows of one memory: its state, and the instance a step observed, if any."""

    state: DerivedState
    instance: Any = UNOBSERVED

    def agrees_with_instance(self, instance: Any) -> bool:
        if self.instance is UNOBSERVED or instance is UNOBSERVED:
            return True
        return self.instance == instance

    def matches_record(self, record: MemoryRecord | None) -> bool:
        if record is None:
            return False
        desired = self.state
        actual = DerivedState.from_captured(retirement_state(record))
        if not desired.agrees(actual, partial=not desired.route_known, stored=True):
            return False
        # An instance a step recorded as unknown constrains nothing about today's record.
        # Adoption compares that same unknown instance strictly with its preimage.
        if self.instance is UNKNOWN:
            return True
        return self.agrees_with_instance(record.incarnation_id)


@dataclass
class Derivation:
    """The expected state of every memory the timeline establishes, and the faults found deriving it."""

    expected: dict[str, _Expected] = field(default_factory=dict)
    faults: set[Any] = field(default_factory=set)
    # The periods each accepted correction closed, as (memory, retirement time): what proves a record's owner.
    closings: dict[str, tuple[tuple[str, datetime], ...]] = field(default_factory=dict)

    def resolve_routes(self, routes: Iterable[RouteObservation]) -> None:
        """Apply the surviving routing evidence of each final period to the state that can be rebuilt."""
        by_period = {(route.memory_id, route.closing, route.invalid_at): route for route in routes}
        for identity, expected in self.expected.items():
            route = by_period.get((identity, *expected.state.period))
            if route is not None and expected.agrees_with_instance(route.instance):
                self.remember(identity, expected.state.with_surviving_route(route.route))

    def remember(self, identity: str, state: DerivedState, *, instance: Any = UNOBSERVED) -> None:
        """Set a memory's expected state; a step that observed no instance keeps the one already known."""
        previous = self.expected.get(identity)
        if instance is UNOBSERVED and previous is not None:
            instance = previous.instance
        self.expected[identity] = _Expected(state, instance)

    def permits(self, identity: str, state: DerivedState, *, partial: bool = False, instance: Any = UNOBSERVED) -> bool:
        """Whether ``state`` (and ``instance``) can be what the memory was; anything is, for a memory not yet seen."""
        previous = self.expected.get(identity)
        if previous is None:
            return True
        if not previous.state.agrees(state, partial=partial):
            return False
        return previous.agrees_with_instance(instance)

    def matches(self, identity: str, state: DerivedState, *, partial: bool = False) -> bool:
        """Whether the memory is known to be in ``state``."""
        return identity in self.expected and self.expected[identity].state.agrees(state, partial=partial)


def derive(history: History) -> Derivation:
    """Every memory's expected state after the timeline, in append order, with the faults found on the way."""
    derivation = Derivation(faults=set(history.faults),
                            closings={identity: tuple((step.memory_id, step.at) for step in correction.targets)
                                      for identity, correction in history.corrections.items()})
    _Walk(history.corrections, derivation, history.scope).run(history.steps)
    derivation.resolve_routes(history.observations)
    return derivation


@dataclass(frozen=True)
class Comparison:
    """What comparing a derivation with stored records found, and which memories it compared."""

    conflicts: set[Any]
    # Memories whose stored state was compared with an expected state. Every retired memory's closing correction
    # is also checked for a retained witness, whether or not its state was compared.
    compared: frozenset[str]


def needs_closing_witness(*, owned: bool, retired_at, closed_by) -> bool:
    """A mirror's source can end its validity. A named correction always needs its decision."""
    return closed_by is not None or (owned and retired_at is not None)


def compare(derivation: Derivation, records: Mapping[str, MemoryRecord]) -> Comparison:
    """Compare every expected state with its stored record, and every recorded closing owner with its witness."""
    conflicts = set(derivation.faults)
    for identity, expectation in derivation.expected.items():
        if not expectation.matches_record(records.get(identity)):
            conflicts.add(identity)
    for record in records.values():
        if record.closed_by is None:
            continue
        closings = derivation.closings.get(record.closed_by)
        if closings is None or not any(memory_id == record.id and owns_retirement(record, record.closed_by, at)
                                       for memory_id, at in closings):
            conflicts.add(record.id)
    return Comparison(conflicts, frozenset(derivation.expected))


class _Walk:
    """One ordered pass over the timeline.

    With a scope, a step establishes and checks only the memories in it. The other memories a decision names
    are never remembered: their own histories were not read, so nothing here can be held against them.
    """

    def __init__(self, corrections: Mapping[str, Correction], derivation: Derivation,
                 scope: frozenset[str] | None = None) -> None:
        self.corrections = corrections
        self.derivation = derivation
        self.scope = scope
        self.opened: set[str] = set()
        self.before_reopening: dict[str, DerivedState] = {}

    def run(self, steps: Iterable[Step]) -> None:
        for step in steps:
            self.apply(step)

    def fault(self, identity: Any) -> None:
        self.derivation.faults.add(identity)

    def within(self, identity: str | None) -> bool:
        return self.scope is None or identity in self.scope

    def remember(self, identity: str, state: DerivedState, *, instance: Any = UNOBSERVED) -> None:
        if self.within(identity):
            self.derivation.remember(identity, state, instance=instance)

    def apply(self, step: Step) -> None:
        if step.step in ('adopt', 'unknown_retirement', 'abandon'):
            if step.step != 'adopt' and not self.within(step.memory_id):
                return
            try:
                if step.step == 'unknown_retirement':
                    if not self.derivation.permits(step.memory_id, OPEN):
                        self.fault(step.fault_ref)
                    self.derivation.remember(step.memory_id, step.closed(), instance=step.captured_instance())
                elif step.step == 'abandon':
                    self._abandon(step)
                else:
                    self._adopt(step)
            except _FAULTS[:3]:
                self.fault(step.fault_ref)
            return
        identity = step.correction_ref
        correction = self.corrections.get(identity) if isinstance(identity, str) else None
        try:
            if self.within(step.memory_id):
                self._reopen(step, correction)
            if correction is None:
                return
            if step.step == 'close':
                self._close_target(step, correction, identity)
            elif step.step == 'undo_replacement':
                if self.within(step.memory_id):
                    self._undo_replacement(step, correction, identity)
            elif step.step == 'undo_target':
                self._undo_target(step, correction, identity)
        except _FAULTS:
            self.fault(identity)

    def _capture(self, identity: str, state: DerivedState, fault_ref: Any, instance: Any = UNOBSERVED) -> DerivedState:
        previous = self.derivation.expected.get(identity)
        if previous is None:
            return state
        if previous.agrees_with_instance(instance):
            bound = state.at_observed_period(previous.state)
            if previous.state.agrees(bound, partial=True):
                return bound
        self.fault(fault_ref)
        return state

    def _adopt(self, step: Step) -> None:
        path = step.path()
        derivation = self.derivation
        for slot in path:
            if slot.erased or not self.within(slot.memory_id):
                continue
            # The committed path proves the state reviewed at this
            # adoption, even if an earlier entry was removed by erasure.
            before = self._capture(slot.memory_id, slot.before, step.fault_ref, slot.instance)
            derivation.remember(slot.memory_id, before, instance=slot.instance)
        self.remember(step.memory_id, OPEN)
        terminal = path[-1]
        if len(path) > 1 and not terminal.erased and self.within(terminal.memory_id):
            route = SuccessionEndpoint('successor', step.memory_id, path[0].instance)
            derivation.remember(terminal.memory_id, derivation.expected[terminal.memory_id].state.with_route(route))

    def _abandon(self, step: Step) -> None:
        """A staged replacement whose target was forgotten: closed at its own creation, never current.

        A memory the timeline already established, by activating it or otherwise, was not a staged replacement
        that never went live; abandoning it is a fault, and its established state stands.
        """
        if step.memory_id in self.derivation.expected:
            self.fault(step.fault_ref)
            return
        self.derivation.remember(
            step.memory_id, DerivedState(step.created_at(), None, None, UNAVAILABLE_SUCCESSION, closing=step.fault_ref),
            instance=observed(step.staged_instance()))

    def _reopen(self, step: Step, correction: Correction | None) -> None:
        opened = step.reopened_instance()
        if opened is not None:
            if correction is None and not step.description_erased:
                self.fault(step.fault_ref)
            else:
                if correction is not None and step.correction_ref not in self.opened:
                    self._open_replacement(correction.operation, step.correction_ref)
                self.derivation.remember(step.memory_id, OPEN, instance=opened)

    def _close_target(self, step: Step, correction: Correction, identity: str) -> None:
        if self.within(step.memory_id):
            before = step.before()
            derivation = self.derivation
            if not before.agrees(OPEN) or not derivation.permits(step.memory_id, before):
                self.fault(identity)
            derivation.remember(step.memory_id, step.closed(), instance=step.captured_instance())
        if identity not in self.opened and correction.operation.winner_id is not None:
            self._open_replacement(correction.operation, identity)

    def _open_replacement(self, operation: Operation, identity: str) -> None:
        winner = operation.winner_id
        self.opened.add(identity)
        disposition = operation.disposition
        before = operation.winner.preimage
        derivation = self.derivation
        if before is not None:
            captured = self._capture(winner, DerivedState.from_captured(before), identity)
            if disposition is WinnerDisposition.REOPENED_RETIRED:
                self.before_reopening[identity] = captured
        if disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
            self.remember(winner, OPEN, instance=observed(operation.winner_incarnation))
        elif disposition is WinnerDisposition.REUSED_CURRENT and not derivation.permits(winner, OPEN):
            self.fault(identity)

    def _undo_replacement(self, step: Step, correction: Correction, identity: str) -> None:
        operation = correction.operation
        winner = operation.winner_id
        before = operation.winner.preimage if operation.winner is not None else None
        after = step.after()
        derivation = self.derivation
        if operation.disposition is WinnerDisposition.REUSED_CURRENT:
            if not derivation.permits(winner, after, partial=True):
                self.fault(identity)
            return
        if operation.disposition is WinnerDisposition.REOPENED_RETIRED and before is not None:
            prior = self.before_reopening.get(identity) or DerivedState.from_captured(before)
            after = after.at_observed_period(prior)
            if not after.agrees(prior, partial=True):
                self.fault(identity)
        elif operation.disposition is WinnerDisposition.CREATED and not after.agrees(
            DerivedState(format_time(step.at), None, None, TERMINAL_SUCCESSION, closing=after.closing),
            partial=not correction.undo_records_states,
        ):
            self.fault(identity)
        derivation.remember(winner, after)

    def _undo_target(self, step: Step, correction: Correction, identity: str) -> None:
        operation = correction.operation
        winner = operation.winner_id
        derivation = self.derivation
        if self.within(step.memory_id):
            source = next(item for item in correction.targets if item.memory_id == step.memory_id)
            after = source.before()
            if correction.undo_records_states and not step.after().agrees(after, partial=True):
                self.fault(identity)
            if not derivation.matches(step.memory_id, source.closed(), partial=True):
                self.fault(identity)
            derivation.remember(step.memory_id, after)
        if (correction.undo_retains_created_winner and operation.disposition is WinnerDisposition.CREATED
                and winner is not None and derivation.matches(winner, OPEN)):
            derivation.remember(winner, DerivedState(format_time(step.at),
                step.memory_id if operation.kind == 'replace' else None, None, None, False,
                closing=correction.created_winner_closing))


__all__ = ['OPEN', 'AdoptionSlot', 'Comparison', 'Correction', 'Derivation', 'DerivedState', 'History',
           'RouteObservation', 'Step', 'compare', 'derive', 'observed']
