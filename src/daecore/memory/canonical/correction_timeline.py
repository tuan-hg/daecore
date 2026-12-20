"""Verify correction timeline entries and reconstruct retirement steps in append order."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.derivation import (
    AdoptionSlot,
    DerivedState,
    RouteObservation,
    observed,
)
from daecore.memory.records.correction_history.operations import (
    UNOBSERVED,
    Absent,
    Participant,
)
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time

from .correction_proof import StoredOperation, stored_time


class _RowStep:
    """Use decision time for changes and undo time for restorations. A reused winner keeps later changes."""

    def __init__(self, stored: StoredOperation, place: int | None, step: str, entry_id: str, at) -> None:
        self.stored, self.place, self.step, self.fault_ref, self.at = stored, place, step, entry_id, at
        operation = stored.assessment.operation
        self.correction_ref = operation.public_id
        part = operation.participants[place] if place is not None else operation.participants[0]
        self.memory_id = part.known_id
        self.description_erased = stored.assessment.description is Absent.ERASED

    @property
    def _part(self) -> Participant:
        return self.stored.assessment.operation.participants[self.place]

    def reopened_instance(self) -> str | None:
        return self._part.incarnation_id if self.step == 'other' else None

    def before(self):
        return DerivedState.from_captured(self._part.preimage)

    def captured_instance(self):
        if self.step == 'unknown_retirement':
            # A historical notice without a capture observed no instance at this step.
            return self._part.known_incarnation or UNOBSERVED
        captured = self._part.preimage
        return observed(captured.get('incarnation_id') if isinstance(captured, dict) else None)

    def closed(self):
        operation = self.stored.assessment.operation
        evidence = self.stored.route_evidence.get(self.place)
        if self.step == 'unknown_retirement':
            route = evidence.route if evidence is not None and evidence.basis == 'recorded' else UNAVAILABLE_SUCCESSION
            return DerivedState(format_time(self.at), route.target_id, operation.public_id, route,
                                route_known=evidence is not None, closing=self.stored.key)
        return self._replacement_route(operation, evidence)

    def _replacement_route(self, operation, evidence):
        redacted = _route_erased(operation.winner, evidence)
        winner_id, incarnation = operation.winner_id, operation.winner_incarnation
        known = winner_id is None or incarnation is not None
        if redacted:
            route = UNAVAILABLE_SUCCESSION
        elif winner_id is None:
            route = TERMINAL_SUCCESSION
        elif known:
            route = SuccessionEndpoint('successor', winner_id, incarnation)
        else:
            route = evidence.route if evidence is not None else None
        return DerivedState(format_time(self.at), None if redacted else winner_id, operation.public_id, route,
                            known or (evidence is not None and not redacted))

    def path(self):
        return [AdoptionSlot(None, None, None) if part.memory_id is Absent.ERASED
                else AdoptionSlot(part.memory_id, observed(part.known_incarnation), DerivedState.from_captured(part.preimage))
                for part in self.stored.assessment.operation.path]


def _route_erased(winner, evidence):
    if winner is not None and winner.memory_id is Absent.ERASED:
        return True
    return evidence is not None and evidence.basis == 'forgotten'


Timeline = Mapping[str, tuple[int, str, str, str]]
"""Timeline entries by id: each entry's place (``rowid``), kind, recorded time and memory."""


def _decision_entries(stored: StoredOperation):
    """The entries a decision and its undo hold, with the memory each is on and the kinds of entry it can be."""
    operation = stored.assessment.operation
    participants, undo = operation.participants, stored.cancellation
    if operation.kind == 'readopt':
        yield operation.public_id, operation.recorded_on, ('readopted',)
    yield from _participant_entries(operation)
    if undo is not None:
        for place, entry in undo.undo_entries.items():
            yield entry, participants[place].known_id, ('correction_reverted',)


def _participant_entries(operation):
    participants = operation.participants
    if operation.kind == 'readopt':
        if participants[0].event_id not in (None, operation.public_id):
            raise CorrectionHistoryError('the adopted memory must hold its own assertion')
        participants = participants[1:]
    for part in participants:
        if part.event_id is None:
            continue
        if part.role == 'target':
            yield part.event_id, part.known_id, ('superseded', 'canceled_correction')
        else:
            yield part.event_id, part.known_id, ('correction_participant',)


def _effect_entries(stored: StoredOperation):
    """The entries a decision and its undo wrote on its replacement, with the kinds of entry each can be."""
    operation, undo = stored.assessment.operation, stored.cancellation
    for effect in stored.effects:
        yield effect, operation.winner_id, ('reaffirmed', 'citations_changed')
    for effect in (undo.compensating_ids if undo is not None else ()):
        yield effect, operation.winner_id, ('citations_changed',)


def _require_held(entries, timeline: Timeline) -> None:
    for entry, memory_id, kinds in entries:
        if entry not in timeline:
            raise CorrectionHistoryError('the rows name an entry the timeline does not hold')
        if timeline[entry][3] != memory_id or timeline[entry][1] not in kinds:
            raise CorrectionHistoryError('an entry the operation holds is not the one its rows describe')


def prove_timeline(stored: StoredOperation, timeline: Timeline) -> None:
    """Require each entry on its own memory and a matching complete undo for canceled retirements."""
    operation = stored.assessment.operation
    _require_held(_decision_entries(stored), timeline)
    _require_anchor(operation, timeline)
    _require_cancellation(operation, stored.cancellation, timeline)


def _require_anchor(operation, timeline):
    anchor = operation.ownership.anchor_event_id if operation.ownership is not None else None
    if anchor is None:
        return
    if anchor in {part.event_id for part in operation.targets} and anchor in timeline:
        return
    if anchor in timeline:
        raise CorrectionHistoryError('the decision is described by an entry that is not one of its own')
    if not operation.forgotten_targets:
        raise CorrectionHistoryError('the entry describing the decision is gone though none of its targets was forgotten')


def _require_cancellation(operation, undo, timeline):
    retiring = [part.event_id for part in operation.targets if part.event_id is not None]
    kinds = {timeline[entry][1] for entry in retiring}
    if 'canceled_correction' not in kinds:
        return
    if len(kinds) > 1 or undo is None:
        raise CorrectionHistoryError('a canceled correction requires its matching complete undo audit')
    _require_cancellation_time(undo.decided_at, timeline, retiring)


def _require_cancellation_time(decided_at, timeline, retiring):
    if any(decided_at < stored_time(timeline[entry][2], required=True) for entry in retiring):
        raise CorrectionHistoryError('a canceled correction requires its actual cancellation time')


def operation_steps(stored: StoredOperation, timeline: Timeline):
    """Only decisions with unknown time fall back to individual entry times."""
    operation = stored.assessment.operation
    undo = stored.cancellation
    prove_timeline(stored, timeline)
    _require_held(_effect_entries(stored), timeline)

    def place_of(entry_id: str, decided) -> tuple[int, Any]:
        rowid, _kind, own, _memory = timeline[entry_id]
        return rowid, decided if decided is not None else stored_time(own, required=True)

    if operation.kind == 'readopt':
        rowid, at = place_of(operation.public_id, operation.at)
        return [(rowid, _RowStep(stored, None, 'adopt', operation.public_id, at))], [], []
    closing, observations = _closings(stored, place_of)
    steps = list(closing)
    steps.extend(_reopenings(stored, timeline, place_of))
    for place, entry in (undo.undo_entries.items() if undo is not None else ()):
        role = operation.participants[place].role
        if role == 'winner' and operation.disposition is WinnerDisposition.REUSED_CURRENT:
            continue
        rowid, at = place_of(entry, undo.decided_at)
        steps.append((rowid, _RowStep(stored, place, 'undo_replacement' if role == 'winner' else 'undo_target',
                                      entry, at)))
    return steps, closing, observations


def _reopenings(stored, timeline, place_of):
    operation = stored.assessment.operation
    if operation.disposition is not WinnerDisposition.REOPENED_RETIRED:
        return
    if not isinstance(operation.winner_incarnation, str):
        return
    place = operation.participants.index(operation.winner)
    for effect_id in stored.effects:
        if timeline[effect_id][1] == MemoryEventType.REAFFIRMED.value:
            rowid, at = place_of(effect_id, operation.at)
            yield rowid, _RowStep(stored, place, 'other', effect_id, at)


def _closings(stored, place_of):
    operation = stored.assessment.operation
    closing, observations = [], []
    notice = operation.public_id is None or operation.kind == 'unknown'
    for place, part in enumerate(operation.participants):
        if part.role != 'target' or part.event_id is None:
            continue
        rowid, at = place_of(part.event_id, operation.at)
        # A notice establishes a closing step only with evidence of its route.
        evidence = stored.route_evidence.get(place)
        if notice and evidence is None:
            continue
        kind = 'unknown_retirement' if notice else 'close'
        step = _RowStep(stored, place, kind, part.event_id, at)
        closing.append((rowid, step))
        if evidence is None or evidence.basis != 'forgotten':
            continue
        owner = stored.key if notice else operation.public_id
        observations.append(RouteObservation(part.known_id, owner, format_time(at), evidence.route,
                                             step.captured_instance()))
    return closing, observations
