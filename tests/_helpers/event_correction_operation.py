"""Read correction answers from original event groups for the conversion comparison."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.memory.records.authorship import ATTRIBUTION_FIELDS
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.operations import (
    ERASED,
    STEP_KINDS,
    UNKNOWN,
    AppliedEntry,
    CorrectionAssessment,
    Operation,
    Ownership,
    Participant,
    Transition,
)
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.event_correction_occurrence import (
    CORRECTION_HISTORY_TYPES,
    CorrectionOccurrence,
    canceled_operation_effects,
    owned_winner_effects,
    read_occurrence,
    verify_canceled_effects,
)


def transition(event: MemoryEvent, position: int | None = None) -> Transition:
    """The typed step a stored history entry records."""
    metadata = event.metadata or {}
    return Transition(STEP_KINDS[event.event_type], event.record_id, event.event_id, event.created_at, event.reason,
                      metadata.get('correction_id'), metadata.get('winner_id'), position)


@dataclass(frozen=True, slots=True)
class CreatedReplacementState:
    """What an undo recorded about the replacement its correction had created, when it set it aside.

    Each value is read from the recorded state only when asked for, so a check that never needs one does not
    fail on a malformed record.
    """

    recorded: Any

    @property
    def incarnation_id(self) -> Any:
        return self.recorded.get('incarnation_id')

    @property
    def semantic_digest(self) -> Any:
        return self.recorded.get('semantic_digest')


def _target(event: MemoryEvent) -> Participant:
    # Older entries were never checked, so their captured state may be missing or of another shape.
    snapshot = event.metadata.get('snapshot')
    instance = snapshot.get('incarnation_id') if isinstance(snapshot, dict) else None
    return Participant('target', event.record_id, instance if instance is not None else UNKNOWN,
                       snapshot, event.event_id)


def _assessment(occurrence: CorrectionOccurrence) -> CorrectionAssessment:
    header = occurrence.header
    described = header.metadata['operation'] if header is not None else None
    if occurrence.winner_id is not None:
        instance = occurrence.winner_incarnation_id
        winners = (Participant('winner', occurrence.winner_id, instance if instance is not None else UNKNOWN,
                               occurrence.winner_before),)
    elif any(event.metadata.get('winner_erased') is True for event in occurrence.targets):
        winners = (Participant('winner', ERASED, ERASED, None),)
    elif occurrence.mode != 'retire':
        winners = (Participant('winner', UNKNOWN, UNKNOWN, None),)
    else:
        winners = ()
    operation = Operation(
        public_id=occurrence.correction_id, kind=occurrence.mode,
        at=header.created_at if header is not None else None,
        reason=header.reason if header is not None else None,
        attribution=({key: header.metadata[key] for key in ATTRIBUTION_FIELDS if key in header.metadata}
                     if header is not None else {}),
        assertion=None,
        recorded_on=header.record_id if header is not None else None,
        participants=(*(_target(event) for event in occurrence.targets), *winners),
        disposition=occurrence.winner_disposition if occurrence.winner_disposition is not None else UNKNOWN,
        ownership=Ownership(header.event_id, occurrence.owned_event_ids) if header is not None else None,
        forgotten_targets=described.get('forgotten_targets', 0) if described is not None else None,
        incoming_before=described['incoming_before'] if described is not None else None,
    )
    return CorrectionAssessment(
        operation, complete=occurrence.complete, canceled=occurrence.canceled,
        description='kept' if header is not None else UNKNOWN if occurrence.legacy else ERASED,
    )


class CorrectionHistory:
    """One correction's retained history in the caller's snapshot."""

    def __init__(self, correction_id: str, events: list[MemoryEvent]) -> None:
        self.correction_id = correction_id
        self._events = list(events)
        self._occurrence: CorrectionOccurrence | None = None

    def __bool__(self) -> bool:
        return bool(self._events)

    @property
    def event_ids(self) -> frozenset[str]:
        return frozenset(event.event_id for event in self._events)

    @property
    def undone(self) -> bool:
        return any(event.event_type is MemoryEventType.CORRECTION_REVERTED for event in self._events)

    def transitions(self) -> tuple[Transition, ...]:
        """Every retained step, in append order."""
        return tuple(transition(event) for event in self._events)

    def applied(self) -> tuple[AppliedEntry, ...]:
        """Each retired target's entry, including one an undo since minimized, in append order."""
        entries = []
        for event in self._events:
            if event.event_type in CORRECTION_HISTORY_TYPES:
                metadata = event.metadata or {}
                target = metadata.get('target_id')
                entries.append(AppliedEntry(event.record_id, target if isinstance(target, str) else None,
                                            isinstance(target, str) and isinstance(metadata.get('snapshot'), dict)))
        return tuple(entries)

    def _read(self) -> CorrectionOccurrence:
        if self._occurrence is None:
            self._occurrence = read_occurrence(self._events)
        return self._occurrence

    def assessment(self) -> CorrectionAssessment:
        """The whole correction, proved from its retained history, with what that history proves of it.

        Malformed history raises, including an undo that does not match the correction it names.
        """
        return _assessment(self._read())

    def operation(self) -> Operation:
        """The whole correction's facts, from the same proved read; malformed history raises."""
        return self.assessment().operation

    def owned_effects(self, winner_history: list[MemoryEvent]) -> list[MemoryEvent]:
        """The replacement's history entries this correction owns, each proved exactly."""
        return owned_winner_effects(self._read(), winner_history)

    def canceled_effects(self, winner_history: list[MemoryEvent]) -> set[str]:
        """Every entry a fully undone correction and its undo wrote, so later proofs can pass over them."""
        return canceled_operation_effects(self._read(), self._events, winner_history)

    def inverse_applied(self, inverse_ids: set[str], *, correction_id: str, anchor_event_id: str,
                        commitment: str) -> bool:
        """Whether this snapshot holds the undo a sealed cancellation decision describes.

        The decision supplies every identity it binds, its own correction id included; an entry with one of its
        undo identities that is not that exact undo raises. No such entry is no proof that the undo applied.
        """
        inverse = [event for event in self._events if event.event_id in inverse_ids]
        binding = {'correction_id': correction_id, 'operation_head': anchor_event_id,
                   'cancellation_commitment': commitment}
        for event in inverse:
            if (event.event_type is not MemoryEventType.CORRECTION_REVERTED
                    or any(event.metadata.get(key) != expected for key, expected in binding.items())):
                raise CorrectionHistoryError('the cancellation lacks its bound canonical inverse')
        return bool(inverse)

    def compensating_effects(self, inverse_ids: set[str], effects: list[MemoryEvent], winner_history: list[MemoryEvent],
                             *, correction_id: str, winner_id: str | None, anchor_event_id: str,
                             compensating_ids: set[str]) -> set[str]:
        """The replacement's entries that undo wrote to compensate, proved against the effects it canceled."""
        inverse = [event for event in self._events if event.event_id in inverse_ids]
        return verify_canceled_effects(effects, inverse, winner_history, correction_id=correction_id,
                                       winner_id=winner_id, header_id=anchor_event_id, compensating_ids=compensating_ids)

    def created_replacement_state(self) -> CreatedReplacementState:
        """What the undo recorded about the replacement it created, from the undo entry on the describing memory."""
        recorded_on = self._read().header.record_id
        head = next(event for event in self._events
                    if event.event_type is MemoryEventType.CORRECTION_REVERTED and event.record_id == recorded_on)
        return CreatedReplacementState(head.metadata.get('winner_after', {}))


def named_corrections(events: list[MemoryEvent]) -> list[str | None]:
    """The correction each history entry names, in order; None for an entry that names none."""
    return [(event.metadata or {}).get('correction_id') for event in events]
