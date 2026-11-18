"""Prepare the decision and the ordered timeline entries that one writer saves together."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..contracts import MemoryEventType, memory_event_id
from ..schema import MemoryEvent
from .contracts import (
    WinnerDisposition,
)
from .operations import Operation, Ownership, Participant
from .snapshots import retirement_state

if TYPE_CHECKING:
    from ..schema import MemoryRecord

@dataclass(frozen=True, slots=True)
class PreparedRecording:
    """One correction or readoption ready to commit: its facts, and every entry the commit writes, in order.

    The entries begin with those rendered from the facts. A readoption's citation changes follow them in the same
    transaction without being its facts: what an operation owns is in its facts, never inferred from this order.
    """

    operation: Operation
    entries: tuple[MemoryEvent, ...]


def prepare_correction(
    *, correction_id: str, mode: str, reason: str, at: datetime, attribution: Mapping[str, Any],
    target_ids: Sequence[str], snapshots: Mapping[str, dict], winner_id: str | None, winner_incarnation: str | None,
    disposition: WinnerDisposition, winner_before: dict | None, incoming_before: list | None,
    assertions: Sequence[MemoryEvent], citation_effects: Sequence[MemoryEvent],
) -> PreparedRecording:
    """One correction's facts, from what its writer captured, with the entries rendered from them.

    Each target and replacement gets one entry id. The first target anchors the decision. Its owned effects are
    the assertions followed by the citation changes on the replacement. Copies of the captured states keep later
    mutations of the writer's values out of the recorded facts.
    """
    event_ids = [memory_event_id() for _target in target_ids]
    targets = tuple(Participant('target', target_id, snapshots[target_id]['incarnation_id'],
                                deepcopy(snapshots[target_id]), event_id)
                    for target_id, event_id in zip(target_ids, event_ids, strict=True))
    winners = ((Participant('winner', winner_id, winner_incarnation, deepcopy(winner_before), memory_event_id()),)
               if winner_id is not None else ())
    operation = Operation(
        public_id=correction_id, kind=mode, at=at, reason=reason, attribution=dict(attribution), assertion=None,
        recorded_on=target_ids[0], participants=(*targets, *winners), disposition=disposition,
        ownership=Ownership(event_ids[0], tuple(event.event_id for event in (*assertions, *citation_effects))),
        forgotten_targets=0, incoming_before=deepcopy(incoming_before),
    )
    return PreparedRecording(operation, correction_entries(operation, assertions=assertions,
                                                           citation_effects=citation_effects))


def correction_entries(operation: Operation, *, assertions: Sequence[MemoryEvent],
                       citation_effects: Sequence[MemoryEvent]) -> tuple[MemoryEvent, ...]:
    """A correction's stored entries, in commit order, from its facts and the effect entries it owns.

    Targets come first, then the replacement. The decision lists the assertions and citation changes it owns.
    """
    ownership = operation.ownership
    if tuple(event.event_id for event in (*assertions, *citation_effects)) != ownership.owned_event_ids:
        raise ValueError('the effect entries are not the ones the correction owns')
    targets = tuple(MemoryEvent(event_id=part.event_id, record_id=part.memory_id,
                                event_type=MemoryEventType.SUPERSEDED, created_at=operation.at)
                    for part in operation.targets)
    winner = operation.winner
    participation = (_participant_entry(operation, winner),) if winner is not None and winner.event_id is not None else ()
    return (*targets, *participation, *deepcopy(assertions), *citation_effects)


def _participant_entry(operation: Operation, part: Participant) -> MemoryEvent:
    # The slot indexed by this entry's id holds the decision, role and memory instance together.
    return MemoryEvent(event_id=part.event_id, record_id=part.memory_id, event_type=MemoryEventType.CORRECTION_PARTICIPANT,
                       created_at=operation.at)


def prepare_readoption(*, memory_id: str, path: Sequence[MemoryRecord], at: datetime, reason: str,
                       attribution: Mapping[str, Any], assertion: Mapping[str, Any]) -> PreparedRecording:
    """A readoption's facts, captured from its reviewed path before anything on it changes, with its entry.

    The entry's identity, minted here, is the readoption's public identity. Each path member keeps only its
    retirement fields, as they stood. The decision validates the whole path before the writer reopens it.
    """
    adoption_id = memory_event_id()
    operation = Operation(
        public_id=adoption_id, kind='readopt', at=at, reason=reason, attribution=dict(attribution),
        assertion=deepcopy(assertion), recorded_on=memory_id,
        participants=tuple(Participant('path', record.id, record.incarnation_id, retirement_state(record),
                                       adoption_id if place == 0 else memory_event_id())
                           for place, record in enumerate(path)),
        disposition=WinnerDisposition.NONE, ownership=None, forgotten_targets=0, incoming_before=None,
    )
    operation.validate_readoption()
    return PreparedRecording(operation, readoption_entries(operation))


def readoption_entries(operation: Operation) -> tuple[MemoryEvent, ...]:
    """Record the adoption once on its subject and a non-crediting entry on every other reviewed memory."""
    adoption = MemoryEvent(event_id=operation.public_id, record_id=operation.recorded_on,
                           event_type=MemoryEventType.READOPTED, created_at=operation.at)
    return (adoption, *(_participant_entry(operation, part) for part in operation.path[1:] if part.event_id is not None))


def undo_entry(*, memory_id: str, event_id: str, at: datetime) -> MemoryEvent:
    """Mark this participant's restoration at the time the undo was decided."""
    return MemoryEvent(record_id=memory_id, event_id=event_id, created_at=at,
                       event_type=MemoryEventType.CORRECTION_REVERTED)
