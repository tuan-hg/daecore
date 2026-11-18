"""Construct historical correction documents for tests of the earlier representation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import WinnerDisposition
from daecore.memory.records.correction_history.operations import Operation, Participant
from daecore.memory.records.correction_history.snapshots import retirement_state
from tests._helpers.earlier_correction_contracts import (
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
)
from tests._helpers.historical_memory_event import HistoricalEvent as MemoryEvent

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord


def correction_entries(operation: Operation, *, assertions: Sequence[MemoryEvent],
                       citation_effects: Sequence[MemoryEvent]) -> tuple[MemoryEvent, ...]:
    """A correction's stored entries, in commit order, from its facts and the effect entries it owns.

    The entries for the retired targets come first, followed by the replacement's participation, the bound
    assertions (reopenings when the replacement was retired), and any citation changes. Nothing else is read, and nothing passed in changes: each assertion is bound as a copy.
    """
    ownership = operation.ownership
    if tuple(event.event_id for event in (*assertions, *citation_effects)) != ownership.owned_event_ids:
        raise ValueError('the effect entries are not the ones the correction owns')
    anchor, recorded_on, winner = ownership.anchor_event_id, operation.recorded_on, operation.winner
    winner_incarnation = winner.incarnation_id if winner is not None else None
    description = {
        'schema_version': CORRECTION_OCCURRENCE_SCHEMA_VERSION,
        'target_ids': [part.memory_id for part in operation.targets],
        'winner_disposition': operation.disposition.value,
        'winner_incarnation_id': winner_incarnation,
        'winner_before': deepcopy(winner.preimage) if winner is not None else None,
        'incoming_before': deepcopy(operation.incoming_before),
        'owned_event_ids': list(ownership.owned_event_ids),
        # Forgetting adds the count; a correction recorded with every target present carries none.
        **({'forgotten_targets': operation.forgotten_targets} if operation.forgotten_targets else {}),
    }
    targets = [MemoryEvent(
        event_id=part.event_id,
        record_id=part.memory_id,
        event_type=MemoryEventType.SUPERSEDED,
        created_at=operation.at,
        reason=operation.reason,
        metadata={
            'correction_id': operation.public_id,
            'mode': operation.kind,
            'target_id': part.memory_id,
            'winner_id': operation.winner_id,
            'winner_incarnation_id': winner_incarnation,
            'winner_disposition': operation.disposition.value,
            'operation_head': anchor,
            'operation_head_target': recorded_on,
            **({'operation': description} if part.memory_id == recorded_on else {}),
            'snapshot': deepcopy(part.preimage),
            **operation.attribution,
        },
    ) for part in operation.targets]
    reopening = ({REOPENED_INCARNATION_KEY: winner_incarnation}
                 if operation.disposition is WinnerDisposition.REOPENED_RETIRED else {})
    bound = []
    for assertion in assertions:
        # A copy, not a new event: the assertion was validated when it was made, and binding adds no new claim.
        entry = copy(assertion)
        entry.metadata = {**deepcopy(assertion.metadata), 'operation_head': anchor,
                          'operation_head_target': recorded_on, **reopening}
        bound.append(entry)
    participation = (_participant_entry(operation, winner),) if winner is not None and winner.event_id is not None else ()
    return (*targets, *participation, *bound, *citation_effects)


def _participant_entry(operation: Operation, part: Participant) -> MemoryEvent:
    # The slot indexed by this entry's id holds the decision, role and memory instance together.
    return MemoryEvent(event_id=part.event_id, record_id=part.memory_id, event_type=MemoryEventType.CORRECTION_PARTICIPANT,
                       created_at=operation.at)


@dataclass(frozen=True, slots=True)
class UndoBinding:
    """What every entry of one undo shares: the correction, the entry that describes it, the sealed decision and
    when the undo was decided.

    ``recorded_on`` is the memory holding that describing entry, or None when forgetting removed it.
    """

    correction_id: str
    anchor_event_id: str
    recorded_on: str | None
    mode: str
    commitment: str
    attribution: Mapping[str, Any]
    at: datetime

    def _fields(self) -> dict[str, Any]:
        fields = {'correction_id': self.correction_id, 'operation_head': self.anchor_event_id,
                  'operation_head_target': self.recorded_on, 'mode': self.mode,
                  'cancellation_commitment': self.commitment, **self.attribution}
        if self.recorded_on is None:
            fields['operation_head_erased'] = True
        return fields


def target_undo_entry(binding: UndoBinding, target: MemoryRecord, *, event_id: str,
                      replacement_id: str | None) -> MemoryEvent:
    """The undo entry for one restored target, recording the state it was restored to."""
    return MemoryEvent(
        record_id=target.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=binding.at, event_id=event_id,
        metadata={**binding._fields(), 'target_id': target.id, 'winner_id': replacement_id,
                  'state_after': retirement_state(target)},
    )


def replacement_undo_entry(binding: UndoBinding, winner: MemoryRecord, *, event_id: str,
                           disposition: WinnerDisposition, canceled_assertions: list[str],
                           canceled_citations: list[str]) -> MemoryEvent:
    """The undo entry for a replacement that stays, naming exactly the owned effects the undo took back."""
    anchor = binding.anchor_event_id
    return MemoryEvent(
        record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=binding.at, event_id=event_id,
        metadata={**binding._fields(), 'winner_id': winner.id, 'role': 'winner',
                  'winner_disposition': disposition.value, 'state_after': retirement_state(winner),
                  'canceled_assertions': {'operation_head': anchor, 'event_ids': list(canceled_assertions)},
                  'canceled_citations': {'operation_head': anchor, 'event_ids': list(canceled_citations)}},
    )


def record_inverse_effects(entries: list[MemoryEvent]) -> None:
    """Name, on the first undo entry of an undo, the other entries it wrote to compensate.

    A recovery can restore no target, so a compensating citation change may come first; it carries only its own
    change, and never this list.
    """
    undo = next((event for event in entries if event.event_type is MemoryEventType.CORRECTION_REVERTED), None)
    if undo is not None:
        undo.metadata['inverse_effect_ids'] = [event.event_id for event in entries
                                               if event.event_type is not MemoryEventType.CORRECTION_REVERTED]


def canceled_target_entry(event: MemoryEvent, *, commitment: str, canceled_at: str) -> MemoryEvent:
    """A retired-target entry of an undone correction, kept without its reason and bound to the undo."""
    metadata = {key: deepcopy(value) for key, value in event.metadata.items()}
    metadata.update(cancellation_commitment=commitment, canceled_at=canceled_at)
    return replace(event, event_type=MemoryEventType.CANCELED_CORRECTION, reason=None, metadata=metadata)




def earlier_correction(**inputs):
    """Render explicit test inputs with the previous writer's target and effect documents."""
    from daecore.memory.records.correction_history.recording import (
        PreparedRecording,
        prepare_correction,
    )

    operation = prepare_correction(**inputs).operation
    return PreparedRecording(operation, correction_entries(
        operation, assertions=inputs['assertions'], citation_effects=inputs['citation_effects']))
