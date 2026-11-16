"""How corrections, their undos and readoptions are written into stored history.

Every entry that records one of these decisions is built here, in the format the
readers in this package decode; callers supply the decision's facts and never
name an entry's fields.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..contracts import MemoryEventType, memory_event_id
from ..schema import MemoryEvent
from ._contracts import (
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
    WinnerDisposition,
)
from .occurrences import retirement_state
from .operations import Operation, Ownership, Participant

if TYPE_CHECKING:
    from ..schema import MemoryRecord

# The times an entry records besides its own, as key paths into its metadata: the state an undo restored, each
# memory on a readoption path, and each participant state a correction captured. '[]' steps into every list item
# and '*' into every mapping value.
HISTORY_TIME_PATHS = (
    ('state_after', 'invalid_at'), ('path', '[]', 'invalid_at'),
    *((*base, *field) for base in (('snapshot',), ('operation', 'winner_before'))
      for field in (('invalid_at',), ('authors', '[]', 'at'), ('first_recorded', 'created_at'),
                    ('first_recorded', 'carried', '*'), ('provenance', 'producer_history', '[]', 'ts'))),
)


@dataclass(frozen=True, slots=True)
class PreparedRecording:
    """One correction ready to commit: its facts, and the entries rendered from them, in commit order."""

    operation: Operation
    entries: tuple[MemoryEvent, ...]


def prepare_correction(
    *, correction_id: str, mode: str, reason: str, at: datetime, attribution: Mapping[str, Any],
    target_ids: Sequence[str], snapshots: Mapping[str, dict], winner_id: str | None, winner_incarnation: str | None,
    disposition: WinnerDisposition, winner_before: dict | None, incoming_before: list | None,
    assertions: Sequence[MemoryEvent], citation_effects: Sequence[MemoryEvent],
) -> PreparedRecording:
    """One correction's facts, from what its writer captured, with the entries rendered from them.

    Each retired target's entry gets its identity here, and the first target's entry describes the whole
    correction. The correction's own assertions and citation changes on its replacement are the effects it owns,
    in that order. Captured states are copied, so later changes to the writer's values never reach the facts.
    """
    event_ids = [memory_event_id() for _target in target_ids]
    targets = tuple(Participant('target', target_id, snapshots[target_id]['incarnation_id'],
                                deepcopy(snapshots[target_id]), event_id)
                    for target_id, event_id in zip(target_ids, event_ids, strict=True))
    winners = ((Participant('winner', winner_id, winner_incarnation, deepcopy(winner_before)),)
               if winner_id is not None else ())
    operation = Operation(
        public_id=correction_id, kind=mode, at=at, reason=reason, attribution=dict(attribution),
        recorded_on=target_ids[0], participants=(*targets, *winners), disposition=disposition,
        ownership=Ownership(event_ids[0], tuple(event.event_id for event in (*assertions, *citation_effects))),
        forgotten_targets=0, incoming_before=deepcopy(incoming_before),
    )
    return PreparedRecording(operation, correction_entries(operation, assertions=assertions,
                                                           citation_effects=citation_effects))


def correction_entries(operation: Operation, *, assertions: Sequence[MemoryEvent],
                       citation_effects: Sequence[MemoryEvent]) -> tuple[MemoryEvent, ...]:
    """A correction's stored entries, in commit order, from its facts and the effect entries it owns.

    One retired-target entry per target, in target order, the first also describing the whole correction; then
    the assertions bound to that description, as reopenings when the replacement was a retired memory; then the
    citation changes. Nothing else is read, and nothing passed in changes: each assertion is bound as a copy.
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
    return (*targets, *bound, *citation_effects)


def readoption_entry(*, memory_id: str, path: list[MemoryRecord], at: datetime, reason: str,
                     attribution: dict[str, Any], assertion: dict[str, Any]) -> MemoryEvent:
    """The entry that readopts ``memory_id``, recording each memory on its reviewed path as it stood."""
    return MemoryEvent(
        record_id=memory_id, event_type=MemoryEventType.READOPTED, created_at=at, reason=reason,
        metadata={'path': [{'id': record.id, 'incarnation_id': record.incarnation_id, **retirement_state(record)}
                           for record in path],
                  **attribution, 'assertion': assertion},
    )


@dataclass(frozen=True, slots=True)
class UndoBinding:
    """What every entry of one undo shares: the correction, the entry that describes it, and the sealed decision.

    ``recorded_on`` is the memory holding that describing entry, or None when forgetting removed it.
    """

    correction_id: str
    anchor_event_id: str
    recorded_on: str | None
    mode: str
    commitment: str
    attribution: Mapping[str, Any]

    def _fields(self) -> dict[str, Any]:
        fields = {'correction_id': self.correction_id, 'operation_head': self.anchor_event_id,
                  'operation_head_target': self.recorded_on, 'mode': self.mode,
                  'cancellation_commitment': self.commitment, **self.attribution}
        if self.recorded_on is None:
            fields['operation_head_erased'] = True
        return fields


def target_undo_entry(binding: UndoBinding, target: MemoryRecord, *, event_id: str, at: datetime,
                      replacement_id: str | None) -> MemoryEvent:
    """The undo entry for one restored target, recording the state it was restored to."""
    return MemoryEvent(
        record_id=target.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=at, event_id=event_id,
        metadata={**binding._fields(), 'target_id': target.id, 'winner_id': replacement_id,
                  'state_after': retirement_state(target)},
    )


def replacement_undo_entry(binding: UndoBinding, winner: MemoryRecord, *, event_id: str, at: datetime,
                           disposition: WinnerDisposition, canceled_assertions: list[str],
                           canceled_citations: list[str]) -> MemoryEvent:
    """The undo entry for a replacement that stays, naming exactly the owned effects the undo took back."""
    anchor = binding.anchor_event_id
    return MemoryEvent(
        record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=at, event_id=event_id,
        metadata={**binding._fields(), 'winner_id': winner.id, 'role': 'winner',
                  'winner_disposition': disposition.value, 'state_after': retirement_state(winner),
                  'canceled_assertions': {'operation_head': anchor, 'event_ids': list(canceled_assertions)},
                  'canceled_citations': {'operation_head': anchor, 'event_ids': list(canceled_citations)}},
    )


def record_inverse_effects(entries: list[MemoryEvent]) -> None:
    """Name, on the first entry of an undo, the other entries it wrote to compensate."""
    if entries:
        entries[0].metadata['inverse_effect_ids'] = [event.event_id for event in entries
                                                     if event.event_type is not MemoryEventType.CORRECTION_REVERTED]


def seal_undo_entries(entries: list[MemoryEvent], commitment: str) -> None:
    """Bind an undo's entries to the sealed decision, once its dependencies are part of it."""
    for event in entries:
        if 'cancellation_commitment' in event.metadata:
            event.metadata['cancellation_commitment'] = commitment


def canceled_target_entry(event: MemoryEvent, *, commitment: str, canceled_at: str) -> MemoryEvent:
    """A retired-target entry of an undone correction, kept without its reason and bound to the undo."""
    metadata = {key: deepcopy(value) for key, value in event.metadata.items()}
    metadata.update(cancellation_commitment=commitment, canceled_at=canceled_at)
    return replace(event, event_type=MemoryEventType.CANCELED_CORRECTION, reason=None, metadata=metadata)


__all__ = ['HISTORY_TIME_PATHS', 'PreparedRecording', 'UndoBinding', 'canceled_target_entry', 'correction_entries',
           'prepare_correction', 'readoption_entry', 'record_inverse_effects', 'replacement_undo_entry',
           'seal_undo_entries', 'target_undo_entry']
