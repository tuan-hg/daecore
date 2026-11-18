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

from daecore.time_utils import format_time

from ..contracts import MemoryEventType, memory_event_id
from ..exclusion_identity import instance_commitment
from ..schema import MemoryEvent
from ._contracts import (
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
    CorrectionHistoryError,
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

    Each retired target's entry gets its identity here, and the first target's entry describes the whole
    correction. The correction's own assertions and citation changes on its replacement are the effects it owns,
    in that order. Captured states are copied, so later changes to the writer's values never reach the facts.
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


def prepare_readoption(*, memory_id: str, path: Sequence[MemoryRecord], at: datetime, reason: str,
                       attribution: Mapping[str, Any], assertion: Mapping[str, Any]) -> PreparedRecording:
    """A readoption's facts, captured from its reviewed path before anything on it changes, with its entry.

    The entry's identity, minted here, is the readoption's public identity. Each path member keeps only its
    retirement fields, as they stood. Rendering here validates the whole path, before the path is reopened.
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
    return PreparedRecording(operation, readoption_entries(operation))


def readoption_entries(operation: Operation) -> tuple[MemoryEvent, ...]:
    """Record the adoption once on its subject and a non-crediting entry on every other reviewed memory."""
    adoption = MemoryEvent(
        event_id=operation.public_id, record_id=operation.recorded_on, event_type=MemoryEventType.READOPTED,
        created_at=operation.at, reason=operation.reason,
        metadata={'path': [{'id': part.memory_id, 'incarnation_id': part.incarnation_id, **deepcopy(part.preimage)}
                           for part in operation.path],
                  **operation.attribution, 'assertion': deepcopy(operation.assertion)},
    )
    return (adoption, *(_participant_entry(operation, part) for part in operation.path[1:] if part.event_id is not None))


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


def minimize_target_entry(decision, event: MemoryEvent, *, accepted_times) -> MemoryEvent:
    """Redact a retirement only when the sealed undo names this entry, time and exact memory instance."""
    metadata = event.metadata
    participant = next((part for part in decision.targets if part.event_id == event.event_id), None)
    snapshot = metadata.get('snapshot')
    if (participant is None or not isinstance(snapshot, dict) or not snapshot.get('incarnation_id')
            or (metadata.get('correction_id'), metadata.get('operation_head')) != (decision.correction_id, decision.header_id)
            or format_time(event.created_at) != decision.original_at
            or instance_commitment(event.record_id, snapshot['incarnation_id']) != participant.commitment):
        raise CorrectionHistoryError('a cancellation cannot minimize another decision or saved instance')
    if event.event_type is MemoryEventType.CANCELED_CORRECTION:
        if metadata.get('cancellation_commitment') != decision.commitment or metadata['canceled_at'] not in accepted_times:
            raise CorrectionHistoryError('the canceled fact disagrees with its authenticated decision')
        return event
    if event.event_type is not MemoryEventType.SUPERSEDED:
        raise CorrectionHistoryError('only a supersession target can become a canceled fact')
    return canceled_target_entry(event, commitment=decision.commitment, canceled_at=decision.canceled_at)


def canceled_target_entry(event: MemoryEvent, *, commitment: str, canceled_at: str) -> MemoryEvent:
    """A retired-target entry of an undone correction, kept without its reason and bound to the undo."""
    metadata = {key: deepcopy(value) for key, value in event.metadata.items()}
    metadata.update(cancellation_commitment=commitment, canceled_at=canceled_at)
    return replace(event, event_type=MemoryEventType.CANCELED_CORRECTION, reason=None, metadata=metadata)


__all__ = ['HISTORY_TIME_PATHS', 'PreparedRecording', 'UndoBinding', 'canceled_target_entry', 'correction_entries',
           'minimize_target_entry', 'prepare_correction', 'prepare_readoption', 'readoption_entries', 'record_inverse_effects',
           'replacement_undo_entry', 'target_undo_entry']
