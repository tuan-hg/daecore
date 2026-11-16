"""How corrections, their undos and readoptions are written into stored history.

Every entry that records one of these decisions is built here, in the format the
readers in this package decode; callers supply the decision's facts and never
name an entry's fields.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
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


def correction_entries(
    *, correction_id: str, mode: str, reason: str, at: datetime, attribution: dict[str, Any],
    target_ids: list[str], snapshots: dict[str, dict], winner_id: str | None, winner_incarnation: str | None,
    disposition: WinnerDisposition, winner_before: dict | None, incoming_before: list | None,
    assertions: list[MemoryEvent], citation_effects: list[MemoryEvent],
) -> list[MemoryEvent]:
    """One retired-target entry per target, in target order; the first also describes the whole correction.

    The correction's own assertions and citation changes on its replacement are its owned effects; the
    assertions are bound to the description here, as reopenings when the replacement was a retired memory.
    """
    event_ids = {target_id: memory_event_id() for target_id in target_ids}
    recorded_on = target_ids[0]
    anchor = event_ids[recorded_on]
    description = {
        'schema_version': CORRECTION_OCCURRENCE_SCHEMA_VERSION,
        'target_ids': list(target_ids), 'winner_disposition': disposition.value,
        'winner_incarnation_id': winner_incarnation,
        'winner_before': winner_before,
        'incoming_before': incoming_before,
        'owned_event_ids': [event.event_id for event in (*assertions, *citation_effects)],
    }
    for assertion in assertions:
        assertion.metadata['operation_head'] = anchor
        assertion.metadata['operation_head_target'] = recorded_on
        if disposition is WinnerDisposition.REOPENED_RETIRED:
            assertion.metadata[REOPENED_INCARNATION_KEY] = winner_incarnation
    return [MemoryEvent(
        event_id=event_ids[target_id],
        record_id=target_id,
        event_type=MemoryEventType.SUPERSEDED,
        created_at=at,
        reason=reason,
        metadata={
            'correction_id': correction_id,
            'mode': mode,
            'target_id': target_id,
            'winner_id': winner_id,
            'winner_incarnation_id': winner_incarnation,
            'winner_disposition': disposition.value,
            'operation_head': anchor,
            'operation_head_target': recorded_on,
            **({'operation': description} if target_id == recorded_on else {}),
            'snapshot': snapshots[target_id],
            **attribution,
        },
    ) for target_id in target_ids]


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


__all__ = ['HISTORY_TIME_PATHS', 'UndoBinding', 'canceled_target_entry', 'correction_entries', 'readoption_entry', 'record_inverse_effects',
           'replacement_undo_entry', 'seal_undo_entries', 'target_undo_entry']
