"""Interpret the original event fields for the independent correction replay in tests."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY, validate_event_attribution
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.derivation import (
    AdoptionSlot,
    DerivedState,
    observed,
)
from daecore.memory.records.correction_history.operations import STEP_KINDS
from daecore.memory.records.correction_history.validation import validate_adoption
from daecore.memory.records.succession import SuccessionEndpoint
from tests._helpers.earlier_correction_erasure import erasure_succession
from tests._helpers.earlier_correction_validation import reopening_instance

if TYPE_CHECKING:
    from datetime import datetime

    from daecore.memory.records.schema import MemoryEvent


def validate_adoption_event(metadata: dict, *, subject: str) -> None:
    """A new adoption records prior retirement, never a fabricated inverse."""
    from daecore.memory.records.contracts import assertion_credit

    required = {'path', 'client', 'model', 'session', 'assertion'}
    if not isinstance(metadata, dict) or set(metadata) - {'lifecycle_credit', MODEL_ATTRIBUTION_KEY} != required:
        raise CorrectionHistoryError('the adoption event has incomplete or unknown fields')
    validate_event_attribution(metadata)
    assertion_credit(metadata)
    validate_adoption(path=metadata['path'], subject=subject, assertion=metadata['assertion'])


class HistoryEntry:
    """One stored entry: its identity and place, and what it records about a correction or readoption."""

    __slots__ = ('event',)

    def __init__(self, event: MemoryEvent) -> None:
        self.event = event

    @property
    def event_id(self) -> str:
        return self.event.event_id

    @property
    def fault_ref(self) -> str:
        """What a fault in this entry is reported under: the entry itself."""
        return self.event.event_id

    @property
    def memory_id(self) -> str:
        return self.event.record_id

    @property
    def at(self) -> datetime:
        return self.event.created_at

    @property
    def kind(self) -> Literal['applied', 'canceled', 'reverted', 'readopted', 'other']:
        return STEP_KINDS.get(self.event.event_type, 'other')

    @property
    def step(self) -> Literal['close', 'undo_target', 'undo_replacement', 'adopt', 'other']:
        """What this entry does on the timeline: a target retired, an undo, a readoption, or none of these."""
        kind = self.kind
        if kind in ('applied', 'canceled'):
            return 'close'
        if kind == 'reverted':
            return 'undo_replacement' if self.event.metadata.get('role') == 'winner' else 'undo_target'
        return 'adopt' if kind == 'readopted' else 'other'

    @property
    def correction_ref(self) -> Any:
        """The correction this entry names, exactly as recorded."""
        return self.event.metadata.get('correction_id')

    @property
    def is_bare_retirement_notice(self) -> bool:
        """A retirement notice that names no correction and never promised a decision's facts."""
        metadata = self.event.metadata
        return (self.event.event_type is MemoryEventType.SUPERSEDED and metadata.get('correction_id') is None
                and not {'operation_head', 'mode'} & metadata.keys())

    def reopened_instance(self) -> str | None:
        """The saved instance a correction's assertion reopened on this memory, checked; None when it reopened none."""
        return reopening_instance(self.event)

    @property
    def description_erased(self) -> bool:
        """Whether forgetting removed the entry that described this entry's correction."""
        return self.event.metadata.get('operation_head_erased') is True

    @property
    def preimage(self) -> Any:
        """The captured state of a retired target, as stored; missing raises as a malformed history."""
        return self.event.metadata['snapshot']

    def before(self) -> DerivedState:
        """The retired target's state as the correction captured it; a missing or malformed capture raises."""
        return DerivedState.from_captured(self.preimage)

    def captured_instance(self) -> Any:
        """The instance the correction captured for the retired target, or unknown when it recorded none."""
        return observed(self.preimage.get('incarnation_id'))

    def after(self) -> DerivedState:
        """The state an undo recorded leaving; an undo entry without one raises."""
        return DerivedState.from_captured(self.event.metadata.get('state_after'))

    @property
    def replacement_redacted(self) -> Any:
        """Whether forgetting removed the replacement this retired target's entry named, or rerouted it."""
        return self.event.metadata.get('winner_erased') or self.erasure_route is not None

    @property
    def erasure_route(self) -> SuccessionEndpoint | None:
        """The surviving route forgetting gave this retired target, if any."""
        return erasure_succession(self.event.metadata)

    def path(self) -> list[AdoptionSlot]:
        """A readoption's reviewed path in order, checked whole before any slot is read: each memory as it stood,
        or an erased position."""
        validate_adoption_event(self.event.metadata, subject=self.event.record_id)
        return [AdoptionSlot(None, None, None) if 'id' not in prior
                else AdoptionSlot(prior['id'], observed(prior['incarnation_id']), DerivedState.from_captured(prior))
                for prior in self.event.metadata['path']]


__all__ = ['HistoryEntry']
