"""What undos took back on one memory.

A correction can write entries on its replacement: the assertion that adopts it and the citation changes it brings.
Undoing the correction takes those entries back, and can write citation changes of its own to compensate. Lifecycle,
name tracking and citation replay pass over all of these. Which corrections were undone, and which entries each one
and its undo hold, is stored with the corrections; a memory's history says only where each entry sits. The questions
here take both: the stored facts as ``UndoneEffects``, and a history in append order, which may be a selection of
the memory's entries by kind.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history._contracts import CorrectionHistoryError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from datetime import datetime

    from daecore.memory.records.schema import MemoryEvent


@dataclass(frozen=True, slots=True)
class UndoneCorrection:
    """One undone correction on its replacement: the entry its undo wrote there, when the undo was decided, the
    assertions and citation changes the correction owned there, and the citation changes the undo wrote to compensate.

    ``undone_at`` is the undo's own stored time, never its entry's; None when the stored time cannot be read.
    ``unplaced`` are owned entries the store's timeline does not hold as an assertion or a citation change. An undo
    with an unreadable time or an unplaced entry cannot say what it took back.
    """

    correction_id: str
    undo_entry_id: str
    undone_at: datetime | None
    assertions: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()
    compensating: tuple[str, ...] = ()
    unplaced: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UndoneEffects:
    """Every undone correction whose replacement is one memory and whose undo wrote an entry on it."""

    undone: tuple[UndoneCorrection, ...] = ()

    def with_undo(self, undo: UndoneCorrection) -> UndoneEffects:
        """These facts and an undo that is prepared but not stored yet."""
        return replace(self, undone=(*self.undone, undo))

    def _applied(self, events: list[MemoryEvent], at: datetime | None,
                 ) -> Iterator[tuple[UndoneCorrection, int, dict[str, int]]]:
        """Each undone correction whose undo's entry is among ``events``, decided by ``at`` when given, with that
        entry's place. An undo whose entry is not among them took nothing back there."""
        places = {event.event_id: place for place, event in enumerate(events)}
        for undone in self.undone:
            place = places.get(undone.undo_entry_id)
            if place is None:
                continue
            if undone.undone_at is None:
                raise CorrectionHistoryError('the rows hold a time that cannot be read')
            if at is not None and undone.undone_at > at:
                continue
            if events[place].event_type is not MemoryEventType.CORRECTION_REVERTED:
                raise CorrectionHistoryError('a canceled assertion lacks its typed inverse')
            if undone.unplaced:
                raise CorrectionHistoryError('an inverse cannot cancel an unbound assertion')
            yield undone, place, places

    def _taken_back(self, events: list[MemoryEvent], kind: MemoryEventType, at: datetime | None) -> frozenset[str]:
        """The owned entries of ``kind`` that undos took back. Each must be among ``events``, on the undo's memory,
        of that kind, and before the undo's entry in append order."""
        taken = set()
        for undone, place, places in self._applied(events, at):
            for identity in undone.assertions if kind is MemoryEventType.REAFFIRMED else undone.citations:
                found = places.get(identity)
                if (found is None or found >= place or events[found].event_type is not kind
                        or events[found].record_id != events[place].record_id):
                    raise CorrectionHistoryError('an inverse cannot cancel an unbound assertion')
                taken.add(identity)
        return frozenset(taken)

    def assertions(self, events: list[MemoryEvent], *, at: datetime | None = None) -> frozenset[str]:
        """The assertions among ``events`` that undos took back; with ``at``, only undos decided by then."""
        return self._taken_back(events, MemoryEventType.REAFFIRMED, at)

    def citations(self, events: list[MemoryEvent]) -> frozenset[str]:
        """The citation changes among ``events`` that undos took back."""
        return self._taken_back(events, MemoryEventType.CITATIONS_CHANGED, None)

    def compensating(self, events: list[MemoryEvent]) -> frozenset[str]:
        """The citation changes that the undos with an undo entry among ``events`` wrote to compensate."""
        held = {event.event_id for event in events if event.event_type is MemoryEventType.CORRECTION_REVERTED}
        return frozenset(identity for undone in self.undone if undone.undo_entry_id in held
                         for identity in undone.compensating)

    def owner(self, effect_id: str) -> str:
        """The undone correction that owned this entry on the memory; an entry none of them owned raises."""
        for undone in self.undone:
            if effect_id in undone.assertions or effect_id in undone.citations:
                return undone.correction_id
        raise CorrectionHistoryError('the entry belongs to no undone correction')


__all__ = ['UndoneCorrection', 'UndoneEffects']
