"""Typed answers about corrections, read from their retained history.

Callers ask these questions instead of reading stored history. A value the
history does not hold is marked unknown (no retained evidence states it) or
erased (removed by forgetting), never left as a None that could mean either.
The operation read is strict, because undo and dependency proofs rely on it;
the reads that only describe history tolerate gaps, so a damaged decision can
still be reported.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from ..authorship import ATTRIBUTION_FIELDS
from ..contracts import MemoryEventType
from ._contracts import (
    CORRECTION_HISTORY_TYPES,
    CorrectionOccurrence,
    WinnerDisposition,
    correction_mode,
)
from ._validation import validate_first_recorded
from .effects import CorrectionHistoryError
from .occurrences import (
    canceled_operation_effects,
    owned_winner_effects,
    read_occurrence,
    verify_canceled_effects,
)

if TYPE_CHECKING:
    from ..schema import MemoryEvent, MemoryRecord


class Absent(Enum):
    """Why a value is missing: the retained history does not establish it, forgetting removed it, or the step
    that could have recorded it recorded nothing.

    ``UNKNOWN`` says only that no retained evidence states the value; it may still have existed. ``UNOBSERVED``
    belongs to one step: it says nothing about the value, so what earlier steps established stands.
    """

    UNKNOWN = 'unknown'
    ERASED = 'erased'
    UNOBSERVED = 'unobserved'


UNKNOWN = Absent.UNKNOWN
ERASED = Absent.ERASED
UNOBSERVED = Absent.UNOBSERVED

# The step of correction history each kind of stored entry records.
STEP_KINDS = {MemoryEventType.SUPERSEDED: 'applied', MemoryEventType.CANCELED_CORRECTION: 'canceled',
              MemoryEventType.CORRECTION_REVERTED: 'reverted', MemoryEventType.READOPTED: 'readopted'}


@dataclass(frozen=True, slots=True)
class Transition:
    """One retained step of correction history: a target retired, one later canceled, an undo or a readoption."""

    kind: Literal['applied', 'canceled', 'reverted', 'readopted']
    memory_id: str
    event_id: str
    at: datetime
    reason: str | None
    # The correction and replacement this step names, exactly as recorded on it. Older entries were never
    # checked, so a value can be of another shape; it is kept as found, never read as absent.
    correction_id: Any
    named_winner: Any
    # Where the step sits in the store's single append order, when the read knows it.
    position: int | None = None


def transition(event: MemoryEvent, position: int | None = None) -> Transition:
    """The typed step a stored history entry records."""
    metadata = event.metadata or {}
    return Transition(STEP_KINDS[event.event_type], event.record_id, event.event_id, event.created_at, event.reason,
                      metadata.get('correction_id'), metadata.get('winner_id'), position)


def owns_retirement(record: MemoryRecord, correction_id: str | None, at: datetime) -> bool:
    """Whether the decision ``correction_id`` made at ``at`` closes ``record``'s current validity period.

    A surviving route can lead elsewhere since; the closing decision stays the one that ended the period.
    """
    return not record.is_current and record.closed_by == correction_id and record.invalid_at == at


@dataclass(frozen=True, slots=True)
class DateBasis:
    """When a participant's claim was first recorded, as the correction captured it.

    ``carried`` holds the earlier dates corrections had carried onto it, by correction id.
    """

    created_at: str
    carried: Mapping[str, str]

    @classmethod
    def from_capture(cls, captured) -> DateBasis:
        basis = captured['first_recorded']
        validate_first_recorded(basis)
        return cls(basis['created_at'], basis['carried'])


@dataclass(frozen=True, slots=True)
class Participant:
    """One memory instance in one role of an operation: a correction's target or replacement, or a member of the
    path a readoption reviewed.

    An identity is kept exactly as the history recorded it: an older entry's malformed value stays as found,
    and only a value the history does not hold is marked absent.
    """

    role: Literal['target', 'winner', 'path']
    memory_id: Any
    incarnation_id: Any
    # The captured state document the history stores for this participant: for a correction, its validity period,
    # authorship and first-recorded basis, plus a replacement's links and provenance; for a path member, only its
    # retirement fields as they stood. Its format is the stored one; the ledger's sealed undo and the restore read
    # it whole. None when none was captured, as for a replacement the correction created.
    preimage: dict[str, Any] | None
    # The history entry that records a target.
    event_id: str | None = None

    @property
    def known_id(self) -> Any:
        return None if isinstance(self.memory_id, Absent) else self.memory_id

    @property
    def known_incarnation(self) -> Any:
        return None if isinstance(self.incarnation_id, Absent) else self.incarnation_id

    def date_basis(self) -> DateBasis:
        """The first-recorded basis in the captured state; a state without one raises as a malformed history."""
        return DateBasis.from_capture(self.preimage)


@dataclass(frozen=True, slots=True)
class Ownership:
    """The effects a correction owns on its replacement, bound to the entry that names the correction."""

    anchor_event_id: str
    owned_event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Operation:
    """What one correction or readoption did: the memories it involved, in their roles, and what it owns.

    A correction retires its targets in favor of one replacement or none; a readoption makes the first memory of
    the path it reviewed current again. These are the facts its history records; for a correction, a
    ``CorrectionAssessment`` says what that history still proves.
    """

    # The operation's public identity: a correction's ``corr_`` id, or a readoption's entry id.
    public_id: str
    kind: Literal['replace', 'merge', 'retire', 'readopt']
    # When it was applied, from the entry that describes the whole operation.
    at: datetime | None
    reason: str | None
    # What the describing entry records about the writer (``ATTRIBUTION_FIELDS``), each field as recorded: one the
    # entry lacks stays missing, and a recorded None stays None.
    attribution: Mapping[str, Any]
    # The provenance of the assertion a readoption makes; None for a correction, whose assertions are owned
    # entries of their own.
    assertion: Mapping[str, Any] | None
    # The memory whose history records the operation's description, reason and author.
    recorded_on: str | None
    # Every memory involved, in order: a correction's targets then its replacement, if any, or a readoption's
    # path. Order and every slot, an erased one included, are kept as recorded; the role views below never drop
    # or merge one.
    participants: tuple[Participant, ...]
    disposition: WinnerDisposition | Absent
    ownership: Ownership | None
    # Targets forgotten since, which the description still counts.
    forgotten_targets: int | None
    # What referred to a reopened replacement before the correction, for its undo's dependency proof: the
    # stored dependency-evidence entries, which ``correction_dependencies.decode_dependencies`` reads.
    incoming_before: list | None

    def __post_init__(self) -> None:
        if sum(part.role == 'winner' for part in self.participants) > 1:
            raise ValueError('an operation has at most one replacement')

    @property
    def targets(self) -> tuple[Participant, ...]:
        return tuple(part for part in self.participants if part.role == 'target')

    @property
    def winner(self) -> Participant | None:
        return next((part for part in self.participants if part.role == 'winner'), None)

    @property
    def path(self) -> tuple[Participant, ...]:
        return tuple(part for part in self.participants if part.role == 'path')

    @property
    def author(self) -> dict[str, Any]:
        """The client and model that made the operation, those its history names with a value."""
        return {key: value for key in ('client', 'model') if (value := self.attribution.get(key))}

    @property
    def winner_id(self) -> Any:
        return self.winner.known_id if self.winner is not None else None

    @property
    def winner_incarnation(self) -> Any:
        return self.winner.known_incarnation if self.winner is not None else None

    @property
    def disclosed_by(self) -> tuple[str, ...]:
        """The memories whose visibility lets a read show this correction's reason and author."""
        return (self.recorded_on,) if self.recorded_on is not None else ()


@dataclass(frozen=True, slots=True)
class CorrectionAssessment:
    """A correction's facts, with what its retained history proves about them now."""

    operation: Operation
    # Whether the history keeps everything an undo would restore: no target forgotten, no replacement erased, no
    # route that forgetting recorded, no captured state with an erased reference or a route lost to forgetting.
    # It is no permission to undo: dependency, ownership and revision checks still follow.
    complete: bool
    # Whether the history retains an undo of the correction.
    canceled: bool
    # Whether the entry that describes the whole correction is retained: 'kept', ERASED when forgetting removed
    # it, or UNKNOWN when the history never establishes one, as in entries written before descriptions existed.
    description: Literal['kept'] | Absent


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


@dataclass(frozen=True, slots=True)
class AppliedEntry:
    """A retired target's entry, read without proving the whole correction."""

    memory_id: str
    # The target the entry names, when it names one.
    target_id: str | None
    # Whether it names its target and keeps the state an undo would restore.
    recoverable: bool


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


def retirement_activity(metadata: Any) -> tuple[str | None, str]:
    """What a retired-target entry shows as activity: the replacement it names, and whether it merged or corrected."""
    metadata = metadata if isinstance(metadata, Mapping) else {}
    winner = metadata.get('winner_id')
    return (winner if isinstance(winner, str) else None,
            'merged' if correction_mode(metadata) == 'merge' else 'corrected')


def named_corrections(events: list[MemoryEvent]) -> list[str | None]:
    """The correction each history entry names, in order; None for an entry that names none."""
    return [(event.metadata or {}).get('correction_id') for event in events]


def applied_correction_ids(events: list[MemoryEvent]) -> frozenset[str]:
    """The corrections whose retired-target entries are still retained, uncanceled."""
    return frozenset(event.metadata['correction_id'] for event in events
                     if event.event_type is MemoryEventType.SUPERSEDED
                     and isinstance((event.metadata or {}).get('correction_id'), str))


__all__ = ['ERASED', 'STEP_KINDS', 'UNKNOWN', 'UNOBSERVED', 'Absent', 'AppliedEntry', 'CorrectionAssessment',
           'CorrectionHistory', 'CreatedReplacementState', 'DateBasis', 'Operation', 'Ownership', 'Participant',
           'Transition', 'applied_correction_ids', 'named_corrections', 'owns_retirement', 'retirement_activity',
           'transition']
