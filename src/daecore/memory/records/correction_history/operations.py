"""Typed correction decisions, their participants and the facts retained about each one."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from ..contracts import MemoryEventType
from .contracts import WinnerDisposition
from .validation import validate_first_recorded

if TYPE_CHECKING:
    from ..schema import MemoryRecord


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
    # The decision and replacement named by the retained history, when each is known.
    correction_id: Any
    named_winner: Any
    # Where the step sits in the store's single append order, when the read knows it.
    position: int | None = None


def owns_retirement(record: MemoryRecord, correction_id: str | None, at: datetime) -> bool:
    """Whether the decision ``correction_id`` made at ``at`` closes ``record``'s current validity period.

    A surviving route can lead elsewhere since; the closing decision stays the one that ended the period.
    """
    return record.invalid_at is not None and record.closed_by == correction_id and record.invalid_at == at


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

    A missing identity distinguishes an erased participant from one the evidence never identified.
    """

    role: Literal['target', 'winner', 'path']
    memory_id: Any
    incarnation_id: Any
    # The captured state document the history stores for this participant: for a correction, its validity period,
    # authorship and first-recorded basis, plus a replacement's links and provenance; for a path member, only its
    # retirement fields as they stood. Its format is the stored one; the ledger's sealed undo and the restore read
    # it whole. None when none was captured, as for a replacement the correction created.
    preimage: dict[str, Any] | None
    # The timeline entry for this role. Older decisions can lack a replacement or path entry.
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
    public_id: str | None
    kind: Literal['replace', 'merge', 'retire', 'readopt', 'unknown']
    # Decision time when the retained history establishes one.
    at: datetime | None
    reason: str | None
    # Writer attribution as recorded. A missing field and an explicitly unknown value remain distinct.
    attribution: Mapping[str, Any]
    # The provenance of the assertion a readoption makes; None for a correction, whose assertions are owned
    # entries of their own.
    assertion: Mapping[str, Any] | None
    # The memory that held the original description, when its identity survives.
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

    def reviewed_path(self):
        """The reviewed route in order, with a placeholder for each forgotten memory."""
        return [{'erased': True} if part.memory_id is Absent.ERASED else {
            'id': part.memory_id, 'incarnation_id': part.incarnation_id, **part.preimage} for part in self.path]

    def validate_readoption(self) -> None:
        from daecore.memory.records.authorship import ATTRIBUTION_FIELDS

        from .validation import validate_adoption

        if not set(ATTRIBUTION_FIELDS) <= self.attribution.keys():
            raise ValueError('a readoption requires its recorded writer fields')
        validate_adoption(path=self.reviewed_path(), subject=self.recorded_on, assertion=self.assertion)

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
    # The description can survive its original entry. ERASED records a known loss in prior history.
    # UNKNOWN means the available history never established a description.
    description: Literal['kept'] | Absent


@dataclass(frozen=True, slots=True)
class AppliedEntry:
    """A retired target's entry, read without proving the whole correction."""

    memory_id: str
    # The target the entry names, when it names one.
    target_id: str | None
    # Whether it names its target and keeps the state an undo would restore.
    recoverable: bool
