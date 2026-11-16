"""What stands in the way of undoing one correction, read without a write lock.

The correction view and the refusals of ``revert_correction`` state these
blockers from this one reading, in the order the undo checks them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.memory.correction_errors import CorrectionDependencyError
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.occurrences import (
    CORRECTION_HISTORY_TYPES,
    WinnerDisposition,
    read_occurrence,
)
from daecore.memory.records.exclusion_identity import instance_commitment
from daecore.time_utils import format_time

HISTORY_UNREADABLE = 'The retained correction history cannot prove a safe inverse; inspect it.'
HISTORY_INCOMPLETE = 'The correction lacks complete retained inverse evidence; inspect its history.'
OWNERSHIP_LOST = 'This correction no longer owns every target; inspect their current states.'
REPLACEMENT_UNAVAILABLE = 'The cancellation winner is unavailable without an exclusion proof.'
# An undo removes or re-retires a replacement its correction made current, so later work on that
# replacement depends on the correction; a replacement that was already current stays as it is.
_CLOSES_REPLACEMENT = frozenset({WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED})


@dataclass(frozen=True, slots=True)
class UndoBlocker:
    """One reason an undo is refused: its kind, the refusal's code and sentence, and the id it names."""

    kind: str
    code: str
    message: str
    id: str | None = None


@dataclass(frozen=True, slots=True)
class UndoCheck:
    """A correction's undo blockers, in the order the undo meets them.

    ``undone`` says the correction was already reverted. ``references_unread``
    says the undo has one more proof to run that only it can: whether other
    saved work relies on a replacement the undo would remove or retire again.
    With no blockers and that proof unread, the answer is not yet known.
    """

    blockers: tuple[UndoBlocker, ...]
    undone: bool = False
    references_unread: bool = False


def closing_winner(reader, correction_id: str) -> str | None:
    """The replacement an undo of this correction would remove or retire again, if any."""
    occurrence = read_occurrence(reader.correction_events(correction_id))
    return occurrence.winner_id if occurrence.winner_disposition in _CLOSES_REPLACEMENT else None


def dependent_corrections(reader, correction_id: str) -> list[str]:
    """Later corrections still in force that rely on this one, in the order to undo them first.

    A later retirement can restore the replacement on undo; reuse can leave
    another target pointing at it. Both depend on a replacement this
    correction made current surviving. A replacement that was already current
    is not retired by the undo, whatever its older history.
    """
    ordered: list[str] = []
    visited: set[str] = set()
    pending = [(correction_id, False)]
    while pending:
        current, expanded = pending.pop()
        if expanded:
            if current != correction_id:
                ordered.append(current)
            continue
        if current in visited:
            continue
        visited.add(current)
        pending.append((current, True))
        if winner_id := closing_winner(reader, current):
            for dependent in reader.correction_dependents(current, winner_id):
                pending.append((dependent.metadata['correction_id'], False))
    return ordered


def retired_by(record, correction_id: str, retired_at: str) -> bool:
    """Whether ``record`` is still retired by this correction, at the time the correction retired it."""
    return record.closed_by == correction_id and format_time(record.invalid_at) == retired_at


def retirement_route(record) -> str | None:
    """The saved instance a retired memory's route leads to, as that instance's commitment."""
    route = record.succession
    if route is None or route.target_id is None:
        return None
    return instance_commitment(route.target_id, route.target_incarnation_id)


def effect_blockers(history, correction_id: str, *, get_record: Any) -> list[UndoBlocker]:
    """Why the correction's effect is no longer there to undo: it was reverted, a target kept no
    saved state to return to, a target cannot be read, or a target is current again. ``history`` is
    the correction's events. A target that cannot be read is never named."""
    if any(event.event_type == MemoryEventType.CORRECTION_REVERTED for event in history):
        return [UndoBlocker('undone', code='correction_inactive',
                            message=f'correction {correction_id!r} was already reverted.')]
    blockers = []
    for event in history:
        if event.event_type not in CORRECTION_HISTORY_TYPES:
            continue
        metadata = event.metadata or {}
        target_id = metadata.get('target_id')
        if not isinstance(target_id, str) or not isinstance(metadata.get('snapshot'), dict):
            blockers.append(UndoBlocker('unrecoverable', code='correction_unrecoverable',
                                        message=f'correction {correction_id!r} lacks a recoverable target snapshot.'))
            continue
        target = get_record(target_id)
        # The correction is still in force, so nothing says it is inactive; it cannot be undone while
        # a memory it would restore cannot be read.
        if target is None:
            blockers.append(UndoBlocker(
                'target_unavailable', code='correction_unrecoverable',
                message=f'correction {correction_id!r} retired a memory that cannot be read now, so it cannot be undone.'))
        # A correction can be undone while its effect is still in force: the target is not current,
        # whether it was replaced or retired.
        elif target.is_current:
            blockers.append(UndoBlocker('target_current', code='correction_inactive', id=target_id,
                                        message=f'correction target {target_id!r} is no longer corrected.'))
    return blockers


def _participant_blockers(occurrence, *, get_record: Any) -> list[UndoBlocker]:
    """What the undo meets when it opens a complete correction's memories, in its order: a target
    whose retirement is no longer this correction's (other work retired it since, or it was saved
    again), then a replacement that no longer opens. A target that is unreadable or current again
    is ``effect_blockers``' to state."""
    winner = (instance_commitment(occurrence.winner_id, occurrence.winner_incarnation_id)
              if occurrence.winner_id is not None else None)
    retired_at = format_time(occurrence.header.created_at)
    code = CorrectionDependencyError.code
    blockers = []
    for event in occurrence.targets:
        target = get_record(event.record_id)
        if target is None or target.is_current:
            continue
        if not (retired_by(target, occurrence.correction_id, retired_at) and retirement_route(target) == winner):
            blockers.append(UndoBlocker('target_changed', code, OWNERSHIP_LOST, target.id))
    if occurrence.winner_id is not None and get_record(occurrence.winner_id) is None:
        blockers.append(UndoBlocker('replacement_unavailable', code, REPLACEMENT_UNAVAILABLE))
    return blockers


_RELIES = {
    'replacement': 'The replacement holds later work of its own, such as a note or a citation.',
    'memory': 'This memory names, cites or links to the replacement.',
    'note': 'A note on this memory names the replacement.',
    'history': "This memory's history names the replacement.",
    'file': 'This indexed file names the replacement.',
}


def dependent_blockers(dependents) -> list[UndoBlocker]:
    """One blocker for each piece of saved work that relies on the replacement, given as ``(kind, id)``."""
    return [UndoBlocker('relies_on_replacement', CorrectionDependencyError.code, _RELIES[kind], identity)
            for kind, identity in dependents]


def read_undo_check(reader, correction_id: str, *, get_record: Any) -> UndoCheck:
    """Every blocker a read can establish for undoing ``correction_id``, which must exist.

    ``reader`` reads correction history and ``get_record`` a memory by id,
    both in the caller's snapshot.
    """
    history = reader.correction_events(correction_id)
    blockers = effect_blockers(history, correction_id, get_record=get_record)
    if blockers and blockers[0].kind == 'undone':
        return UndoCheck(tuple(blockers), undone=True)
    try:
        occurrence = read_occurrence(history)
        if not occurrence.complete:
            blockers.append(UndoBlocker('history_incomplete', CorrectionDependencyError.code, HISTORY_INCOMPLETE))
            return UndoCheck(tuple(blockers))
        dependents = dependent_corrections(reader, correction_id)
    except (ValueError, TypeError, KeyError):
        blockers.append(UndoBlocker('history_unreadable', CorrectionDependencyError.code, HISTORY_UNREADABLE))
        return UndoCheck(tuple(blockers))
    blockers.extend(UndoBlocker('later_correction', CorrectionDependencyError.code,
                                f'Correction {dependent} relies on this one; revert it first.', dependent)
                    for dependent in dependents)
    blockers.extend(_participant_blockers(occurrence, get_record=get_record))
    return UndoCheck(tuple(blockers), references_unread=occurrence.winner_disposition in _CLOSES_REPLACEMENT)


__all__ = ['HISTORY_INCOMPLETE', 'HISTORY_UNREADABLE', 'OWNERSHIP_LOST', 'REPLACEMENT_UNAVAILABLE',
           'UndoBlocker', 'UndoCheck', 'closing_winner', 'dependent_blockers', 'dependent_corrections', 'effect_blockers',
           'read_undo_check',
           'retired_by', 'retirement_route']
