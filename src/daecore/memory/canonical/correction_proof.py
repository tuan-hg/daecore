"""Decode and validate one stored decision independently of its timeline."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory.records.authoring import validate_writer_evidence
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.operations import (
    Absent,
    CorrectionAssessment,
    Operation,
    Ownership,
    Participant,
)
from daecore.memory.records.correction_history.validation import (
    validate_retirement_state,
    validate_snapshot,
)
from daecore.memory.records.retirement import RETIREMENT_FIELDS
from daecore.time_utils import parse_time

from .correction_row_data import (
    OperationRows,
    RouteEvidence,
)


@dataclass(frozen=True, slots=True, order=True)
class Position:
    """A place in the store's one append order: an entry's rowid, and a step for what wrote no entry."""

    rowid: int
    step: int = 0


def _require_one_instance(participants) -> None:
    """A participant's instance is stated once: a captured state that records an instance must record this one."""
    for part in participants:
        captured = part.preimage
        if isinstance(captured, dict) and 'incarnation_id' in captured:
            recorded = captured['incarnation_id']
            if (recorded if recorded is not None else Absent.UNKNOWN) != part.incarnation_id:
                raise CorrectionHistoryError('a participant and its captured state name different instances')


def _value(state: str, value: str | None) -> Any:
    return value if state == 'known' else Absent(state)


def stored_time(value: str | None, *, required: bool = False):
    """Reject unreadable times even where an absent time is allowed."""
    parsed = parse_time(value) if value is not None else None
    if parsed is not None:
        return parsed
    if value is not None or required:
        raise CorrectionHistoryError('the rows hold a time that cannot be read')
    return None


@dataclass(frozen=True, slots=True)
class StoredCancellation:
    """An applied undo as stored: its decision, time, author, place and what it wrote."""

    commitment: str | None
    decided_at: Any
    attribution: Mapping[str, Any]
    position: Position
    undo_entries: Mapping[int, str]
    compensating_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StoredOperation:
    """A proved operation and its retained effects, including effects from older history without ownership."""

    key: int
    assessment: CorrectionAssessment
    position: Position | None
    route_evidence: Mapping[int, RouteEvidence]
    cancellation: StoredCancellation | None
    effects: tuple[str, ...]


def prove(rows: OperationRows) -> StoredOperation:
    """Normalize unreadable evidence to a correction history fault."""
    try:
        return _proved(rows)
    except CorrectionHistoryError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise CorrectionHistoryError('the rows hold a fact that cannot be read') from exc


def _require_shape(kind: str, slots) -> None:
    """Only readoptions hold a reviewed path."""
    roles = {slot['role'] for slot in slots}
    if kind == 'readopt':
        if roles != {'path'}:
            raise CorrectionHistoryError('a readoption holds the whole reviewed path it restored')
        return
    if 'path' in roles:
        raise CorrectionHistoryError('a correction holds its targets and replacement, not a reviewed path')
    if 'staged' in roles:
        raise CorrectionHistoryError('only abandonment holds the instance of an unactivated replacement')


def _participants(slots):
    placed = sorted((slot for slot in slots if slot['ordinal'] is not None), key=lambda slot: slot['ordinal'])
    if any(slot['ordinal'] != place for place, slot in enumerate(placed)):
        raise CorrectionHistoryError('the established participant positions must be consecutive from the first')
    participants = tuple(
        Participant(slot['role'], _value(slot['identity_state'], slot['memory_id']),
                    _value(slot['instance_state'], slot['incarnation_id']),
                    json.loads(slot['preimage']) if slot['preimage'] is not None else None, slot['entry_id'])
        for slot in placed)
    evidence = {slot['ordinal']: RouteEvidence.from_json(slot['route_evidence'])
                for slot in placed if slot['route_evidence'] is not None}
    return placed, participants, evidence


def _decision(rows, participants):
    row = rows.operation
    kind = row['kind']
    # Every forgotten target counts, whether or not its place was kept.
    forgotten = sum(1 for slot in rows.slots if slot['role'] == 'target' and slot['identity_state'] == 'erased')
    anchor = row['anchor_event_id']
    # The memory whose timeline holds the entry describing the decision, while that memory is kept.
    if kind == 'readopt':
        recorded_on = participants[0].known_id
    else:
        recorded_on = next((part.known_id for part in participants
                            if anchor is not None and part.event_id == anchor), None)
    owned = rows.effects
    return Operation(
        public_id=row['public_id'], kind=kind, at=stored_time(row['decision_at']), reason=row['reason'],
        attribution=json.loads(row['attribution']),
        assertion=json.loads(row['assertion']) if row['assertion'] is not None else None,
        recorded_on=recorded_on, participants=participants,
        disposition=WinnerDisposition(row['disposition']) if row['disposition'] not in ('unknown', 'erased')
        else Absent(row['disposition']),
        ownership=Ownership(anchor, owned) if anchor is not None else None,
        forgotten_targets=forgotten if row['inventory'] == 'known' else None,
        incoming_before=json.loads(row['incoming_before']) if row['incoming_before'] is not None else None,
    )


def _proved(rows: OperationRows) -> StoredOperation:
    row, slots = rows.operation, rows.slots
    key, kind, description = row['operation_key'], row['kind'], row['description']
    _require_shape(kind, slots)
    placed, participants, evidence = _participants(slots)
    operation = _decision(rows, participants)
    complete = rows.retains_all_evidence()
    cancellation = _cancellation(rows, placed)
    _require_proved(operation, description=description, complete=complete, cancellation=cancellation)
    assessment = CorrectionAssessment(operation, complete=complete, canceled=cancellation is not None,
                                      description='kept' if description == 'kept' else Absent(description))
    position = Position(row['anchor_rowid'], row['anchor_step']) if row['anchor_rowid'] is not None else None
    return StoredOperation(key, assessment, position, evidence, cancellation, rows.effects)


def _require_proved(operation: Operation, *, description: str, complete: bool,
                    cancellation: StoredCancellation | None) -> None:
    validate_writer_evidence(operation.attribution)
    if cancellation is not None:
        validate_writer_evidence(cancellation.attribution)
    _require_identities(operation)
    _require_captures(operation, description)
    if cancellation is not None:
        _require_undo(operation, cancellation, complete)


def _require_identities(operation: Operation) -> None:
    participants = operation.participants
    _require_one_instance(participants)
    named = [part.known_id for part in participants if part.known_id is not None]
    if len(set(named)) != len(named):
        raise CorrectionHistoryError('an operation names one memory in two places')
    _require_roles(operation)


def _require_roles(operation):
    winner = operation.winner
    if winner is not None and operation.kind == 'retire':
        raise CorrectionHistoryError('the correction winner contradicts its mode or target')
    if any(isinstance(part.memory_id, str) and part.event_id is None for part in operation.targets):
        raise CorrectionHistoryError('a retained target keeps the entry that retired it')
    if operation.kind == 'readopt':
        operation.validate_readoption()


def _require_captures(operation: Operation, description: str) -> None:
    winner = operation.winner
    if description != 'unknown' and operation.kind in ('replace', 'merge', 'retire'):
        if operation.kind != 'retire':
            _require_replacement(winner)
        _require_targets(operation.targets, winner)
        if description == 'kept':
            _require_described(operation)
            return
    if winner is None or winner.preimage is None:
        return
    if operation.disposition is not WinnerDisposition.REOPENED_RETIRED:
        raise CorrectionHistoryError('only a described correction captures its replacement')
    _require_retired(winner.preimage)


def _require_replacement(winner):
    if winner is None or winner.memory_id is Absent.UNKNOWN:
        raise CorrectionHistoryError('a replacement has no winner or erasure fact')


def _require_targets(targets, winner) -> None:
    retained = [part for part in targets if isinstance(part.memory_id, str)]
    for part in retained:
        validate_snapshot(part.preimage)
        if part.preimage['invalid_at'] is not None:
            raise CorrectionHistoryError('a correction target must have been current before retirement')
    if retained and winner is not None:
        _require_saved_instance(winner)


def _require_saved_instance(winner):
    if isinstance(winner.memory_id, str) and not isinstance(winner.incarnation_id, str):
        raise CorrectionHistoryError('a named replacement keeps its saved instance')


def _require_undo(operation, cancellation, complete):
    if operation.disposition is WinnerDisposition.CREATED and operation.winner_id is not None:
        raise CorrectionHistoryError('an undo removes the replacement its correction created')
    entries = cancellation.undo_entries
    if len(set(entries.values())) != len(entries):
        raise CorrectionHistoryError('an undo names one entry for two participants')
    _require_restored_group(operation.participants, entries, complete)


def _require_restored_group(participants, entries, complete):
    missing = {part.role for place, part in enumerate(participants)
               if isinstance(part.memory_id, str) and place not in entries}
    if 'target' in missing:
        raise CorrectionHistoryError('the inverse does not restore the retained target group exactly once')
    if complete and 'winner' in missing:
        raise CorrectionHistoryError('the inverse does not account for its retained winner')


def _require_retired(captured) -> None:
    """After erasure a reopened replacement keeps only its prior retirement fields."""
    snapshot = isinstance(captured, dict) and set(captured) == set(RETIREMENT_FIELDS)
    if not snapshot or captured['invalid_at'] is None:
        raise CorrectionHistoryError('a reopened replacement was retired before the reopening')
    validate_retirement_state(captured)


def _require_described(operation: Operation) -> None:
    """Check the inventory and preimages of a correction with a retained description."""
    retained = sum(isinstance(part.memory_id, str) for part in operation.targets)
    total = retained + operation.forgotten_targets
    valid_count = total >= 2 if operation.kind == 'merge' else total == 1
    if not valid_count:
        raise CorrectionHistoryError('the correction mode disagrees with its target count')
    _require_disposition(operation)
    winner = operation.winner
    if winner is not None and isinstance(winner.memory_id, str):
        _require_winner_snapshot(winner, operation.disposition)


def _require_disposition(operation):
    disposition = operation.disposition
    if not isinstance(disposition, WinnerDisposition):
        raise CorrectionHistoryError('a described correction states its winner disposition')
    retired = operation.kind == 'retire'
    has_winner = operation.winner is not None
    if (disposition is WinnerDisposition.NONE, has_winner) != (retired, not retired):
        raise CorrectionHistoryError('the winner disposition disagrees with the correction mode')
    if (disposition is WinnerDisposition.REOPENED_RETIRED) != isinstance(operation.incoming_before, list):
        raise CorrectionHistoryError('only a reopening compares references with its prior period')


def _require_winner_snapshot(winner, disposition):
    before = winner.preimage
    if disposition is WinnerDisposition.CREATED:
        if before is not None:
            raise CorrectionHistoryError('a created winner cannot have a retained prior state')
        return
    validate_snapshot(before, winner=True)
    if before['incarnation_id'] != winner.incarnation_id:
        raise CorrectionHistoryError('the winner snapshot names another saved instance')
    if (before['invalid_at'] is None) != (disposition is WinnerDisposition.REUSED_CURRENT):
        raise CorrectionHistoryError('the winner disposition disagrees with its prior state')


def _cancellation(rows: OperationRows, placed: list) -> StoredCancellation | None:
    row = rows.cancellation
    if row is None:
        # An undo entry is only ever written with its undo.
        if any(slot['undo_entry_id'] is not None for slot in rows.slots):
            raise CorrectionHistoryError('the rows hold undo entries without their undo')
        return None
    return StoredCancellation(
        row['commitment'], stored_time(row['decided_at'], required=True), json.loads(row['attribution']),
        Position(row['anchor_rowid'], row['anchor_step']),
        {slot['ordinal']: slot['undo_entry_id'] for slot in placed if slot['undo_entry_id'] is not None},
        rows.compensating)
