"""Write and read the stored record of corrections, readoptions and undos, inside the caller's transaction.

Writers store the facts they are given and nothing they would have to look up: no clock, no record read, no
commit of their own. The reader returns the same typed facts and assessments the rest of the memory package
uses, computed from these rows alone.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from daecore.memory.records.authoring import validate_writer_evidence
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.derivation import (
    AdoptionSlot,
    Correction,
    DerivedState,
    History,
    RouteObservation,
    derive,
    observed,
)
from daecore.memory.records.correction_history.operations import (
    UNOBSERVED,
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
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time, parse_time

from .correction_references import index_names
from .correction_row_data import (
    OperationRows,
    RouteEvidence,
    carried_dates,
    read_rows,
    read_rows_by_key,
)


@dataclass(frozen=True, slots=True, order=True)
class Position:
    """A place in the store's one append order: an entry's rowid, and a step for what wrote no entry."""

    rowid: int
    step: int = 0


def _state(value: Any) -> tuple[str, str | None]:
    if isinstance(value, Absent):
        if value is Absent.UNOBSERVED:
            raise ValueError('an operation stores what it observed, never an unobserved value')
        return value.value, None
    if not isinstance(value, str):
        raise ValueError(f'an operation identity must be text or explicitly absent, not {type(value).__name__}')
    return 'known', value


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
    """A stored time, or None where none is stored; a stored value that is not a time proves nothing, and is never
    read as an unknown time. Every read of a stored time uses this rule."""
    parsed = parse_time(value) if value is not None else None
    if parsed is None and (value is not None or required):
        raise CorrectionHistoryError('the rows hold a time that cannot be read')
    return parsed


def _document(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def write_operation(conn, operation: Operation, *, description: Literal['kept', 'erased', 'unknown'],
                    position: Position | None, route_evidence: Mapping[int, RouteEvidence] | None = None,
                    carried_date: str | None = None, effects: Sequence[str] = ()) -> int:
    """Store one operation and its participants, then read it back strictly; returns its key.

    ``route_evidence`` maps a target's place among the participants to the route recorded for its period. A
    forgotten target that kept its place is an erased participant; one counted in ``forgotten_targets`` without a
    place becomes a slot with no identity and no place. An operation whose ``forgotten_targets`` is None has no
    established inventory, which a kept description always establishes. The operation's effect entries are the
    ones its ownership lists; an operation without one holds ``effects``, the entries older history shows it wrote,
    in append order.
    """
    participants = operation.participants
    evidence = dict(route_evidence or {})
    for place in evidence:
        if type(place) is not int or not 0 <= place < len(participants) or participants[place].role != 'target':
            raise ValueError('route evidence names no retired target of the operation')
    if operation.ownership is not None and effects:
        raise ValueError('an operation that lists what it owns holds exactly that')
    held = operation.ownership.owned_event_ids if operation.ownership is not None else tuple(effects)
    placed = sum(1 for part in participants if part.role == 'target' and part.memory_id is Absent.ERASED)
    unplaced = operation.forgotten_targets - placed if operation.forgotten_targets is not None else 0
    if unplaced < 0:
        raise ValueError('the forgotten-target count leaves out a target that kept its place')
    disposition = operation.disposition
    kept = description == 'kept'
    cursor = conn.execute(
        'INSERT INTO correction_operations(public_id, kind, description, inventory, decision_at, reason, attribution,'
        ' disposition, anchor_event_id, incoming_before, assertion, carried_date, anchor_rowid, anchor_step)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
        (operation.public_id, operation.kind, description,
         'known' if operation.forgotten_targets is not None else 'unknown',
         format_time(operation.at) if operation.at is not None else None, operation.reason,
         json.dumps(dict(operation.attribution), sort_keys=True),
         disposition.value, operation.ownership.anchor_event_id if operation.ownership is not None else None,
         _document(operation.incoming_before) if kept and operation.kind != 'readopt' else None,
         _document(operation.assertion), carried_date,
         position.rowid if position is not None else None, position.step if position is not None else None),
    )
    key = cursor.lastrowid
    rows = []
    for place, part in enumerate(participants):
        identity, memory_id = _state(part.memory_id)
        instance, incarnation_id = _state(part.incarnation_id)
        recorded = evidence.get(place)
        rows.append((key, place, part.role, place, identity, memory_id, instance, incarnation_id,
                     _document(part.preimage), part.event_id, None, recorded.to_json() if recorded else None))
    rows.extend((key, len(participants) + offset, 'target', None, 'erased', None, 'erased', None,
                 None, None, None, None) for offset in range(unplaced))
    conn.executemany('INSERT INTO correction_participants VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', rows)
    conn.executemany('INSERT INTO correction_effects(effect_id, operation_key, ordinal) VALUES (?,?,?)',
                     [(effect, key, ordinal) for ordinal, effect in enumerate(held)])
    _stored(conn, key)
    index_names(conn, key)
    if carried_date is None and operation.public_id is not None and operation.kind in ('replace', 'merge'):
        store_carried_dates(conn, [(None, key, None)])
    return key


def carried_onward(conn, public_ids) -> list[tuple[str | None, int, str | None]]:
    """The standing corrections whose carried dates can depend on these corrections': each one that retired a
    replacement of theirs, and so on down, as ``(its replacement, its key, its stored date)``."""
    return [tuple(row) for row in conn.execute("""
        WITH RECURSIVE winners(id) AS (
            SELECT w.memory_id FROM json_each(?) seed
            JOIN correction_operations op ON op.public_id=seed.value
            JOIN correction_participants w ON w.operation_key=op.operation_key AND w.role='winner'
            WHERE w.memory_id IS NOT NULL
            UNION
            SELECT w.memory_id FROM winners prior
            CROSS JOIN correction_participants t INDEXED BY idx_correction_participant_memory
                  ON t.memory_id=prior.id AND t.role='target'
            JOIN correction_participants w ON w.operation_key=t.operation_key AND w.role='winner'
            WHERE w.memory_id IS NOT NULL
        ) SELECT DISTINCT later_winner.memory_id, op.operation_key, op.carried_date FROM winners
        CROSS JOIN correction_participants t INDEXED BY idx_correction_participant_memory
              ON t.memory_id=winners.id AND t.role='target'
        JOIN correction_operations op ON op.operation_key=t.operation_key
             AND op.public_id IS NOT NULL AND op.kind IN ('replace','merge')
        LEFT JOIN correction_participants later_winner
             ON later_winner.operation_key=op.operation_key AND later_winner.role='winner'
        WHERE op.public_id NOT IN (SELECT value FROM json_each(?))
          AND NOT EXISTS (SELECT 1 FROM correction_cancellations undo WHERE undo.operation_key=op.operation_key)
        ORDER BY op.operation_key""", (json.dumps(sorted(public_ids)),) * 2)]


def recomputed_dates(conn, corrections, *, canceled=()) -> list[str | None]:
    """The date each of ``corrections`` (as ``carried_onward`` gives them) carries, worked out again from what its
    targets captured, with ``canceled`` corrections contributing nothing. One that no longer holds that evidence
    keeps the date it has."""
    public = dict(conn.execute('SELECT operation_key, public_id FROM correction_operations WHERE operation_key IN '
                               '(SELECT value FROM json_each(?))', (json.dumps([key for _w, key, _d in corrections]),)))
    evaluate = carried_dates(conn, canceled=canceled, recompute=frozenset(public.values()))
    values = []
    for _winner, key, stored in corrections:
        value = evaluate(public[key], stored)
        values.append(format_time(value) if value is not None else None)
    return values


def store_carried_dates(conn, corrections, *, canceled=()) -> None:
    """Store the first-recorded date each of these corrections carries onto its replacement."""
    for (_winner, key, stored), value in zip(corrections, recomputed_dates(conn, corrections, canceled=canceled),
                                             strict=True):
        if value != stored:
            conn.execute('UPDATE correction_operations SET carried_date=? WHERE operation_key=?', (value, key))


def carried_date_drift(conn) -> set[str]:
    """The standing corrections whose stored date differs from what their retained evidence gives, for a health
    inspection of the whole store; evidence that cannot be read counts as a difference."""
    standing = [(None, key, stored) for key, stored in conn.execute(
        "SELECT op.operation_key, op.carried_date FROM correction_operations op WHERE op.public_id IS NOT NULL"
        " AND op.kind IN ('replace','merge') AND NOT EXISTS (SELECT 1 FROM correction_cancellations undo"
        ' WHERE undo.operation_key=op.operation_key) ORDER BY op.operation_key')]
    public = dict(conn.execute('SELECT operation_key, public_id FROM correction_operations'))
    drift = set()
    evaluate = carried_dates(conn, recompute=frozenset(public[key] for _w, key, _d in standing))
    for _winner, key, stored in standing:
        try:
            value = evaluate(public[key], stored)
        except (ValueError, KeyError, TypeError):
            drift.add(public[key])
            continue
        if (format_time(value) if value is not None else None) != stored:
            drift.add(public[key])
    return drift


def write_cancellation(conn, operation_key: int, *, commitment: str | None, decided_at,
                       attribution: Mapping[str, Any], position: Position, undo_entries: Mapping[int, str],
                       compensating_ids: tuple[str, ...] = (), reason: str | None = None,
                       retained_winner_digest: str | None = None) -> int:
    """Store one applied undo of ``operation_key``: the entry it wrote for each participant, by the participant's
    place, and the compensating entries. An undo that kept a retired replacement can carry proof of its
    state at that instant. Preserve the undo's own reason when it recorded one.
    An undo written before decisions were sealed has no commitment. Return the stored undo's key."""
    cursor = conn.execute(
        'INSERT INTO correction_cancellations(operation_key, commitment, decided_at, retained_winner_digest, reason, attribution,'
        ' anchor_rowid, anchor_step) VALUES (?,?,?,?,?,?,?,?)',
        (operation_key, commitment, format_time(decided_at), retained_winner_digest, reason, json.dumps(dict(attribution), sort_keys=True),
         position.rowid, position.step),
    )
    key = cursor.lastrowid
    for place, entry in undo_entries.items():
        updated = conn.execute('UPDATE correction_participants SET undo_entry_id = ? WHERE operation_key = ?'
                               ' AND ordinal = ? AND undo_entry_id IS NULL', (entry, operation_key, place))
        if updated.rowcount != 1:
            raise ValueError('an undo entry names no participant of its operation')
    conn.executemany('INSERT INTO correction_effects(effect_id, cancellation_key, ordinal) VALUES (?,?,?)',
                     [(effect, key, ordinal) for ordinal, effect in enumerate(compensating_ids)])
    index_names(conn, operation_key)
    return key


def write_undo(conn, decision, appended, *, attribution=None) -> int | None:
    """Store the undo a sealed ``decision`` applied, from the entries it appended, after they were inserted, and
    after the caller has erased any removed instances; returns its key.

    Each undo entry belongs to the participant whose memory it is on; every other appended entry compensates for an
    effect. An undo that appended nothing sits after the last rowid ever allocated. Clear the original correction's reason.
    Reapplying the same sealed undo with nothing appended returns None. A conflicting undo is refused.
    The stored undo is then read back strictly, so an undo that leaves out a retained participant fails its write.
    """
    stored = read_operation(conn, decision.correction_id)
    if stored is None:
        if not appended:
            # Recovery can see a snapshot predating the correction, or one whose last participant was forgotten.
            return None
        raise ValueError('an undo names an operation the store does not hold')
    if stored.cancellation is not None:
        if stored.cancellation.commitment != decision.commitment:
            raise ValueError('the operation was already undone by another decision')
        if appended:
            raise ValueError('an undo the store already holds cannot append again')
        return None
    participants = stored.assessment.operation.participants
    undo, compensating = {}, []
    for entry in appended:
        if entry.event_type is not MemoryEventType.CORRECTION_REVERTED:
            compensating.append(entry.event_id)
            continue
        place = next((place for place, part in enumerate(participants) if part.known_id == entry.record_id), None)
        if place is None or place in undo:
            raise ValueError('an undo entry names no single participant of its operation')
        undo[place] = entry.event_id
    if appended:
        position = Position(conn.execute('SELECT rowid FROM events WHERE event_id = ?',
                                         (appended[0].event_id,)).fetchone()[0])
    else:
        position = _after_last_allocated(conn)
    conn.execute('UPDATE correction_operations SET reason = NULL WHERE operation_key = ?', (stored.key,))
    key = write_cancellation(conn, stored.key, commitment=decision.commitment,
                             decided_at=parse_time(decision.canceled_at),
                             attribution=decision.attribution if attribution is None else attribution,
                             position=position, undo_entries=undo, compensating_ids=tuple(compensating))
    read_operation(conn, decision.correction_id)
    # The undone correction now carries nothing, so the corrections that carried a date on from it are worked out
    # again; the rest of the store's dates are untouched.
    store_carried_dates(conn, carried_onward(conn, [decision.correction_id]))
    return key


def _after_last_allocated(conn) -> Position:
    """The next step after the last events rowid ever allocated, which an erased entry never frees."""
    row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'events'").fetchone()
    anchor = row[0] if row is not None else 0
    step = conn.execute(
        'SELECT MAX(anchor_step) FROM (SELECT anchor_step FROM correction_operations WHERE anchor_rowid = ?'
        ' UNION ALL SELECT anchor_step FROM correction_cancellations WHERE anchor_rowid = ?)', (anchor, anchor),
    ).fetchone()[0]
    return Position(anchor, (step or 0) + 1)


@dataclass(frozen=True, slots=True)
class AbandonedStaging:
    """An unactivated replacement whose target was erased. Only the surviving replacement is identified."""

    fault_ref: int
    memory_id: str
    instance: str
    staged_at: str
    position: Position
    step = 'abandon'

    def created_at(self):
        return self.staged_at

    def staged_instance(self):
        return self.instance


def _abandoned(rows: OperationRows) -> AbandonedStaging:
    op = rows.operation
    if op['kind'] != 'abandon' or len(rows.slots) != 1 or rows.cancellation or rows.effects or rows.compensating:
        raise CorrectionHistoryError('an abandoned staging names only the replacement it closed')
    slot = rows.slots[0]
    captured = json.loads(slot['preimage']) if slot['preimage'] is not None else None
    if (slot['role'] != 'staged' or slot['ordinal'] != 0 or slot['identity_state'] != 'known'
            or slot['instance_state'] != 'known' or slot['entry_id'] or slot['undo_entry_id']
            or not isinstance(captured, dict) or captured.keys() != {'created_at'}):
        raise CorrectionHistoryError('an abandoned staging must identify its saved instance and creation time')
    created = stored_time(captured['created_at'], required=True)
    return AbandonedStaging(op['operation_key'], slot['memory_id'], slot['incarnation_id'], format_time(created),
                            Position(op['anchor_rowid'], op['anchor_step']))


def write_abandonment(conn, identity: str, instance: str, created_at: str) -> int:
    """Record a staged replacement's zero-length validity period at the current append position."""
    at = format_time(stored_time(created_at, required=True))
    prior = conn.execute("SELECT operation_key FROM correction_participants WHERE role='staged' AND memory_id=?"
                         ' AND incarnation_id=?', (identity, instance)).fetchone()
    if prior is not None:
        stored = _abandoned(read_rows_by_key(conn, prior[0]))
        if stored.staged_at != at:
            raise CorrectionHistoryError('the saved instance was already abandoned with another creation time')
        return prior[0]
    position = _after_last_allocated(conn)
    key = conn.execute('INSERT INTO correction_operations(kind, description, inventory, attribution, disposition,'
                       " anchor_rowid, anchor_step) VALUES ('abandon','none','none','{}','none',?,?)",
                       (position.rowid, position.step)).lastrowid
    conn.execute('INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state,'
                 " memory_id, instance_state, incarnation_id, preimage) VALUES (?,0,'staged',0,'known',?,'known',?,?)",
                 (key, identity, instance, json.dumps({'created_at': at})))
    index_names(conn, key)
    return key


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
    """One stored operation as the reader returns it: its key, its facts and what its rows establish about it.

    ``effects`` are the effect entries it holds, in owned order: those its ownership lists, or for an operation
    without one, those older history shows it wrote.
    """

    key: int
    assessment: CorrectionAssessment
    position: Position | None
    route_evidence: Mapping[int, RouteEvidence]
    carried_date: str | None
    cancellation: StoredCancellation | None
    effects: tuple[str, ...]


def read_operation(conn, public_id: str) -> StoredOperation | None:
    """The stored operation with this public id, proved, or None when no row holds it."""
    rows = read_rows(conn, public_id)
    return None if rows is None else prove(rows)


def _stored(conn, key: int) -> StoredOperation:
    return prove(read_rows_by_key(conn, key))


def prove(rows: OperationRows) -> StoredOperation:
    """The operation these rows hold, proved as every read proves it; a stored value that cannot be read as its fact
    proves nothing."""
    try:
        return _proved(rows)
    except CorrectionHistoryError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise CorrectionHistoryError('the rows hold a fact that cannot be read') from exc


def _require_shape(kind: str, slots) -> None:
    """The roles an operation's slots can take: a readoption holds the reviewed path it restored and nothing else; a
    correction holds no path. (An operation itself refuses a second replacement.)"""
    roles = {slot['role'] for slot in slots}
    if kind == 'readopt' and roles != {'path'}:
        raise CorrectionHistoryError('a readoption holds the whole reviewed path it restored')
    if kind != 'readopt' and 'path' in roles:
        raise CorrectionHistoryError('a correction holds its targets and replacement, not a reviewed path')
    if 'staged' in roles:
        raise CorrectionHistoryError('only abandonment holds the instance of an unactivated replacement')


def _proved(rows: OperationRows) -> StoredOperation:
    row, slots = rows.operation, rows.slots
    key, kind, description = row['operation_key'], row['kind'], row['description']
    _require_shape(kind, slots)
    placed = sorted((slot for slot in slots if slot['ordinal'] is not None), key=lambda slot: slot['ordinal'])
    if any(slot['ordinal'] != place for place, slot in enumerate(placed)):
        raise CorrectionHistoryError('the established participant positions must be consecutive from the first')
    # Every forgotten target counts, whether or not its place was kept.
    forgotten = sum(1 for slot in slots if slot['role'] == 'target' and slot['identity_state'] == 'erased')
    participants = tuple(
        Participant(slot['role'], _value(slot['identity_state'], slot['memory_id']),
                    _value(slot['instance_state'], slot['incarnation_id']),
                    json.loads(slot['preimage']) if slot['preimage'] is not None else None, slot['entry_id'])
        for slot in placed)
    evidence = {slot['ordinal']: RouteEvidence.from_json(slot['route_evidence'])
                for slot in placed if slot['route_evidence'] is not None}
    kept = description == 'kept'
    anchor = row['anchor_event_id']
    # The memory whose timeline holds the entry describing the decision, while that memory is kept.
    if kind == 'readopt':
        recorded_on = participants[0].known_id
    else:
        recorded_on = next((part.known_id for part in participants
                            if anchor is not None and part.event_id == anchor), None)
    owned = rows.effects
    operation = Operation(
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
    complete = rows.retains_all_evidence()
    cancellation = _cancellation(rows, placed)
    if rows.cancellation is not None and rows.cancellation['retained_winner_digest'] is not None and (
            operation.disposition is not WinnerDisposition.CREATED or not operation.winner_id or
            not operation.winner.known_incarnation or row['description'] != 'kept' or rows.cancellation['commitment'] is not None):
        raise CorrectionHistoryError('only a retained replacement set aside by its undo can carry its state digest')
    for place in evidence:
        participant = operation.participants[place]
        if evidence[place].basis == 'historical' and (operation.public_id is not None and operation.kind != 'unknown' or participant.role != 'target'):
            raise CorrectionHistoryError('a historical route hint must belong to an unidentified retirement notice')
        if participant.role == 'winner' and (operation.disposition is not WinnerDisposition.CREATED or not cancellation):
            raise CorrectionHistoryError('a replacement owns a closed period only when its undo kept it closed')
    _require_proved(operation, description=description, complete=complete, cancellation=cancellation)
    assessment = CorrectionAssessment(operation, complete=complete, canceled=cancellation is not None,
                                      description='kept' if kept else Absent(description))
    position = Position(row['anchor_rowid'], row['anchor_step']) if row['anchor_rowid'] is not None else None
    return StoredOperation(key, assessment, position, evidence, row['carried_date'], cancellation, owned)


def _require_proved(operation: Operation, *, description: str, complete: bool,
                    cancellation: StoredCancellation | None) -> None:
    """What every read of an operation proves before answering, as its history's own validation did.

    One instance per participant, one place per memory, no replacement for a retirement, and the entry that retired
    each retained target. A readoption's path is the whole reviewed path its entry recorded. A correction whose
    entries recorded their decision (a kept or erased description) names its replacement or records its erasure, and
    keeps for each retained target a valid captured state from while it was current; while a target is retained,
    its entry recorded a named replacement's saved instance, so that instance is kept too. A described one also
    keeps what its description established: its target count, the captured state of a replacement it reused or
    reopened and of no other, and the evidence only a reopening keeps. Without its description, a correction keeps a
    captured state only for a replacement it reopened: its state before the reopening, which an undo recorded when
    it restored that state. An undo accounts for every retained
    participant it had to restore, each by its own entry. What the timeline must hold for it is proved where the
    timeline is read (``prove_timeline``).
    """
    validate_writer_evidence(operation.attribution)
    if cancellation is not None:
        validate_writer_evidence(cancellation.attribution)
    participants = operation.participants
    _require_one_instance(participants)
    named = [part.known_id for part in participants if part.known_id is not None]
    if len(set(named)) != len(named):
        raise CorrectionHistoryError('an operation names one memory in two places')
    winner = operation.winner
    if winner is not None and operation.kind == 'retire':
        raise CorrectionHistoryError('the correction winner contradicts its mode or target')
    if any(part.role == 'target' and isinstance(part.memory_id, str) and part.event_id is None for part in participants):
        raise CorrectionHistoryError('a retained target keeps the entry that retired it')
    if operation.kind == 'readopt':
        operation.validate_readoption()
    if operation.kind in ('replace', 'merge') and description != 'unknown' and (
            winner is None or winner.memory_id is Absent.UNKNOWN):
        raise CorrectionHistoryError('a replacement has no winner or erasure fact')
    if operation.kind in ('replace', 'merge', 'retire') and description != 'unknown':
        retained = [part for part in operation.targets if isinstance(part.memory_id, str)]
        for part in retained:
            validate_snapshot(part.preimage)
            if part.preimage['invalid_at'] is not None:
                raise CorrectionHistoryError('a supersession target must have been current before the operation')
        if (retained and winner is not None and isinstance(winner.memory_id, str)
                and not isinstance(winner.incarnation_id, str)):
            raise CorrectionHistoryError('a named replacement keeps its saved instance')
    if description == 'kept' and operation.kind in ('replace', 'merge', 'retire'):
        _require_described(operation)
    elif winner is not None and winner.preimage is not None:
        if operation.disposition is not WinnerDisposition.REOPENED_RETIRED:
            raise CorrectionHistoryError('only a described correction captures its replacement')
        _require_retired(winner.preimage)
    if cancellation is None:
        return
    entries = cancellation.undo_entries
    if len(set(entries.values())) != len(entries):
        raise CorrectionHistoryError('an undo names one entry for two participants')
    for place, part in enumerate(participants):
        retained = isinstance(part.memory_id, str)
        if part.role == 'target' and retained and place not in entries:
            raise CorrectionHistoryError('the inverse does not restore the retained target group exactly once')
        if part.role == 'winner' and retained and complete and place not in entries:
            raise CorrectionHistoryError('the inverse does not account for its retained winner')


def _require_retired(captured) -> None:
    """A reopened replacement's state before the reopening, held without the description: its retirement fields
    alone, as its undo restored them, and a retirement."""
    if not isinstance(captured, dict) or set(captured) != set(RETIREMENT_FIELDS) or captured['invalid_at'] is None:
        raise CorrectionHistoryError('a reopened replacement was retired before the reopening')
    validate_retirement_state(captured)


def _require_described(operation: Operation) -> None:
    """The facts a correction's description established, as the description's own validation required them."""
    retained = sum(isinstance(part.memory_id, str) for part in operation.targets)
    total = retained + operation.forgotten_targets
    if (operation.kind == 'merge' and total < 2) or (operation.kind != 'merge' and total != 1):
        raise CorrectionHistoryError('the correction mode disagrees with its target count')
    disposition = operation.disposition
    if not isinstance(disposition, WinnerDisposition):
        raise CorrectionHistoryError('a described correction states its winner disposition')
    winner = operation.winner
    if (disposition is WinnerDisposition.NONE) != (operation.kind == 'retire') or (
            disposition is not WinnerDisposition.NONE and winner is None):
        raise CorrectionHistoryError('the winner disposition disagrees with the correction mode')
    if (disposition is WinnerDisposition.REOPENED_RETIRED) != isinstance(operation.incoming_before, list):
        raise CorrectionHistoryError('only a reopening compares references with its prior period')
    if winner is None or not isinstance(winner.memory_id, str):
        return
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


class _RowStep:
    """One step of the timeline a stored operation or undo records, read from its rows at its entry's place.

    A step's time is its decision's: the operation's for its closings and its reopening, the undo's for its undo
    entries. An undo leaves a target as the operation captured it, a reopened replacement as it was before, and a
    created replacement it kept closed at the undo; a replacement the operation reused keeps whatever it had become,
    so its undo is no step of its own. The ``other`` step is the entry the operation owns on the replacement it
    reopened, which opens that instance there.
    """

    def __init__(self, stored: StoredOperation, place: int | None, step: str, entry_id: str, at) -> None:
        self.stored, self.place, self.step, self.fault_ref, self.at = stored, place, step, entry_id, at
        operation = stored.assessment.operation
        self.correction_ref = operation.public_id
        part = operation.participants[place] if place is not None else operation.participants[0]
        self.memory_id = part.known_id
        self.description_erased = stored.assessment.description is Absent.ERASED

    @property
    def _part(self) -> Participant:
        return self.stored.assessment.operation.participants[self.place]

    def reopened_instance(self) -> str | None:
        return self._part.incarnation_id if self.step == 'other' else None

    def before(self):
        return DerivedState.from_captured(self._part.preimage)

    def captured_instance(self):
        if self.step == 'unknown_retirement':
            # A historical notice without a capture observed no instance at this step.
            return self._part.known_incarnation or UNOBSERVED
        captured = self._part.preimage
        return observed(captured.get('incarnation_id') if isinstance(captured, dict) else None)

    def closed(self):
        operation = self.stored.assessment.operation
        winner = operation.winner
        evidence = self.stored.route_evidence.get(self.place)
        if self.step == 'unknown_retirement':
            route = evidence.route if evidence is not None and evidence.basis == 'recorded' else UNAVAILABLE_SUCCESSION
            return DerivedState(format_time(self.at), route.target_id, operation.public_id, route,
                                route_known=evidence is not None, closing=self.stored.key)
        redacted = (winner is not None and winner.memory_id is Absent.ERASED) or (
            evidence is not None and evidence.basis == 'forgotten')
        winner_id, incarnation = operation.winner_id, operation.winner_incarnation
        known = winner_id is None or incarnation is not None
        route = (UNAVAILABLE_SUCCESSION if redacted else TERMINAL_SUCCESSION if winner_id is None
                 else SuccessionEndpoint('successor', winner_id, incarnation) if known
                 else evidence.route if evidence is not None else None)
        return DerivedState(format_time(self.at), None if redacted else winner_id, operation.public_id, route,
                            known or (evidence is not None and not redacted))

    def after(self):
        if self.step == 'undo_target' or self.stored.assessment.operation.disposition is not WinnerDisposition.CREATED:
            return self.before()
        evidence = self.stored.route_evidence.get(self.place)
        return DerivedState(format_time(self.at), None, None, TERMINAL_SUCCESSION,
                            route_known=evidence is None, closing=self.stored.key)

    def path(self):
        return [AdoptionSlot(None, None, None) if part.memory_id is Absent.ERASED
                else AdoptionSlot(part.memory_id, observed(part.known_incarnation), DerivedState.from_captured(part.preimage))
                for part in self.stored.assessment.operation.path]


Timeline = Mapping[str, tuple[int, str, str, str]]
"""Timeline entries by id: each entry's place (``rowid``), kind, recorded time and memory."""


def _decision_entries(stored: StoredOperation):
    """The entries a decision and its undo hold, with the memory each is on and the kinds of entry it can be."""
    operation = stored.assessment.operation
    participants, undo = operation.participants, stored.cancellation
    if operation.kind == 'readopt':
        yield operation.public_id, operation.recorded_on, ('readopted',)
    for place, part in enumerate(participants):
        if part.event_id is None:
            continue
        if operation.kind == 'readopt' and place == 0:
            if part.event_id != operation.public_id:
                raise CorrectionHistoryError('the adopted memory must hold its own assertion')
        elif part.role == 'target':
            yield part.event_id, part.known_id, ('superseded', 'canceled_correction')
        else:
            yield part.event_id, part.known_id, ('correction_participant',)
    for place, entry in (undo.undo_entries.items() if undo is not None else ()):
        yield entry, participants[place].known_id, ('correction_reverted',)


def _effect_entries(stored: StoredOperation):
    """The entries a decision and its undo wrote on its replacement, with the kinds of entry each can be."""
    operation, undo = stored.assessment.operation, stored.cancellation
    for effect in stored.effects:
        yield effect, operation.winner_id, ('reaffirmed', 'citations_changed')
    for effect in (undo.compensating_ids if undo is not None else ()):
        yield effect, operation.winner_id, ('citations_changed',)


def _require_held(entries, timeline: Timeline) -> None:
    for entry, memory_id, kinds in entries:
        if entry not in timeline:
            raise CorrectionHistoryError('the rows name an entry the timeline does not hold')
        if timeline[entry][3] != memory_id or timeline[entry][1] not in kinds:
            raise CorrectionHistoryError('an entry the operation holds is not the one its rows describe')


def prove_timeline(stored: StoredOperation, timeline: Timeline) -> None:
    """What the timeline must hold for a proved decision and its undo; ``timeline`` holds at least every entry their
    rows name.

    Each entry the decision and its undo hold is on the timeline, on its memory and of its kind: rows that name
    another entry prove nothing. The entry that described the decision is one of its retirement entries, or is gone
    because forgetting removed the target it was on. Retirement entries an undo rewrote as canceled are all rewritten, only once an undo is
    stored, and none records a time after the undo was decided. What the decision wrote on its replacement is
    proved where those entries are asked about.
    """
    operation = stored.assessment.operation
    undo = stored.cancellation
    _require_held(_decision_entries(stored), timeline)
    anchor = operation.ownership.anchor_event_id if operation.ownership is not None else None
    if anchor in timeline and anchor not in {part.event_id for part in operation.targets}:
        raise CorrectionHistoryError('the decision is described by an entry that is not one of its own')
    if anchor is not None and anchor not in timeline and not operation.forgotten_targets:
        raise CorrectionHistoryError('the entry describing the decision is gone though none of its targets was forgotten')
    retiring = [part.event_id for part in operation.targets if part.event_id is not None]
    kinds = {timeline[entry][1] for entry in retiring}
    if 'canceled_correction' in kinds:
        if len(kinds) > 1 or undo is None:
            raise CorrectionHistoryError('a canceled correction requires its matching complete undo audit')
        if any(undo.decided_at < stored_time(timeline[entry][2], required=True) for entry in retiring):
            raise CorrectionHistoryError('a canceled correction requires its actual cancellation time')


def _operation_steps(stored: StoredOperation, timeline: Timeline):
    """One proved operation's steps in place order, its closing steps, and the routes forgetting recorded for it.

    The timeline holds what the decision needs (``prove_timeline``) and every entry it and its undo wrote on its
    replacement, whether or not that entry makes a step. Only an operation whose decision time is unknown takes each
    step's time from its own entry, as its history did.
    """
    operation = stored.assessment.operation
    undo = stored.cancellation
    prove_timeline(stored, timeline)
    _require_held(_effect_entries(stored), timeline)

    def place_of(entry_id: str, decided) -> tuple[int, Any]:
        rowid, _kind, own, _memory = timeline[entry_id]
        return rowid, decided if decided is not None else stored_time(own, required=True)

    steps, closing, observations = [], [], []
    if operation.kind == 'readopt':
        rowid, at = place_of(operation.public_id, operation.at)
        return [(rowid, _RowStep(stored, None, 'adopt', operation.public_id, at))], closing, observations
    for place, part in enumerate(operation.participants):
        if part.role == 'target' and part.event_id is not None:
            rowid, at = place_of(part.event_id, operation.at)
            # A notice can retain a route hint after the memory has become current again.
            # Only evidence for the recorded retirement establishes a closing step.
            evidence = stored.route_evidence.get(place)
            notice = operation.public_id is None or operation.kind == 'unknown'
            if notice and (evidence is None or evidence.basis == 'historical'):
                continue
            kind = 'unknown_retirement' if notice else 'close'
            step = _RowStep(stored, place, kind, part.event_id, at)
            closing.append((rowid, step))
            if evidence is not None and evidence.basis == 'forgotten':
                owner = stored.key if notice else operation.public_id
                observations.append(RouteObservation(part.known_id, owner, format_time(at), evidence.route,
                                                     step.captured_instance()))
    steps.extend(closing)
    winner = operation.winner
    if operation.disposition is WinnerDisposition.REOPENED_RETIRED and isinstance(operation.winner_incarnation, str):
        place = operation.participants.index(winner)
        for effect_id in stored.effects:
            if timeline[effect_id][1] == MemoryEventType.REAFFIRMED.value:
                rowid, at = place_of(effect_id, operation.at)
                steps.append((rowid, _RowStep(stored, place, 'other', effect_id, at)))
    for place, entry in (undo.undo_entries.items() if undo is not None else ()):
        role = operation.participants[place].role
        if role == 'winner' and operation.disposition is WinnerDisposition.REUSED_CURRENT:
            continue
        rowid, at = place_of(entry, undo.decided_at)
        steps.append((rowid, _RowStep(stored, place, 'undo_replacement' if role == 'winner' else 'undo_target',
                                      entry, at)))
    if undo is not None and winner is not None and operation.disposition is WinnerDisposition.CREATED:
        evidence = stored.route_evidence.get(operation.participants.index(winner))
        if evidence is not None:
            observations.append(RouteObservation(winner.known_id, stored.key, format_time(undo.decided_at),
                                                 evidence.route, observed(winner.known_incarnation)))
    return steps, closing, observations


def _history_rows(conn, memory_ids):
    """Every decision, or only the decisions that name one of ``memory_ids``.

    A memory's own retirement state follows from the decisions that name it and from no other, so a read for
    some memories costs what names them, however long the history those decisions belong to.
    """
    if memory_ids is None:
        keys = conn.execute('SELECT operation_key FROM correction_operations ORDER BY operation_key')
    else:
        keys = conn.execute('SELECT DISTINCT slot.operation_key FROM json_each(?) seed'
                            ' CROSS JOIN correction_participants slot INDEXED BY idx_correction_participant_memory'
                            ' ON slot.memory_id=seed.value ORDER BY slot.operation_key',
                            (json.dumps(sorted(memory_ids)),))
    for (key,) in keys.fetchall():
        yield read_rows_by_key(conn, key, entries=True)


def unowned_entry_memories(conn, memory_ids=None):
    """Yield memories whose participation entries have no matching decision slot in this snapshot."""
    where = '' if memory_ids is None else ' AND e.record_id IN (SELECT value FROM json_each(?))'
    args = () if memory_ids is None else (json.dumps(sorted(memory_ids)),)
    yield from (row[0] for row in conn.execute(
        "SELECT e.record_id FROM events e WHERE e.event_type IN "
        "('superseded','canceled_correction','correction_reverted','readopted','correction_participant')" + where +
        ' AND NOT EXISTS (SELECT 1 FROM correction_participants p WHERE p.entry_id=e.event_id AND p.memory_id=e.record_id)'
        ' AND NOT EXISTS (SELECT 1 FROM correction_participants p WHERE p.undo_entry_id=e.event_id AND p.memory_id=e.record_id)'
        " AND NOT EXISTS (SELECT 1 FROM correction_operations o JOIN correction_participants p USING(operation_key)"
        " WHERE o.kind='readopt' AND o.public_id=e.event_id AND p.ordinal=0 AND p.memory_id=e.record_id)", args))


def bind_closing_operations(conn, memory_ids):
    """Bind the restored records, or every record during whole-store conversion, from their complete history."""
    bind_derived_closings(conn, derive(read_history(conn, memory_ids)), memory_ids=memory_ids)


def bind_derived_closings(conn, history, *, memory_ids=None):
    """Publish the closing keys from a single replay, rejecting any contradictory decision."""
    if history.faults:
        faults = ', '.join(sorted(map(str, history.faults)))
        raise CorrectionHistoryError(f'The retained correction history conflicts at {faults}.')
    for identity, expected in history.expected.items():
        if memory_ids is not None and identity not in memory_ids:
            continue
        closing, _at = expected.state.period
        if isinstance(closing, str):
            row = conn.execute('SELECT operation_key FROM correction_operations WHERE public_id=?', (closing,)).fetchone()
            if row is None:
                raise CorrectionHistoryError('the closing correction has no stored operation')
            closing = row[0]
        conn.execute('UPDATE records SET closing_operation_key=? WHERE id=? AND closing_operation_key IS NOT ?',
                     (closing, identity, closing))


def read_history(conn, memory_ids=None, *, retained_instances=None):
    """The ordered decisions that name the selected memories, or every decision for a full inspection.

    A history read for some memories establishes their states alone (``History.scope``); ``retained_instances``
    then collects only their instances. Timeline rows establish placement and event kind. All retirement facts,
    including reopenings, come from the decisions themselves. An ordinary assertion or citation cannot open a
    new validity period.
    """
    scope = None if memory_ids is None else frozenset(memory_ids)
    steps, corrections, observations, faults = [], {}, [], set()
    for rows in _history_rows(conn, scope):
        if retained_instances is not None:
            for slot in rows.slots:
                if slot['memory_id'] is not None and (scope is None or slot['memory_id'] in scope):
                    instances = retained_instances.setdefault(slot['memory_id'], set())
                    if slot['incarnation_id'] is not None:
                        instances.add(slot['incarnation_id'])
        row = rows.operation
        try:
            if row['kind'] == 'abandon':
                step = _abandoned(rows)
                steps.append((step.position, step))
                continue
            stored = prove(rows)
            mine, closing, routes = _operation_steps(stored, rows.timeline())
        except CorrectionHistoryError:
            # A decision its rows do not prove is a fault under its own id; the rest of the timeline still reads.
            faults.add(row['public_id'] or row['operation_key'])
            continue
        steps.extend((Position(rowid), step) for rowid, step in mine)
        observations.extend(routes)
        operation = stored.assessment.operation
        if operation.public_id is None or operation.kind in ('readopt', 'unknown'):
            continue
        winner = operation.winner
        # A created replacement its undo kept, closed, still has a slot with an identity; one the undo removed has
        # an erased slot.
        corrections[operation.public_id] = Correction(
            operation, tuple(step for _rowid, step in sorted(closing, key=lambda item: item[0])),
            undo_records_states=True,
            undo_retains_created_winner=(stored.cancellation is not None
                                         and operation.disposition is WinnerDisposition.CREATED
                                         and winner is not None and isinstance(winner.memory_id, str)),
            created_winner_closing=stored.key,
        )
    steps.sort(key=lambda item: item[0])
    return History(corrections, tuple(step for _rowid, step in steps), observations, frozenset(faults), scope)


def surviving_routes(conn, changes):
    """Attach each published route to the slot closing that memory in this writer's snapshot."""
    if not changes:
        return {}
    rebuilt = derive(read_history(conn, changes))
    routes = {}
    for identity, (invalid_at, closed_by, route) in changes.items():
        expected = rebuilt.expected.get(identity)
        if expected is None or (expected.state.invalid_at, expected.state.closed_by) != (invalid_at, closed_by):
            continue
        closing, _at = expected.state.period
        if closing is None or closing in rebuilt.faults:
            continue
        if isinstance(closing, int):
            row = conn.execute('SELECT operation_key, slot_key FROM correction_participants WHERE operation_key=?'
                               " AND memory_id=? AND role IN ('target','winner')", (closing, identity)).fetchone()
        else:
            row = conn.execute('SELECT op.operation_key, slot.slot_key FROM correction_operations op'
                               ' JOIN correction_participants slot USING(operation_key)'
                               " WHERE op.public_id=? AND slot.memory_id=? AND slot.role='target'",
                               (closing, identity)).fetchone()
        if row is not None:
            routes[tuple(row)] = route
    return routes


__all__ = ['Position', 'StoredCancellation', 'StoredOperation', 'Timeline', 'bind_closing_operations',
           'bind_derived_closings', 'carried_date_drift', 'carried_onward', 'prove', 'prove_timeline', 'read_history',
           'read_operation', 'recomputed_dates', 'store_carried_dates', 'stored_time', 'surviving_routes',
           'unowned_entry_memories', 'write_abandonment', 'write_cancellation', 'write_operation', 'write_undo']
