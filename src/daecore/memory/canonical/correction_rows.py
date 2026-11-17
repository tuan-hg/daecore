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

from daecore.memory.records.authorship import ATTRIBUTION_FIELDS
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.derivation import (
    AdoptionSlot,
    Correction,
    DerivedState,
    History,
    RouteObservation,
    observed,
)
from daecore.memory.records.correction_history.entries import HistoryEntry
from daecore.memory.records.correction_history.occurrences import (
    CorrectionHistoryError,
    WinnerDisposition,
    validate_adoption_event,
    validate_retirement_state,
    validate_snapshot,
)
from daecore.memory.records.correction_history.operations import (
    STEP_KINDS,
    Absent,
    CorrectionAssessment,
    Operation,
    Ownership,
    Participant,
)
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time, parse_time

_SUCCESSION_KEY = 'succession'


@dataclass(frozen=True, slots=True)
class RouteEvidence:
    """The route recorded for the period a target's operation closed, when the operation cannot establish it.

    ``forgotten``: forgetting recorded it when the replacement was erased or rerouted, so an undo could no longer
    restore everything. ``recorded``: the target's stored route named the replacement's instance, which the
    operation itself never recorded.
    """

    basis: Literal['forgotten', 'recorded']
    route: SuccessionEndpoint

    def to_json(self) -> str:
        return json.dumps({'basis': self.basis, 'route': self.route.to_dict()}, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> RouteEvidence:
        document = json.loads(value)
        if set(document) != {'basis', 'route'} or document['basis'] not in ('forgotten', 'recorded'):
            raise ValueError('route evidence has an unknown shape')
        return cls(document['basis'], SuccessionEndpoint.from_dict(document['route']))


@dataclass(frozen=True, slots=True)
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
    return key


def write_cancellation(conn, operation_key: int, *, commitment: str | None, decided_at,
                       attribution: Mapping[str, Any], position: Position, undo_entries: Mapping[int, str],
                       compensating_ids: tuple[str, ...] = ()) -> int:
    """Store one applied undo of ``operation_key``: the entry it wrote for each participant, by the participant's
    place, and the compensating entries; returns its key. ``commitment`` is None for an undo from before undo
    decisions were sealed."""
    cursor = conn.execute(
        'INSERT INTO correction_cancellations(operation_key, commitment, decided_at, attribution, anchor_rowid,'
        ' anchor_step) VALUES (?,?,?,?,?,?)',
        (operation_key, commitment, format_time(decided_at), json.dumps(dict(attribution), sort_keys=True),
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
    return key


def write_undo(conn, decision, appended, removals: Mapping[str, str] | None = None) -> int | None:
    """Store the undo a sealed ``decision`` applied, from the entries it appended, after they were inserted, and
    the exact instances it removed (``removals``, memory id to instance); returns its key.

    Each undo entry belongs to the participant whose memory it is on; every other appended entry compensates for an
    effect. An undo that appended nothing sits after the last rowid ever allocated. The undo takes back the
    decision's reason, and every slot of a removed instance becomes an erased slot. Applying the same sealed undo
    again with nothing appended applies nothing new and returns None; an undo sealed by another decision is refused.
    The stored undo is then read back strictly, so an undo that leaves out a retained participant fails its write.
    """
    stored = read_operation(conn, decision.correction_id)
    if stored is None:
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
    key = write_cancellation(conn, stored.key, commitment=decision.commitment,
                             decided_at=parse_time(decision.canceled_at),
                             attribution=dict(zip(ATTRIBUTION_FIELDS, decision.actor, strict=True)),
                             position=position, undo_entries=undo, compensating_ids=tuple(compensating))
    conn.execute('UPDATE correction_operations SET reason = NULL WHERE operation_key = ?', (stored.key,))
    erase_instances(conn, removals or {})
    read_operation(conn, decision.correction_id)
    return key


def erase_instances(conn, instances: Mapping[str, str]) -> None:
    """Turn every slot of these exact instances (memory id to instance) into an erased slot: its place and role stay,
    and nothing that identifies the memory or describes it. The effects on such an instance, owned by an operation
    it replaced for or written by an undo of one, go with their entries. An operation left with no memory it
    involved goes entirely, with its undo and effects: a decision lives while any of its memories is kept."""
    pairs = list(instances.items())
    touched = {key for pair in pairs for (key,) in conn.execute(
        'SELECT operation_key FROM correction_participants WHERE memory_id = ? AND incarnation_id = ?', pair)}
    replacing = ("SELECT operation_key FROM correction_participants WHERE role = 'winner' AND memory_id = ?"
                 ' AND incarnation_id = ?')
    conn.executemany(f'DELETE FROM correction_effects WHERE operation_key IN ({replacing})'
                     ' OR cancellation_key IN (SELECT cancellation_key FROM correction_cancellations'
                     f' WHERE operation_key IN ({replacing}))', [pair * 2 for pair in pairs])
    conn.executemany(
        "UPDATE correction_participants SET identity_state = 'erased', memory_id = NULL, instance_state = 'erased',"
        ' incarnation_id = NULL, preimage = NULL, entry_id = NULL, undo_entry_id = NULL, route_evidence = NULL'
        ' WHERE memory_id = ? AND incarnation_id = ?', pairs)
    gone = [(key,) for key in sorted(touched) if conn.execute(
        "SELECT 1 FROM correction_participants WHERE operation_key = ? AND identity_state != 'erased' LIMIT 1",
        (key,)).fetchone() is None]
    for statement in ('DELETE FROM correction_effects WHERE operation_key = ?1 OR cancellation_key IN'
                      ' (SELECT cancellation_key FROM correction_cancellations WHERE operation_key = ?1)',
                      'DELETE FROM correction_cancellations WHERE operation_key = ?',
                      'DELETE FROM correction_participants WHERE operation_key = ?',
                      'DELETE FROM correction_operations WHERE operation_key = ?'):
        conn.executemany(statement, gone)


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


def _complete(described: bool, participants: list, forgotten: int, evidence: Mapping[int, RouteEvidence]) -> bool:
    """What an undo would need is still held: the entry describing the decision, every target, the replacement, no
    route forgetting recorded, and no captured state with an erased reference or a route lost to forgetting."""
    if not described or forgotten or any(row['identity_state'] == 'erased' for row in participants):
        return False
    if any(item.basis == 'forgotten' for item in evidence.values()):
        return False
    for row in participants:
        captured = json.loads(row['preimage']) if row['preimage'] is not None else None
        if row['role'] in ('target', 'winner') and isinstance(captured, dict) and (
                captured.get('erased_references') or captured.get(_SUCCESSION_KEY) == {'state': 'unavailable'}):
            return False
    return True


@dataclass(frozen=True, slots=True)
class OperationRows:
    """Everything the rows hold about one operation, as one read saw it.

    Its row, its slots in slot order, its undo, and the effect entries the operation and its undo own, in owned
    order. When asked for, ``entries`` gives each entry it holds that is on the timeline, by id: its place
    (``rowid``), kind (``event_type``), memory (``record_id``) and recorded time (``created_at``).
    """

    operation: Mapping[str, Any]
    slots: tuple[Mapping[str, Any], ...]
    cancellation: Mapping[str, Any] | None
    effects: tuple[str, ...]
    compensating: tuple[str, ...]
    entries: Mapping[str, Mapping[str, Any]]


def _object(alias: str, *columns: str) -> str:
    return 'json_object(' + ','.join(f"'{column}',{alias}.{column}" for column in columns) + ')'


_ROWS_SQL = f"""WITH op AS (SELECT * FROM correction_operations WHERE {{where}})
SELECT 'operation', {_object('op', 'operation_key', 'public_id', 'kind', 'description', 'inventory', 'decision_at',
                             'reason', 'attribution', 'disposition', 'anchor_event_id', 'incoming_before', 'assertion',
                             'carried_date', 'anchor_rowid', 'anchor_step')} FROM op
UNION ALL SELECT 'slot', {_object('slot', 'slot_key', 'role', 'ordinal', 'identity_state', 'memory_id',
                                  'instance_state', 'incarnation_id', 'preimage', 'entry_id', 'undo_entry_id',
                                  'route_evidence')}
    FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
UNION ALL SELECT 'cancellation', {_object('undone', 'cancellation_key', 'commitment', 'decided_at', 'attribution',
                                          'anchor_rowid', 'anchor_step')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
UNION ALL SELECT 'effect', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
UNION ALL SELECT 'compensation', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
    JOIN correction_effects effect ON effect.cancellation_key=undone.cancellation_key"""
_ENTRIES_SQL = f"""
UNION ALL SELECT 'entry', {_object('entry', 'event_id', 'rowid', 'event_type', 'record_id', 'created_at')}
    FROM events entry WHERE entry.event_id IN (
        SELECT slot.entry_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT slot.undo_entry_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT effect.effect_id FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
        UNION SELECT effect.effect_id FROM op JOIN correction_cancellations undone
            ON undone.operation_key=op.operation_key JOIN correction_effects effect
            ON effect.cancellation_key=undone.cancellation_key
        UNION SELECT op.public_id FROM op WHERE op.kind='readopt'
        UNION SELECT op.anchor_event_id FROM op WHERE op.anchor_event_id IS NOT NULL)"""


def read_rows(conn, public_id: str, *, entries: bool = False) -> OperationRows | None:
    """Everything the rows hold about the operation with this public id, read in one statement; None when no row
    holds it. With ``entries``, the same statement also reads where the timeline holds each of its entries."""
    return _rows(conn, 'public_id = ?', public_id, entries=entries)


def read_rows_by_key(conn, operation_key: int, *, entries: bool = False) -> OperationRows | None:
    """Everything the rows hold about the operation with this internal key, which every operation has, as
    ``read_rows`` gives it; None when no row holds it."""
    return _rows(conn, 'operation_key = ?', operation_key, entries=entries)


def _rows(conn, where: str, value: Any, *, entries: bool = False) -> OperationRows | None:
    found = {'operation': [], 'slot': [], 'cancellation': [], 'effect': [], 'compensation': [], 'entry': []}
    for part, document in conn.execute(_ROWS_SQL.format(where=where) + (_ENTRIES_SQL if entries else ''), (value,)):
        found[part].append(json.loads(document))
    if not found['operation']:
        return None

    def owned(part: str) -> tuple[str, ...]:
        return tuple(item['effect_id'] for item in sorted(found[part], key=lambda item: item['ordinal']))

    return OperationRows(found['operation'][0], tuple(sorted(found['slot'], key=lambda slot: slot['slot_key'])),
                         found['cancellation'][0] if found['cancellation'] else None, owned('effect'),
                         owned('compensation'), {item['event_id']: item for item in found['entry']})


def read_operation(conn, public_id: str) -> StoredOperation | None:
    """The stored operation with this public id, proved, or None when no row holds it."""
    rows = read_rows(conn, public_id)
    return None if rows is None else prove(rows)


def _stored(conn, key: int) -> StoredOperation:
    return prove(_rows(conn, 'operation_key = ?', key))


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


def _proved(rows: OperationRows) -> StoredOperation:
    row, slots = rows.operation, rows.slots
    key, kind, description = row['operation_key'], row['kind'], row['description']
    _require_shape(kind, slots)
    placed = sorted((slot for slot in slots if slot['ordinal'] is not None), key=lambda slot: slot['ordinal'])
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
    complete = _complete(kept, placed, forgotten, evidence)
    cancellation = _cancellation(rows, placed)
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
        path = [{'erased': True} if part.memory_id is Absent.ERASED
                else {'id': part.memory_id, 'incarnation_id': part.incarnation_id, **part.preimage}
                for part in operation.path]
        validate_adoption_event({'path': path, **operation.attribution, 'assertion': operation.assertion},
                                subject=operation.recorded_on)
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


_RETIREMENT_FIELDS = frozenset({'superseded_by', 'invalid_at', 'closed_by', _SUCCESSION_KEY})


def _require_retired(captured) -> None:
    """A reopened replacement's state before the reopening, held without the description: its retirement fields
    alone, as its undo restored them, and a retirement."""
    if not isinstance(captured, dict) or set(captured) != _RETIREMENT_FIELDS or captured['invalid_at'] is None:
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
        captured = self._part.preimage
        return observed(captured.get('incarnation_id') if isinstance(captured, dict) else None)

    def closed(self):
        operation = self.stored.assessment.operation
        winner = operation.winner
        evidence = self.stored.route_evidence.get(self.place)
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
        return DerivedState(format_time(self.at), None, None, TERMINAL_SUCCESSION)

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
    for part in participants:
        if part.event_id is not None:
            yield part.event_id, part.known_id, ('superseded', 'canceled_correction')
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
    retiring = [part.event_id for part in operation.participants if part.event_id is not None]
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
            closing.append((rowid, _RowStep(stored, place, 'close', part.event_id, at)))
            evidence = stored.route_evidence.get(place)
            if evidence is not None and evidence.basis == 'forgotten':
                observations.append(RouteObservation(part.known_id, operation.public_id, format_time(at),
                                                     evidence.route))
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
    return steps, closing, observations


def read_history(conn):
    """The derivation's whole timeline from the stored operations, in append order.

    Each operation and undo gives its steps from its rows, at the places of its own entries; an entry one of them
    owns is that step and nothing more. Every other entry of the timeline is a step as it is stored.
    """
    correction_types = frozenset(kind.value for kind in STEP_KINDS)
    timeline, others = {}, []
    for row in conn.execute('SELECT rowid, event_id, record_id, event_type, created_at, payload FROM events'):
        timeline[row['event_id']] = (row['rowid'], row['event_type'], row['created_at'], row['record_id'])
        if row['event_type'] not in correction_types:
            others.append((row['rowid'], row['event_id'], row['payload']))
    owned = {effect for (effect,) in conn.execute('SELECT effect_id FROM correction_effects')}
    steps, corrections, observations, faults = [], {}, [], set()
    # A decision whose kind is not established gives the derivation nothing to compare, as its history never did.
    for row in conn.execute("SELECT * FROM correction_operations WHERE kind != 'unknown' ORDER BY operation_key"):
        try:
            stored = _stored(conn, row['operation_key'])
            mine, closing, routes = _operation_steps(stored, timeline)
        except CorrectionHistoryError:
            # A decision its rows do not prove is a fault under its own id; the rest of the timeline still reads.
            faults.add(row['public_id'])
            continue
        steps.extend(mine)
        observations.extend(routes)
        operation = stored.assessment.operation
        if operation.kind == 'readopt':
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
        )
    for rowid, event_id, payload in others:
        if event_id not in owned:
            steps.append((rowid, HistoryEntry(MemoryEvent.from_dict(json.loads(payload)))))
    steps.sort(key=lambda item: item[0])
    return History(corrections, tuple(step for _rowid, step in steps), observations, frozenset(faults))


__all__ = ['OperationRows', 'Position', 'RouteEvidence', 'StoredCancellation', 'StoredOperation', 'Timeline',
           'erase_instances', 'prove', 'prove_timeline', 'read_history', 'read_operation', 'read_rows',
           'read_rows_by_key',
           'stored_time', 'write_cancellation', 'write_operation', 'write_undo']
