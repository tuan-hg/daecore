"""Persist correction decisions and read their ordered history in the caller's transaction."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory.correction_dates import date_evaluator
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
)
from daecore.memory.records.correction_history.derivation import (
    Correction,
    History,
    derive,
)
from daecore.memory.records.correction_history.operations import (
    Operation,
)
from daecore.time_utils import format_time, parse_time

from .correction_proof import Position, StoredCancellation, StoredOperation, prove, stored_time
from .correction_references import index_names
from .correction_row_data import (
    OperationRows,
    all_operations,
    carried_dates,
    date_history,
    read_rows,
    read_rows_by_key,
)
from .correction_timeline import Timeline, operation_steps, prove_timeline


def _document(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def write_operation(conn, operation: Operation, *, position: Position) -> int:
    """Store a newly prepared correction or readoption at its first entry, then prove its rows."""
    if operation.forgotten_targets != 0:
        raise ValueError('a new operation must account for all its targets')
    ownership = operation.ownership
    cursor = conn.execute(
        'INSERT INTO correction_operations(public_id, kind, description, inventory, decision_at, reason, attribution,'
        ' disposition, anchor_event_id, incoming_before, assertion, anchor_rowid, anchor_step)'
        " VALUES (?,?,'kept','known',?,?,?,?,?,?,?,?,?)",
        (operation.public_id, operation.kind, format_time(operation.at), operation.reason,
         json.dumps(dict(operation.attribution), sort_keys=True), operation.disposition.value,
         ownership.anchor_event_id if ownership is not None else None, _document(operation.incoming_before),
         _document(operation.assertion), position.rowid, position.step),
    )
    key = cursor.lastrowid
    conn.executemany(
        'INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state, memory_id,'
        ' instance_state, incarnation_id, preimage, entry_id)'
        " VALUES (?,?,?,?,'known',?,'known',?,?,?)",
        [(key, place, part.role, place, part.memory_id, part.incarnation_id, _document(part.preimage), part.event_id)
         for place, part in enumerate(operation.participants)],
    )
    if ownership is not None:
        conn.executemany('INSERT INTO correction_effects(effect_id, operation_key, ordinal) VALUES (?,?,?)',
                         [(effect, key, ordinal) for ordinal, effect in enumerate(ownership.owned_event_ids)])
    _stored(conn, key)
    index_names(conn, key)
    if operation.kind in ('replace', 'merge'):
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
    """Canceled contributions disappear. Lost evidence freezes the last established date."""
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


class DateAudit:
    """Keep just the contribution evidence needed to follow dependencies across batches."""

    def __init__(self):
        self.standing = {}
        self.evidence = {}
        self.unreadable = set()

    def observe(self, rows: OperationRows) -> None:
        identity = rows.operation['public_id']
        if identity is None:
            return
        standing = rows.operation['kind'] in ('replace', 'merge') and rows.cancellation is None
        if standing:
            self.standing[identity] = rows.operation['carried_date']
        try:
            self.evidence[identity] = date_history(rows, recompute=standing)
        except (ValueError, KeyError, TypeError):
            self.unreadable.add(identity)

    def _lookup(self, identity):
        if identity in self.unreadable:
            raise CorrectionHistoryError('unreadable carried date evidence')
        return self.evidence.get(identity)

    def drift(self) -> set[str]:
        evaluate = date_evaluator(self._lookup)
        drift = set()
        for identity, stored in self.standing.items():
            try:
                value = evaluate(identity, stored)
            except (ValueError, KeyError, TypeError):
                drift.add(identity)
                continue
            if (format_time(value) if value is not None else None) != stored:
                drift.add(identity)
        return drift


def carried_date_drift(conn) -> set[str]:
    audit = DateAudit()
    for rows in all_operations(conn, entries=False):
        audit.observe(rows)
    return audit.drift()


def write_cancellation(conn, operation_key: int, *, commitment: str | None, decided_at,
                       attribution: Mapping[str, Any], position: Position, undo_entries: Mapping[int, str],
                       compensating_ids: tuple[str, ...] = ()) -> int:
    """Store the applied undo, its participant entries and compensating effects. Return the undo's key."""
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
    index_names(conn, operation_key)
    return key


def _pending_undo(conn, decision, appended):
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
    return stored


def _undo_entries(stored, appended):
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
    return undo, compensating


def write_undo(conn, decision, appended, *, attribution=None) -> int | None:
    """Refuse inconsistent retries and prove the stored undo before the transaction can commit."""
    stored = _pending_undo(conn, decision, appended)
    if stored is None:
        return None
    undo, compensating = _undo_entries(stored, appended)
    if appended:
        position = Position(conn.execute('SELECT rowid FROM events WHERE event_id = ?',
                                         (appended[0].event_id,)).fetchone()[0])
    else:
        position = next_history_position(conn)
    conn.execute('UPDATE correction_operations SET reason = NULL WHERE operation_key = ?', (stored.key,))
    key = write_cancellation(conn, stored.key, commitment=decision.commitment,
                             decided_at=parse_time(decision.canceled_at),
                             attribution=decision.attribution if attribution is None else attribution,
                             position=position, undo_entries=undo, compensating_ids=tuple(compensating))
    read_operation(conn, decision.correction_id)
    # Only later contributions that depended on this correction need recomputation.
    store_carried_dates(conn, carried_onward(conn, [decision.correction_id]))
    return key


def next_history_position(conn) -> Position:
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
    if (op['kind'], len(rows.slots)) != ('abandon', 1) or any((rows.cancellation, rows.effects, rows.compensating)):
        raise CorrectionHistoryError('an abandoned staging names only the replacement it closed')
    slot = rows.slots[0]
    captured = json.loads(slot['preimage']) if slot['preimage'] is not None else None
    shape = slot['role'], slot['ordinal'], slot['identity_state'], slot['instance_state']
    valid_capture = isinstance(captured, dict) and captured.keys() == {'created_at'}
    if shape != ('staged', 0, 'known', 'known') or any((slot['entry_id'], slot['undo_entry_id'], not valid_capture)):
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
    position = next_history_position(conn)
    key = conn.execute('INSERT INTO correction_operations(kind, description, inventory, attribution, disposition,'
                       " anchor_rowid, anchor_step) VALUES ('abandon','none','none','{}','none',?,?)",
                       (position.rowid, position.step)).lastrowid
    conn.execute('INSERT INTO correction_participants(operation_key, slot_key, role, ordinal, identity_state,'
                 " memory_id, instance_state, incarnation_id, preimage) VALUES (?,0,'staged',0,'known',?,'known',?,?)",
                 (key, identity, instance, json.dumps({'created_at': at})))
    index_names(conn, key)
    return key


def read_operation(conn, public_id: str) -> StoredOperation | None:
    """The stored operation with this public id, proved, or None when no row holds it."""
    rows = read_rows(conn, public_id)
    return None if rows is None else prove(rows)


def _stored(conn, key: int) -> StoredOperation:
    return prove(read_rows_by_key(conn, key))


def _history_rows(conn, memory_ids):
    """Scoped reads stay proportional to the decisions that name the selected memories."""
    if memory_ids is None:
        yield from all_operations(conn, entries=True)
        return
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


def _closing_key(conn, closing):
    if not isinstance(closing, str):
        return closing
    row = conn.execute('SELECT operation_key FROM correction_operations WHERE public_id=?', (closing,)).fetchone()
    if row is None:
        raise CorrectionHistoryError('the closing correction has no stored operation')
    return row[0]


def bind_derived_closings(conn, history, *, memory_ids=None):
    """Publish the closing keys from a single replay, rejecting any contradictory decision."""
    if history.faults:
        faults = ', '.join(sorted(map(str, history.faults)))
        raise CorrectionHistoryError(f'The retained correction history conflicts at {faults}.')
    for identity, expected in history.expected.items():
        if memory_ids is not None and identity not in memory_ids:
            continue
        closing = _closing_key(conn, expected.state.period[0])
        conn.execute('UPDATE records SET closing_operation_key=? WHERE id=? AND closing_operation_key IS NOT ?',
                     (closing, identity, closing))


def read_history(conn, memory_ids=None, *, retained_instances=None):
    """Only the selected memories' retirement states and instances are established in a scoped replay."""
    scope = None if memory_ids is None else frozenset(memory_ids)
    return history_from_rows(_history_rows(conn, scope), scope=scope, retained_instances=retained_instances)


def _remember_instances(rows, scope, retained_instances):
    for slot in rows.slots:
        identity = slot['memory_id']
        if identity is None:
            continue
        if scope is not None and identity not in scope:
            continue
        instances = retained_instances.setdefault(identity, set())
        if slot['incarnation_id'] is not None:
            instances.add(slot['incarnation_id'])


def history_from_rows(decisions, *, scope=None, retained_instances=None):
    """Replay validated decisions and report individual failures without dropping the remaining history."""
    steps, corrections, observations, faults = [], {}, [], set()
    for rows in decisions:
        if retained_instances is not None:
            _remember_instances(rows, scope, retained_instances)
        row = rows.operation
        try:
            if row['kind'] == 'abandon':
                step = _abandoned(rows)
                steps.append((step.position, step))
                continue
            stored = prove(rows)
            mine, closing, routes = operation_steps(stored, rows.timeline())
        except CorrectionHistoryError:
            # A decision its rows do not prove is a fault under its own id; the rest of the timeline still reads.
            faults.add(row['public_id'] or row['operation_key'])
            continue
        steps.extend((Position(rowid), step) for rowid, step in mine)
        observations.extend(routes)
        operation = stored.assessment.operation
        if operation.public_id is None or operation.kind in ('readopt', 'unknown'):
            continue
        corrections[operation.public_id] = Correction(
            operation, tuple(step for _rowid, step in sorted(closing, key=lambda item: item[0])))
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
                               " AND memory_id=? AND role='target'", (closing, identity)).fetchone()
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
           'next_history_position', 'read_operation', 'recomputed_dates', 'store_carried_dates', 'stored_time', 'surviving_routes',
           'unowned_entry_memories', 'write_abandonment', 'write_cancellation', 'write_operation', 'write_undo']
