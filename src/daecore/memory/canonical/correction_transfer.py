"""Carry a decision and its evidence across stores without exporting local database keys."""
from __future__ import annotations

import json
import secrets
from bisect import bisect_right
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from daecore.memory.records.correction_history.derivation import compare, derive
from daecore.memory.records.correction_history.occurrences import CorrectionHistoryError

from .correction_references import index_names
from .correction_row_data import read_rows_by_key
from .correction_rows import prove, prove_timeline, read_history
from .correction_schema import CORRECTION_INDEXES, CORRECTION_TABLES
from .store_schema import DURABLE_REFERENCE_INDEX_DDL, REFERENCE_INDEXES

_OPERATION = ('public_id', 'kind', 'description', 'inventory', 'decision_at', 'reason', 'attribution',
              'disposition', 'anchor_event_id', 'incoming_before', 'assertion', 'carried_date')
_SLOT = ('slot_key', 'role', 'ordinal', 'identity_state', 'memory_id', 'instance_state', 'incarnation_id',
         'preimage', 'entry_id', 'undo_entry_id', 'route_evidence')
_UNDO = ('commitment', 'decided_at', 'retained_winner_digest', 'reason', 'attribution')
_STRUCTURED = frozenset({'attribution', 'incoming_before', 'assertion', 'preimage', 'route_evidence'})
_FIELDS = {'operation', 'participants', 'effects', 'undo', 'compensating'}


def _columns(value, names):
    return {name: json.loads(value[name]) if name in _STRUCTURED and value[name] is not None else value[name]
            for name in names}


def _require_fields(value, names):
    if not isinstance(value, dict) or value.keys() != set(names):
        raise CorrectionHistoryError('a transferred correction has missing or unexpected fields')


def _position(value):
    if value is None:
        return
    if (not isinstance(value, list) or len(value) != 2 or type(value[1]) is not int or value[1] < 0
            or value[0] is not None and not isinstance(value[0], str) or value == [None, 0]):
        raise CorrectionHistoryError('the position of a transferred decision is invalid')


@dataclass(frozen=True)
class TransferredCorrection:
    data: dict

    @classmethod
    def from_dict(cls, data):
        _require_fields(data, _FIELDS)
        _require_fields(data['operation'], (*_OPERATION, 'position'))
        _position(data['operation']['position'])
        if not isinstance(data['participants'], list) or not data['participants']:
            raise CorrectionHistoryError('a transferred decision must keep a participant')
        for slot in data['participants']:
            _require_fields(slot, _SLOT)
        if all(slot['memory_id'] is None for slot in data['participants']):
            raise CorrectionHistoryError('a transferred decision has no surviving participant')
        if data['undo'] is not None:
            _require_fields(data['undo'], (*_UNDO, 'position'))
            _position(data['undo']['position'])
            if data['undo']['position'] is None:
                raise CorrectionHistoryError('an undo requires a known position')
        for field in ('effects', 'compensating'):
            items = data[field]
            if not isinstance(items, list) or any(not isinstance(item, str) for item in items) or len(items) != len(set(items)):
                raise CorrectionHistoryError('a correction must hold each of its effects exactly once')
        if data['undo'] is None and data['compensating']:
            raise CorrectionHistoryError('a compensating effect must belong to an undo')
        return cls(data)

    def to_dict(self):
        return self.data

    def survives(self, withheld):
        slots = self.data['participants']
        if self.data['operation']['kind'] == 'readopt':
            return any(s['ordinal'] == 0 and s['memory_id'] is not None and s['memory_id'] not in withheld for s in slots)
        return any(s['memory_id'] is not None and s['memory_id'] not in withheld for s in slots)


def _positions(conn, retained):
    """Map every established position into the gaps between the events this stream keeps.

    Several positions may lose their anchoring event to the same gap. Give them consecutive steps there in
    their original order. A position on a retained event stays on it, with step zero.
    """
    indices = [rowid for rowid, _identity in retained]
    result = {}
    previous, step = None, 0
    for rowid, offset in conn.execute(
            'SELECT anchor_rowid, anchor_step FROM correction_operations WHERE anchor_rowid IS NOT NULL'
            ' UNION SELECT anchor_rowid, anchor_step FROM correction_cancellations ORDER BY 1,2'):
        before = bisect_right(indices, rowid) - 1
        anchor = retained[before][1] if before >= 0 else None
        if anchor != previous:
            previous, step = anchor, 0
        if before >= 0 and indices[before] == rowid and offset == 0:
            step = 0
        else:
            step += 1
        result[rowid, offset] = [anchor, step]
    return result


def correction_members(conn, retained):
    positions = _positions(conn, retained)

    def decision(row, fields):
        return {**_columns(row, fields), 'position': positions.get((row['anchor_rowid'], row['anchor_step']))}

    for (key,) in conn.execute('SELECT operation_key FROM correction_operations ORDER BY operation_key'):
        rows = read_rows_by_key(conn, key, entries=True)
        if rows.operation['kind'] != 'abandon':
            prove_timeline(prove(rows), rows.timeline())
        yield TransferredCorrection.from_dict({
            'operation': decision(rows.operation, _OPERATION), 'participants': [_columns(slot, _SLOT) for slot in rows.slots],
            'effects': list(rows.effects), 'undo': decision(rows.cancellation, _UNDO) if rows.cancellation else None,
            'compensating': list(rows.compensating),
        })


def _local_position(conn, position):
    if position is None:
        return None, None
    anchor, step = position
    if anchor is None:
        return 0, step
    entry = conn.execute('SELECT rowid FROM events WHERE event_id=?', (anchor,)).fetchone()
    if entry is None:
        raise CorrectionHistoryError('the position of a transferred decision names a missing entry')
    return entry[0], step


def _insert(conn, table, columns, data, **local):
    fields = (*columns, *local)
    values = [json.dumps(data[name], sort_keys=True) if name in _STRUCTURED and data[name] is not None
              else data[name] for name in columns]
    return conn.execute(f'INSERT INTO {table}({",".join(fields)}) VALUES ({",".join("?" for _ in fields)})',
                        (*values, *local.values())).lastrowid


def admit_correction(conn, member: TransferredCorrection):
    """Bind all transferred slots, effects and positions in one transaction and return the local operation key."""
    data = member.data
    decision = data['operation']
    anchor, step = _local_position(conn, decision['position'])
    named = decision['public_id'] if decision['kind'] == 'readopt' else decision['anchor_event_id']
    if named is not None:
        entry = conn.execute('SELECT rowid FROM events WHERE event_id=?', (named,)).fetchone()
        if entry is not None and (anchor, step) != (entry[0], 0):
            raise CorrectionHistoryError('a transferred decision is out of order with its own entry')
    key = _insert(conn, 'correction_operations', _OPERATION, decision, anchor_rowid=anchor, anchor_step=step)
    for slot in data['participants']:
        _insert(conn, 'correction_participants', _SLOT, slot, operation_key=key)
    conn.executemany('INSERT INTO correction_effects(effect_id, operation_key, ordinal) VALUES (?,?,?)',
                     ((entry, key, order) for order, entry in enumerate(data['effects'])))
    undo = data['undo']
    if undo is not None:
        anchor, step = _local_position(conn, undo['position'])
        undone = _insert(conn, 'correction_cancellations', _UNDO, undo, operation_key=key,
                         anchor_rowid=anchor, anchor_step=step)
        conn.executemany('INSERT INTO correction_effects(effect_id, cancellation_key, ordinal) VALUES (?,?,?)',
                         ((entry, undone, order) for order, entry in enumerate(data['compensating'])))
    rows = read_rows_by_key(conn, key, entries=True)
    if decision['kind'] != 'abandon':
        prove_timeline(prove(rows), rows.timeline())
    index_names(conn, key)
    return key


@contextmanager
def correction_proof(directory, timeline):
    """An encrypted, disposable store for the proof; no member bodies accumulate in the stream reader."""
    from daecore.storage.database import open_encrypted_db

    with TemporaryDirectory(prefix='correction-proof-', dir=directory) as private:
        with closing(open_encrypted_db(Path(private) / 'proof.enc', secrets.token_bytes(32))) as conn:
            conn.execute('PRAGMA temp_store=MEMORY')
            conn.execute('PRAGMA foreign_keys=ON')
            conn.execute('CREATE TABLE events(rowid INTEGER PRIMARY KEY, event_id TEXT UNIQUE, record_id TEXT,'
                         ' event_type TEXT, created_at TEXT)')
            conn.executemany('INSERT INTO events(event_id,rowid,record_id,event_type,created_at) VALUES (?,?,?,?,?)',
                             ((identity, *entry) for identity, entry in timeline.items()))
            for statement in (DURABLE_REFERENCE_INDEX_DDL, *REFERENCE_INDEXES, *CORRECTION_TABLES.values(), *CORRECTION_INDEXES):
                conn.execute(statement)
            yield conn


def verify_corrections(conn, timeline, records):
    """Prove each connected history and the retirement state of all transferred memories."""
    if conn is None:
        if any(record.invalid_at is not None or record.closed_by is not None for record in records.values()):
            raise CorrectionHistoryError('a transferred retirement has no correction history')
        if any(kind in ('superseded', 'canceled_correction', 'correction_reverted', 'readopted', 'correction_participant')
               for _, _, kind, _ in timeline.values()):
            raise CorrectionHistoryError('a correction entry has no transferred decision')
        return
    checked = set()
    for (identity,) in conn.execute('SELECT DISTINCT memory_id FROM correction_participants WHERE memory_id IS NOT NULL'):
        if identity in checked:
            continue
        result = derive(read_history(conn, (identity,)))
        subjects = result.expected.keys() | {identity}
        if compare(result, {key: records[key] for key in subjects if key in records}).conflicts:
            raise CorrectionHistoryError('the transferred retirement state disagrees with its correction history')
        checked.update(result.expected)
    if any(record.invalid_at is not None and record.id not in checked for record in records.values()):
        raise CorrectionHistoryError('a transferred retirement has no correction history')
    stray = conn.execute("SELECT event_id FROM events WHERE event_type IN"
                         " ('superseded','canceled_correction','correction_reverted','readopted','correction_participant')"
                         ' EXCEPT SELECT entry_id FROM correction_participants'
                         ' EXCEPT SELECT undo_entry_id FROM correction_participants'
                         " EXCEPT SELECT public_id FROM correction_operations WHERE kind='readopt' LIMIT 1").fetchone()
    if stray:
        raise CorrectionHistoryError('a correction entry has no transferred decision')


__all__ = ['TransferredCorrection', 'admit_correction', 'correction_members', 'correction_proof', 'verify_corrections']
