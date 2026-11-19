"""Stored decisions in shapes today's writers never produce, admitted the way a transfer admits them.

A store converted from an earlier layout holds decisions known only by their outcome: no description, no captured
states, sometimes no public id. A test of how such a decision reads builds it here as a transferred correction and
passes it through the admission and proof every received decision passes.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

from daecore.memory.canonical.correction_row_data import RouteEvidence
from daecore.memory.canonical.correction_rows import Position, store_carried_dates
from daecore.memory.canonical.correction_schema import CORRECTION_INDEXES, CORRECTION_TABLES
from daecore.memory.canonical.correction_transfer import TransferredCorrection, admit_correction
from daecore.memory.canonical.store_schema import DURABLE_REFERENCE_INDEX_DDL, REFERENCE_INDEXES
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import WinnerDisposition
from daecore.memory.records.correction_history.operations import (
    UNKNOWN,
    Absent,
    Operation,
    Participant,
)
from daecore.memory.records.schema import MemoryEvent
from daecore.time_utils import format_time


def stored_decision(database, identity):
    """The named decision as the store publishes it, with its held slots and effects."""
    (decision,) = [member.data for kind, member in database.iter_transfer_snapshot()
                   if kind == 'correction' and member.data['operation']['public_id'] == identity]
    return decision


def _stated(value: Any) -> tuple[str, str | None]:
    return (value.value, None) if isinstance(value, Absent) else ('known', value)


def _transferred_position(conn, position: Position | None) -> list | None:
    if position is None:
        return None
    if position.rowid == 0:
        return [None, position.step]
    entry = conn.execute('SELECT event_id FROM events WHERE rowid=?', (position.rowid,)).fetchone()
    if entry is None:
        raise ValueError('a stored decision takes its place from a timeline entry')
    return [entry[0], position.step]


def admit_operation(conn, operation: Operation, *, description: Literal['kept', 'erased', 'unknown'],
                    position: Position | None, route_evidence: Mapping[int, RouteEvidence] | None = None,
                    effects: Sequence[str] = ()) -> int:
    """Store ``operation`` as a transfer would deliver it; returns its key.

    ``route_evidence`` maps a target's place among the participants to the route recorded for its period.
    ``effects`` are the entries a decision without an ownership record holds, in append order. A target counted in
    ``forgotten_targets`` without a place becomes a slot with no identity and no place.
    """
    evidence = dict(route_evidence or {})
    slots = []
    for place, part in enumerate(operation.participants):
        identity, memory_id = _stated(part.memory_id)
        instance, incarnation_id = _stated(part.incarnation_id)
        slots.append({
            'slot_key': place, 'role': part.role, 'ordinal': place, 'identity_state': identity, 'memory_id': memory_id,
            'instance_state': instance, 'incarnation_id': incarnation_id, 'preimage': part.preimage,
            'entry_id': part.event_id, 'undo_entry_id': None,
            'route_evidence': evidence[place].to_dict() if place in evidence else None})
    placed = sum(1 for part in operation.targets if part.memory_id is Absent.ERASED)
    unplaced = operation.forgotten_targets - placed if operation.forgotten_targets is not None else 0
    slots.extend({
        'slot_key': len(slots) + offset, 'role': 'target', 'ordinal': None, 'identity_state': 'erased',
        'memory_id': None, 'instance_state': 'erased', 'incarnation_id': None, 'preimage': None, 'entry_id': None,
        'undo_entry_id': None, 'route_evidence': None} for offset in range(unplaced))
    owned = operation.ownership
    key = admit_correction(conn, TransferredCorrection.from_dict({
        'operation': {
            'public_id': operation.public_id, 'kind': operation.kind, 'description': description,
            'inventory': 'known' if operation.forgotten_targets is not None else 'unknown',
            'decision_at': format_time(operation.at) if operation.at is not None else None,
            'reason': operation.reason, 'attribution': dict(operation.attribution),
            'disposition': operation.disposition.value,
            'anchor_event_id': owned.anchor_event_id if owned is not None else None,
            'incoming_before': (operation.incoming_before
                                if description == 'kept' and operation.kind != 'readopt' else None),
            'assertion': operation.assertion, 'carried_date': None,
            'position': _transferred_position(conn, position)},
        'participants': slots,
        'effects': list(owned.owned_event_ids if owned is not None else effects),
        'undo': None, 'compensating': []}))
    if operation.public_id is not None and operation.kind in ('replace', 'merge'):
        store_carried_dates(conn, [(None, key, None)])
    return key


def _entry_id() -> str:
    return MemoryEvent(record_id='mem_' + '0' * 64, event_type=MemoryEventType.SUPERSEDED).event_id


@dataclass(frozen=True)
class OldRetirement:
    """One memory's retirement as a store converted from an earlier layout holds it: the memory's timeline entry
    and a decision known only by what that entry established.

    With a ``correction_id`` and a replacement or None, the entries sharing that id form one decision that kept
    neither its description nor its participants' states. Without a ``correction_id``, None records an outright
    retirement; a replacement left unknown records only that the memory was retired.
    """

    record_id: str
    created_at: datetime
    winner_id: Any = UNKNOWN
    correction_id: str | None = None
    created: bool = False
    reason: str | None = None
    event_id: str = field(default_factory=_entry_id)
    event_type = MemoryEventType.SUPERSEDED

    def __post_init__(self) -> None:
        if self.correction_id is None and isinstance(self.winner_id, str):
            raise ValueError('a retirement that names its replacement names its decision')

    def entry(self) -> MemoryEvent:
        return MemoryEvent(event_id=self.event_id, record_id=self.record_id, event_type=MemoryEventType.SUPERSEDED,
                           created_at=self.created_at)


def _target(retirement: OldRetirement) -> Participant:
    return Participant('target', retirement.record_id, UNKNOWN, None, retirement.event_id)


def _operation(**facts) -> Operation:
    return Operation(attribution={}, assertion=None, ownership=None, incoming_before=None, **facts)


def admit_old_retirements(conn, retirements: Sequence[OldRetirement]) -> list[int]:
    """Store the decisions these entries establish, each at its entry's place; returns their keys."""
    rowids = dict(conn.execute('SELECT event_id, rowid FROM events'))
    keys, decisions = [], {}
    for retirement in retirements:
        at = Position(rowids[retirement.event_id])
        if retirement.winner_id is UNKNOWN:
            keys.append(admit_operation(conn, _operation(
                public_id=retirement.correction_id, kind='unknown', at=retirement.created_at,
                reason=retirement.reason, recorded_on=retirement.record_id, participants=(_target(retirement),),
                disposition=UNKNOWN, forgotten_targets=0), description='kept', position=at))
        elif retirement.correction_id is None:
            keys.append(admit_operation(conn, _operation(
                public_id=None, kind='retire', at=retirement.created_at, reason=retirement.reason,
                recorded_on=retirement.record_id, participants=(_target(retirement),),
                disposition=WinnerDisposition.NONE, forgotten_targets=0), description='unknown', position=at))
        else:
            decisions.setdefault(retirement.correction_id, []).append(retirement)
    for correction_id, group in decisions.items():
        (winner_id, created, reason, at), = {(item.winner_id, item.created, item.reason, item.created_at)
                                             for item in group}
        winner = () if winner_id is None else (Participant('winner', winner_id, UNKNOWN, None, None),)
        disposition = (WinnerDisposition.NONE if winner_id is None else WinnerDisposition.CREATED if created
                       else WinnerDisposition.REUSED_CURRENT)
        keys.append(admit_operation(conn, _operation(
            public_id=correction_id, kind='retire' if winner_id is None else 'replace', at=at, reason=reason,
            recorded_on=None, participants=(*map(_target, group), *winner), disposition=disposition,
            forgotten_targets=None), description='unknown',
            position=Position(min(rowids[item.event_id] for item in group))))
    return keys


def tables() -> sqlite3.Connection:
    """An empty database holding only the correction tables."""
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    for ddl in (DURABLE_REFERENCE_INDEX_DDL, *REFERENCE_INDEXES, *CORRECTION_TABLES.values(), *CORRECTION_INDEXES):
        conn.execute(ddl)
    return conn


def timeline(conn, entries):
    """``conn`` with a timeline of entries, ``entries`` appended to it in order."""
    conn.execute('CREATE TABLE IF NOT EXISTS events (rowid INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE,'
                 ' record_id TEXT, event_type TEXT, created_at TEXT, payload TEXT)')
    conn.executemany('INSERT INTO events(event_id, record_id, event_type, created_at, payload) VALUES (?,?,?,?,?)',
                     [(entry.event_id, entry.record_id, entry.event_type.value, entry.to_dict()['created_at'],
                       json.dumps(entry.to_dict())) for entry in entries])
    return conn


def copied_history(store):
    """Copy the native decisions and timeline, including gaps in append positions, for destructive row tests."""
    source = store.database._connection()
    conn = timeline(tables(), ())
    for name, columns in [('events', 'rowid,event_id,record_id,event_type,created_at,payload'),
                          *((table, '*') for table in CORRECTION_TABLES)]:
        rows = source.execute(f'SELECT {columns} FROM {name}').fetchall()
        if rows:
            conn.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(rows[0]))})", rows)
    return store.list_events(), conn


def write_rows(conn, records, entries):
    """Write record and timeline rows as given, with their query projections, in the caller's transaction.

    A fixture that states a record's retirement directly supplies the decision for it separately. Earlier
    entries stay when a later call adds to an already populated store.
    """
    from daecore.memory.canonical.query_projection import write_event_activity, write_record_query
    from daecore.memory.canonical.store_schema import RECORD_COLUMNS
    from tests._helpers.memory_state import (
        RAW_EVENT_INSERT_SQL,
        raw_event_values,
        raw_record_values,
    )

    columns = ','.join(RECORD_COLUMNS)
    updates = ','.join(f'{name}=excluded.{name}' for name in RECORD_COLUMNS if name != 'id')
    insert = (f'INSERT INTO records ({columns}) VALUES ({",".join("?" for _ in RECORD_COLUMNS)}) '
              f'ON CONFLICT(id) DO UPDATE SET {updates} RETURNING rowid')
    for record in records:
        rowid, = conn.execute(insert, raw_record_values(record)).fetchone()
        write_record_query(conn, rowid, record.id, record.to_dict())
    for entry in entries:
        rowid, = conn.execute(RAW_EVENT_INSERT_SQL, raw_event_values(entry)).fetchone()
        write_event_activity(conn, rowid, entry.to_dict())


def seed_history(database, records, events=()) -> None:
    """Store test records and their timeline. Each ``OldRetirement`` among ``events`` becomes its memory's
    timeline entry and the decision a converted store holds for it."""
    from daecore.memory.canonical.query_projection import refresh_retirement_activity

    retirements = [event for event in events if isinstance(event, OldRetirement)]
    entries = [event.entry() if isinstance(event, OldRetirement) else event for event in events]
    if not retirements and all(record.is_current for record in records):
        database.commit_record_events(records, entries)
        return
    conn = database._connection()
    with conn:
        write_rows(conn, records, entries)
        keys = admit_old_retirements(conn, retirements)
        # These fixtures include deliberately incomplete history, so bind only the closing a record itself names.
        conn.executemany('UPDATE records SET closing_operation_key=(SELECT operation_key FROM correction_operations '
                         'WHERE public_id=records.closed_by AND decision_at=records.invalid_at) WHERE id=?',
                         [(record.id,) for record in records if record.closed_by is not None])
        refresh_retirement_activity(conn, keys)


UNDONE_SHAPES = ('reused', 'reopened', 'reopened, a target kept')


def undone_then_described_memory_forgotten(store, shape, *, now):
    """A correction citing evidence, undone, whose target holding the entry that describes it was then forgotten.

    ``reused``: it replaced one memory with a current one, so only its undo's entry on the replacement is left.
    ``reopened``: the replacement had been retired outright, so choosing it reopened it; again only that undo entry
    is left. ``reopened, a target kept``: it merged two memories into the reopened one, and the second keeps its
    entries. Returns the correction's id and its replacement.
    """
    from daecore.memory.correction import merge_records, revert_correction, supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.memory_revisions import reviewed_revisions

    evidence = store.remember('Ports are assigned by the network team.', now=now).record
    winner = store.remember('Use port 3010.', now=now).record
    targets = [store.remember(f'Use port 300{number}.', now=now).record
               for number in range(2 if shape == 'reopened, a target kept' else 1)]
    if shape != 'reused':
        supersede_record(store, winner.id, CorrectionRequest(
            reason='No longer used.', now=now, expected_revisions=reviewed_revisions(store, winner.id)))
    ids = [target.id for target in targets]
    request = CorrectionRequest(reason='One port for all.', now=now + timedelta(seconds=1),
                                citations=(CitationInput(evidence.id),),
                                expected_revisions=reviewed_revisions(store, ids, winner=store.get(winner.id)))
    replacement = Replacement(store.get(winner.id))
    done = (merge_records(store, ids, request, replacement=replacement) if len(ids) > 1
            else supersede_record(store, ids[0], request, replacement=replacement))
    revert_correction(store, done['correction_id'], now=now + timedelta(seconds=2))
    described_on = store.database.correction_history(done['correction_id']).assessment().operation.recorded_on
    forget(store, next(target for target in targets if target.id == described_on), now + timedelta(seconds=3))
    return done['correction_id'], winner


def forget(store, memory, at) -> None:
    """Forget ``memory`` through the scheduled forget path, carried out once its delay has passed."""
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )

    config = store.authority_config
    schedule_forget(config, plan_forget(config, reference=memory.id, now=at), now=at)
    assert execute_due_forgets(config, now=at + FORGET_DELAY + timedelta(seconds=1), store=store)
