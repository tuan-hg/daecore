"""Correction tables beside a copy of a store's timeline, filled from its history as a conversion would fill them."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import timedelta

from daecore.memory.canonical.correction_row_data import RouteEvidence
from daecore.memory.canonical.correction_rows import (
    Position,
    write_cancellation,
    write_operation,
)
from daecore.memory.canonical.correction_schema import CORRECTION_INDEXES, CORRECTION_TABLES
from daecore.memory.canonical.store_schema import DURABLE_REFERENCE_INDEX_DDL, REFERENCE_INDEXES
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import WinnerDisposition
from daecore.memory.records.correction_history.operations import Absent, Operation, Participant
from tests._helpers.earlier_correction_erasure import erasure_succession
from tests._helpers.event_correction_operation import CorrectionHistory

_HISTORY_TYPES = ('superseded', 'canceled_correction', 'correction_reverted')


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


def forgotten_history(shape):
    """Earlier writer output after undo and erasure, including the sealed decision with the same identities."""
    from pathlib import Path

    from daecore.memory.records.cancellation import Cancellation
    from tests._helpers.historical_memory_event import HistoricalEvent

    name = dict(zip(UNDONE_SHAPES, ('reused', 'reopened', 'reopened-partial'), strict=True))[shape]
    document = json.loads((Path(__file__).parents[1] / 'fixtures' / 'forgotten_corrections' / f'{name}.json').read_bytes())
    events = [HistoricalEvent.from_dict(payload) for _position, payload in document['events']]
    conn = timeline(tables(), ())
    conn.executemany('INSERT INTO events VALUES (?,?,?,?,?,?)', [
        (position, event.event_id, event.record_id, event.event_type.value, payload['created_at'], json.dumps(payload))
        for (position, payload), event in zip(document['events'], events, strict=True)])
    _write_converted_operations(conn, events)
    return Cancellation.from_dict(document['decision']), events, conn


def converted_entries(events):
    conn = timeline(tables(), events)
    _write_converted_operations(conn, events)
    return conn


def seed_converted_history(store, records, events):
    """Store a fixture with the operation evidence its older entries established."""
    seed_converted_database(store.database, records, events)


def seed_converted_database(database, records, events):
    from daecore.memory.canonical.query_projection import refresh_retirement_activity
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.historical_memory_event import HistoricalEvent

    stored = [MemoryEvent(event_id=event.event_id, record_id=event.record_id, event_type=event.event_type,
                          created_at=event.created_at) if isinstance(event, HistoricalEvent) else event
              for event in events]
    if all(record.is_current for record in records) and not any(event.event_type.value in _HISTORY_TYPES for event in events):
        database.commit_record_events(records, stored)
        return
    conn = database._connection()
    with conn:
        write_historical_rows(conn, records, stored)
        _write_converted_operations(conn, events)
        # These read fixtures include deliberately incomplete history. Only bind a closing the
        # supplied record itself identifies. The offline converter proves its inputs independently.
        conn.executemany('UPDATE records SET closing_operation_key=(SELECT operation_key FROM correction_operations '
                         'WHERE public_id=records.closed_by AND decision_at=records.invalid_at) WHERE id=?',
                         [(record.id,) for record in records if record.closed_by is not None])
        refresh_retirement_activity(conn, [row[0] for row in conn.execute('SELECT operation_key FROM correction_operations')])


def write_historical_rows(conn, records, entries):
    """Stage old-format fixture state and timeline projections in the caller's transaction."""
    from daecore.memory.canonical.query_projection import write_event_activity, write_record_query
    from daecore.memory.canonical.store_schema import RECORD_COLUMNS
    from tests._helpers.memory_state import (
        RAW_EVENT_INSERT_SQL,
        raw_event_values,
        raw_record_values,
    )

    # A historical fixture supplies both the original timeline and its converted decisions.
    # Preserve earlier events when adding a notice to an already populated fixture.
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


def _write_converted_operations(conn, events):
    rowids = {row[0]: row[1] for row in conn.execute('SELECT event_id, rowid FROM events')}
    groups, effects, compensating = {}, {}, {}
    for event in events:
        correction = (event.metadata or {}).get('correction_id')
        decision_fields = {'winner_id', 'merge', 'mode', 'operation'}
        if event.event_type is MemoryEventType.SUPERSEDED and (
                correction is None or decision_fields.isdisjoint(event.metadata)):
            # A notice can prove an outright retirement independently of whether it kept a public identifier.
            route = erasure_succession(event.metadata)
            outright = 'winner_id' in event.metadata and event.metadata['winner_id'] is None
            notice = Operation(
                public_id=correction, kind='retire' if outright else 'unknown', at=event.created_at,
                reason=event.reason, attribution={},
                assertion=None, recorded_on=event.record_id,
                participants=(Participant('target', event.record_id, Absent.UNKNOWN, None, event.event_id),),
                disposition=WinnerDisposition.NONE if outright else Absent.UNKNOWN, ownership=None,
                forgotten_targets=0, incoming_before=None)
            write_operation(conn, notice, description='unknown' if outright else 'kept', position=Position(rowids[event.event_id]),
                            route_evidence={0: RouteEvidence('historical', route)} if route is not None else {})
        elif event.event_type.value in _HISTORY_TYPES:
            groups.setdefault(correction, []).append(event)
        elif isinstance(correction, str):
            written = compensating if event.metadata.get('operation') == 'revert' else effects
            written.setdefault(correction, []).append(event.event_id)
    for correction, group in groups.items():
        assessment = CorrectionHistory(correction, group).assessment()
        operation = assessment.operation
        undo = [event for event in group if event.event_type is MemoryEventType.CORRECTION_REVERTED]
        restored = next((event.metadata['state_after'] for event in undo if event.metadata.get('role') == 'winner'),
                        None)
        if assessment.description != 'kept' and operation.disposition is WinnerDisposition.REOPENED_RETIRED and restored:
            operation = replace(operation, participants=tuple(
                replace(part, preimage=restored) if part.role == 'winner' else part for part in operation.participants))
        notices = [event for event in group if event.event_type is not MemoryEventType.CORRECTION_REVERTED]
        if notices and assessment.description != 'kept':
            (reason, at), = {(event.reason, event.created_at) for event in notices}
            operation = replace(operation, reason=reason, at=at)
        recorded = {event.event_id: erasure_succession(event.metadata) for event in group}
        key = write_operation(
            conn, operation, description='kept' if assessment.description == 'kept' else assessment.description.value,
            position=Position(min(rowids[event.event_id] for event in notices)) if notices else None,
            route_evidence={place: RouteEvidence('forgotten', recorded[part.event_id])
                            for place, part in enumerate(operation.participants)
                            if part.role == 'target' and recorded.get(part.event_id) is not None},
            effects=() if operation.ownership is not None else effects.get(correction, ()))
        if undo:
            reason, = {entry.reason for entry in undo}
            write_cancellation(conn, key, commitment=undo[0].metadata.get('cancellation_commitment'), reason=reason,
                               decided_at=undo[0].created_at, attribution={},
                               position=Position(rowids[undo[0].event_id]),
                               undo_entries={next(place for place, part in enumerate(operation.participants)
                                                  if part.known_id == event.record_id): event.event_id
                                             for event in undo},
                               compensating_ids=tuple(compensating.get(correction, ())))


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
