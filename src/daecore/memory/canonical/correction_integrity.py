"""Observe derived retirement fields and repair them only from an unambiguous retained history."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass

from daecore.memory.records.coordinates import Origin
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.derivation import (
    DerivedState,
    compare,
    derive,
    needs_closing_witness,
)
from daecore.memory.records.correction_history.operations import UNKNOWN
from daecore.memory.records.schema import MemoryRecord

from . import correction_rows
from .correction_references import reference_rows
from .correction_row_data import all_operations

_REPAIR_COUNT = 'retirement_repairs'


@dataclass(frozen=True)
class RetirementCheck:
    conflicts: set[str | int]
    drift: dict[str, tuple[DerivedState, int | None]]
    fields_changed: set[str]

    def require_consistent(self):
        if self.conflicts:
            identities = ', '.join(sorted(map(str, self.conflicts)))
            raise CorrectionHistoryError(f'The retained correction history conflicts at {identities}.')
        if self.drift:
            identities = ', '.join(sorted(self.drift))
            raise CorrectionHistoryError(f'The stored retirement fields disagree with their decisions at {identities}.')


def _retained_evidence(conn, selected):
    instances = {}
    history = correction_rows.read_history(conn, selected, retained_instances=instances)
    return derive(history), instances


def check_retirements(conn, memory_ids=None, *, records=None):
    """Check only decisions that name the selection, or the entire history if no selection was given."""
    selected = None if memory_ids is None else set(memory_ids)
    return _compare_stored(conn, selected, _retained_evidence(conn, selected), records=records)


def inspect_corrections(conn, records):
    """Use one read of each decision for retirement proof, date drift and the reference index."""
    dates = correction_rows.DateAudit()
    references = set()
    instances = {}

    def decisions():
        for rows in all_operations(conn, entries=True):
            dates.observe(rows)
            key = str(rows.operation['operation_key'])
            references.update(('operation', key, *reference) for reference in reference_rows(rows))
            yield rows

    history = correction_rows.history_from_rows(decisions(), retained_instances=instances)
    retirement = _compare_stored(conn, None, (derive(history), instances), records=records)
    return retirement, dates.drift(), references


def _check_witness(row, derived, instances, conflicts):
    identity, _, public, retired_at, incarnation, origin = row[:6]
    if instances.get(identity) and instances[identity] != {incarnation}:
        conflicts.add(identity)
    if identity not in derived.expected and needs_closing_witness(
            owned=origin == Origin.AUTHORED, retired_at=retired_at, closed_by=public):
        conflicts.add(identity)


def _stored_records(conn, ids, evidence, records, conflicts):
    derived, instances = evidence
    where = '' if ids is None else ' WHERE id IN (SELECT value FROM json_each(?))'
    args = () if ids is None else (json.dumps(sorted(ids)),)
    keys = {}
    observed = {} if records is None else records
    columns = 'id, closing_operation_key, closed_by, invalid_at, incarnation_id, origin'
    if records is None:
        columns += ', document'
    for row in conn.execute(f'SELECT {columns} FROM records' + where, args):
        keys[row[0]] = row[1]
        _check_witness(row, derived, instances, conflicts)
        if records is None:
            _observe_record(row, derived, observed, conflicts)
    conflicts.update(instances.keys() - keys.keys())
    return keys, observed


def _observe_record(row, derived, observed, conflicts):
    identity, closing, public = row[:3]
    if identity in derived.expected or public is not None or closing is not None:
        try:
            observed[identity] = MemoryRecord.from_dict(json.loads(row[6]))
        except (TypeError, ValueError, KeyError):
            conflicts.add(identity)


def _closing_keys(conn, derived):
    public_keys = {state.state.period[0] for state in derived.expected.values() if isinstance(state.state.period[0], str)}
    return dict(conn.execute('SELECT public_id,operation_key FROM correction_operations'
                                     ' WHERE public_id IN (SELECT value FROM json_each(?))',
                                     (json.dumps(sorted(public_keys)),))) if public_keys else {}


def _can_repair(expected, record, closing, key):
    if record is None:
        return False
    if closing is not None and key is None:
        return False
    return expected.instance is UNKNOWN or expected.agrees_with_instance(record.incarnation_id)


def _compare_stored(conn, ids, evidence, *, records=None):
    derived, _ = evidence
    conflicts = set(derived.faults)
    conflicts.update(correction_rows.unowned_entry_memories(conn, ids))
    keys, observed = _stored_records(conn, ids, evidence, records, conflicts)
    differences = compare(derived, observed)
    closing_keys = _closing_keys(conn, derived)
    repairs = {}
    unexpected = keys.keys() - derived.expected.keys()
    conflicts.update(unexpected & differences)
    conflicts.update(identity for identity in unexpected if keys[identity] is not None)
    for identity, expected in derived.expected.items():
        closing = expected.state.period[0]
        key = closing_keys.get(closing) if isinstance(closing, str) else closing
        record = observed.get(identity)
        if not _can_repair(expected, record, closing, key):
            conflicts.add(identity)
        elif identity in differences and not expected.state.route_known:
            conflicts.add(identity)
        elif identity in differences or keys[identity] != key:
            repairs[identity] = (expected.state, key)
    return RetirementCheck(conflicts, repairs, repairs.keys() & differences)


@contextmanager
def verified_retirement_write(conn, identities, *, invocation=None, rebind=False):
    """Repair prior drift separately and refuse the stale edit. Recheck new writes before commit."""
    identities = set(identities)
    if not identities:
        yield
        return
    from daecore.memory.records.revisions import MemoryRevisionError, RepairedMemoryReview

    if invocation is not None:
        identities.update(invocation.reviewed_memory_ids)
    before = check_retirements(conn, identities)
    if before.conflicts:
        before.require_consistent()
    if before.drift:
        # A preceding batch in this invocation may already have staged a new replacement.
        # Discard the entire edit, then recheck the committed history under a fresh writer lock.
        conn.rollback()
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            repaired = repair_retirements(conn, identities)
        if repaired:
            raise RepairedMemoryReview(len(repaired))
        raise MemoryRevisionError('memory_changed', 'The affected memory changed. Inspect it again before retrying.')
    yield
    evidence = _retained_evidence(conn, identities)
    if rebind:
        correction_rows.bind_derived_closings(conn, evidence[0])
    _compare_stored(conn, identities, evidence).require_consistent()


def repair_retirements(conn, memory_ids):
    """Rebuild only the affected, provable fields under custody of the writer transaction."""
    if not conn.in_transaction:
        raise RuntimeError('retirement repair requires a writer transaction')
    result = check_retirements(conn, memory_ids)
    if result.conflicts:
        result.require_consistent()
    return _apply_repairs(conn, memory_ids, result)


def _apply_repairs(conn, memory_ids, result):
    from daecore.memory.canonical import _rows
    from daecore.memory.canonical._revisions import advance_record
    from daecore.memory.records import retirement

    for identity, (state, closing) in result.drift.items():
        row = conn.execute('SELECT document, state_revision FROM records WHERE id=?', (identity,)).fetchone()
        record = MemoryRecord.from_dict(json.loads(row[0]))
        if identity in result.fields_changed:
            snapshot = {'invalid_at': state.invalid_at, 'closed_by': state.closed_by,
                        'superseded_by': state.superseded_by,
                        'succession': state.succession.to_dict() if state.succession is not None else None}
            retirement.restore(record, snapshot, now=record.updated_at)
        _rows.upsert_record(conn, record, force_projection=True)
        conn.execute('UPDATE records SET closing_operation_key=? WHERE id=?', (closing, identity))
        revision, = conn.execute('SELECT state_revision FROM records WHERE id=?', (identity,)).fetchone()
        if revision == row[1]:
            # The closing operation can change while every public retirement column stays equal.
            advance_record(conn, identity)
    if result.drift:
        check_retirements(conn, memory_ids).require_consistent()
        conn.execute('INSERT INTO runtime_state(key,value) VALUES (?,?) '
                     'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+excluded.value',
                     (_REPAIR_COUNT, str(len(result.drift))))
    return tuple(sorted(result.drift))


def repair_count(conn) -> int:
    """Number of records repaired in this store, without retaining their identities or contents."""
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (_REPAIR_COUNT,)).fetchone()
    return int(row[0]) if row else 0
