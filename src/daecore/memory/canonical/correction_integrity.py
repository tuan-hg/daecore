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


def _retained_evidence(conn, selected, *, bounded):
    instances = {}
    budget = correction_rows.WriteHistoryBudget() if bounded else None
    history = correction_rows.read_history(conn, selected, budget=budget, retained_instances=instances)
    return derive(history), instances


def check_retirements(conn, memory_ids=None, *, records=None, bounded=False):
    """Observe the selected histories or, for a full health inspection, the entire store."""
    if bounded and memory_ids is None:
        raise ValueError('a write check requires the affected memory identities')
    selected = None if memory_ids is None else set(memory_ids)
    return _compare_stored(conn, selected, _retained_evidence(conn, selected, bounded=bounded),
                           records=records, bounded=bounded)


def _compare_stored(conn, selected, evidence, *, records=None, bounded=False):
    derived, instances = evidence
    conflicts = set(derived.faults)
    ids = None if selected is None else selected | instances.keys()
    unowned = correction_rows.unowned_entry_memories(conn, ids)
    if bounded:
        first = next(unowned, None)
        if first is not None:
            conflicts.add(first)
    else:
        conflicts.update(unowned)
    where = '' if ids is None else ' WHERE id IN (SELECT value FROM json_each(?))'
    args = () if ids is None else (json.dumps(sorted(ids)),)
    keys = {}
    observed = {} if records is None else records
    for row in conn.execute('SELECT id, closing_operation_key, closed_by, invalid_at, incarnation_id, origin'
                            + (',document' if records is None else '') + ' FROM records' + where, args):
        identity, closing, public, retired_at, incarnation, origin = row[:6]
        keys[identity] = closing
        if instances.get(identity) and instances[identity] != {incarnation}:
            conflicts.add(identity)
        if identity not in derived.expected and needs_closing_witness(
                owned=origin == Origin.AUTHORED, retired_at=retired_at, closed_by=public):
            conflicts.add(identity)
        if records is None and (identity in derived.expected or public is not None or closing is not None):
            try:
                observed[identity] = MemoryRecord.from_dict(json.loads(row[6]))
            except (TypeError, ValueError, KeyError):
                conflicts.add(identity)
    conflicts.update(instances.keys() - keys.keys())
    differences = compare(derived, observed).conflicts
    public_keys = {state.state.period[0] for state in derived.expected.values() if isinstance(state.state.period[0], str)}
    closing_keys = dict(conn.execute('SELECT public_id,operation_key FROM correction_operations'
                                     ' WHERE public_id IN (SELECT value FROM json_each(?))',
                                     (json.dumps(sorted(public_keys)),))) if public_keys else {}
    repairs = {}
    for identity in keys.keys() | derived.expected.keys():
        expected = derived.expected.get(identity)
        if expected is None:
            if identity in differences or keys[identity] is not None:
                conflicts.add(identity)
            continue
        closing = expected.state.period[0]
        key = closing_keys.get(closing) if isinstance(closing, str) else closing
        record = observed.get(identity)
        if (record is None or closing is not None and key is None
                or expected.instance is not UNKNOWN and not expected.agrees_with_instance(record.incarnation_id)):
            conflicts.add(identity)
        elif identity in differences or keys[identity] != key:
            if not expected.state.route_known and identity in differences:
                conflicts.add(identity)
            else:
                repairs[identity] = (expected.state, key)
    return RetirementCheck(conflicts, repairs, repairs.keys() & differences)


@contextmanager
def verified_retirement_write(conn, identities, *, invocation=None, rebind=False):
    """Check the connected decisions on both sides of one change, before it can commit or seal an undo."""
    identities = set(identities)
    if not identities:
        yield
        return
    from daecore.memory.records.revisions import MemoryRevisionError, RepairedMemoryReview

    if invocation is not None:
        identities.update(invocation.reviewed_memory_ids)
    before = check_retirements(conn, identities, bounded=True)
    if before.conflicts:
        before.require_consistent()
    if before.drift.keys() & identities:
        # A preceding batch in this invocation may already have staged a new replacement.
        # Discard the entire edit, then recheck the committed history under a fresh writer lock.
        conn.rollback()
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            repaired = repair_retirements(conn, identities)
        if repaired:
            raise RepairedMemoryReview(len(repaired))
        raise MemoryRevisionError('memory_changed', 'The affected memory changed. Inspect it again before retrying.')
    if before.drift:
        repaired = _apply_repairs(conn, identities, before)
        if invocation is not None:
            invocation.retirement_repairs += len(repaired)
    yield
    evidence = _retained_evidence(conn, identities, bounded=True)
    if rebind:
        correction_rows.bind_derived_closings(conn, evidence[0])
    _compare_stored(conn, identities, evidence, bounded=True).require_consistent()


def repair_retirements(conn, memory_ids):
    """Rebuild only the affected, provable fields under custody of the writer transaction."""
    if not conn.in_transaction:
        raise RuntimeError('retirement repair requires a writer transaction')
    result = check_retirements(conn, memory_ids, bounded=True)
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
        check_retirements(conn, memory_ids, bounded=True).require_consistent()
        conn.execute('INSERT INTO runtime_state(key,value) VALUES (?,?) '
                     'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+excluded.value',
                     (_REPAIR_COUNT, str(len(result.drift))))
    return tuple(sorted(result.drift))


def repair_count(conn) -> int:
    """Number of records repaired in this store, without retaining their identities or contents."""
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (_REPAIR_COUNT,)).fetchone()
    return int(row[0]) if row else 0
