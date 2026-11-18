"""Remove admitted identities from correction decisions inside the canonical writer's transaction."""
from __future__ import annotations

import json
from collections.abc import Collection, Mapping

from daecore.memory.correction_errors import CorrectionDependencyError
from daecore.memory.records.correction_history.erasure import (
    redact_stored_route,
    redact_stored_state,
)
from daecore.memory.records.succession import SuccessionEndpoint
from daecore.time_utils import format_time

from .correction_references import index_names
from .correction_row_data import RouteEvidence, carried_dates, read_rows_by_key
from .reference_cleanup import (
    DROP_REFERENCE_VALUE,
    scrub_captured_references,
    scrub_owned_references,
    scrub_reference_value,
)


def _clear_effects(conn, key: int) -> None:
    conn.execute('DELETE FROM correction_effects WHERE operation_key = ?1 OR cancellation_key IN'
                 ' (SELECT cancellation_key FROM correction_cancellations WHERE operation_key = ?1)', (key,))


def _drop_decision(conn, key: int) -> None:
    _clear_effects(conn, key)
    conn.execute('DELETE FROM correction_cancellations WHERE operation_key = ?', (key,))
    conn.execute('DELETE FROM correction_participants WHERE operation_key = ?', (key,))
    conn.execute('DELETE FROM correction_operations WHERE operation_key = ?', (key,))


def _affected(conn, ids, pairs) -> set[int]:
    """Participant identities and references in other fields are independently indexed."""
    affected: set[int] = set()
    for identity in ids:
        affected.update(row[0] for row in conn.execute(
            'SELECT operation_key FROM correction_participants WHERE memory_id = ?', (identity,)))
        affected.update(int(row[0]) for row in conn.execute(
            'SELECT owner_id FROM correction_reference_index INDEXED BY idx_correction_reference_target'
            " WHERE target_id=? AND owner_kind='operation'"
            " AND owner!='written'", (identity,)))
    for identity, incarnation in pairs:
        if identity not in ids:
            affected.update(row[0] for row in conn.execute(
                'SELECT operation_key FROM correction_participants WHERE memory_id = ? AND incarnation_id = ?',
                (identity, incarnation)))
            affected.update(int(row[0]) for row in conn.execute(
                'SELECT owner_id FROM correction_reference_index INDEXED BY idx_correction_reference_instance'
                ' WHERE target_id=? AND target_incarnation_id=?'
                " AND owner='succession' AND owner_kind='operation'", (identity, incarnation)))
    return affected


def _redact_slot(conn, operation, slot, ids, pairs, current_route):
    before = json.loads(slot['preimage']) if slot['preimage'] is not None else None
    captured = slot['role'] == 'target' or (slot['role'] == 'winner' and operation['description'] == 'kept')
    state = redact_stored_state(before, scrub_captured_references(before, ids), ids, pairs,
                                captured=captured)
    evidence = json.loads(slot['route_evidence']) if slot['route_evidence'] is not None else None
    kept = scrub_reference_value(evidence, ids)
    if current_route is not None:
        kept = RouteEvidence('forgotten', current_route).to_dict()
    elif evidence is not None:
        route, lost = redact_stored_route(evidence.get('route'), kept.get('route'), ids, pairs)
        if lost:
            kept.update(route=route, basis='forgotten')
    if before != state or evidence != kept:
        conn.execute('UPDATE correction_participants SET preimage=?, route_evidence=?'
                     ' WHERE operation_key=? AND slot_key=?', (
                         None if state is None else json.dumps(state, sort_keys=True),
                         None if kept is None else json.dumps(kept, sort_keys=True),
                         operation['operation_key'], slot['slot_key']))


def _redact_description(conn, row, ids, *, winner_lost):
    reason = scrub_reference_value(row['reason'], ids)
    incoming = json.loads(row['incoming_before']) if row['incoming_before'] is not None else None
    kept = None if incoming is None else []
    if incoming and not winner_lost:
        for entry in incoming:
            value, changed = scrub_owned_references(entry, ids)
            # An intact entry survives. A dependency that loses a required field no longer establishes a baseline.
            if value is not DROP_REFERENCE_VALUE and (not changed or isinstance(value, dict) and
                    value.keys() == {'kind', 'identity', 'subject', 'signature'}):
                kept.append(value)
    if reason != row['reason'] or kept != incoming:
        conn.execute('UPDATE correction_operations SET reason=?, incoming_before=? WHERE operation_key=?',
                     (reason, None if kept is None else json.dumps(kept, sort_keys=True), row['operation_key']))


def _dates_before_erasure(conn, affected):
    """Read before the first deletion, since two affected corrections can depend on one another's dates."""
    evaluate = carried_dates(conn)
    dates = {}
    for key, rows in affected.items():
        row = rows.operation
        if (row['kind'] not in ('replace', 'merge') or row['carried_date'] is not None or rows.cancellation
                or not rows.retains_all_evidence()):
            continue
        try:
            value = evaluate(row['public_id'], None)
        except (CorrectionDependencyError, ValueError, KeyError, TypeError):
            # A damaged date basis supplies no date. Its other fields can still be erased.
            continue
        if value is not None:
            dates[key] = format_time(value)
    return dates


def erase(conn, erased: Collection[str], excluded_instances: Collection[tuple[str, str]], *,
          closing_routes: Mapping[tuple[int, int], SuccessionEndpoint] | None = None) -> None:
    """Clear admitted IDs and exact instances, keeping newer instances that reuse the same ID.

    A slot without an established incarnation can match only a whole-ID erasure. An unknown or erased
    participant cannot keep a decision alive. A readoption leaves with its subject, including its assertion.
    Each newly established route belongs to the slot that closes the surviving memory's current period.
    The writer identifies that slot in the same snapshot in which it resolves the route.
    """
    ids = set(erased)
    pairs = set(excluded_instances)
    routes = closing_routes or {}

    affected = {}
    for key in sorted(_affected(conn, ids, pairs) | {key for key, _slot in routes}):
        rows = read_rows_by_key(conn, key)
        if rows is None:
            index_names(conn, key)
        else:
            affected[key] = rows
    dates = _dates_before_erasure(conn, affected)
    for key, rows in affected.items():
        leaving = {slot['slot_key'] for slot in rows.slots
                   if slot['memory_id'] in ids or (slot['memory_id'], slot['incarnation_id']) in pairs}
        survivors = any(slot['memory_id'] is not None and slot['slot_key'] not in leaving for slot in rows.slots)
        lost_subject = rows.operation['kind'] == 'readopt' and any(
            slot['ordinal'] == 0 and slot['slot_key'] in leaving for slot in rows.slots)
        if not survivors or lost_subject:
            _drop_decision(conn, key)
        else:
            winner_lost = any(slot['role'] == 'winner' and slot['slot_key'] in leaving for slot in rows.slots)
            if winner_lost:
                _clear_effects(conn, key)
                conn.execute('UPDATE correction_operations SET carried_date=NULL WHERE operation_key=?', (key,))
            _redact_description(conn, rows.operation, ids, winner_lost=winner_lost)
            for slot in rows.slots:
                if slot['slot_key'] not in leaving:
                    _redact_slot(conn, rows.operation, slot, ids, pairs, routes.get((key, slot['slot_key'])))
            conn.executemany(
                "UPDATE correction_participants SET identity_state = 'erased', memory_id = NULL,"
                " instance_state = 'erased', incarnation_id = NULL, preimage = NULL, entry_id = NULL,"
                ' undo_entry_id = NULL, route_evidence = NULL WHERE operation_key = ? AND slot_key = ?',
                [(key, slot_key) for slot_key in sorted(leaving)])
            if key in dates and not winner_lost and not read_rows_by_key(conn, key).retains_all_evidence():
                conn.execute('UPDATE correction_operations SET carried_date=? WHERE operation_key=?', (dates[key], key))
        index_names(conn, key)
