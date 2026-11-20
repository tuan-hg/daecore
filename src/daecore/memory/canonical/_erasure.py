"""Exact-incarnation erasure and survivor-reference redaction."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

from daecore.memory.canonical import (
    _facet_labels,
    _name_history,
    _returns,
    _rows,
    correction_erasure,
    correction_rows,
)
from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.canonical.query_projection import refresh_retirement_activity
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
    scrub_event_fields,
    scrub_record_fields,
    scrub_record_references,
)
from daecore.memory.canonical.retry_outcome_schema import redact_invocation_results
from daecore.memory.records import retirement
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.exclusion_identity import instance_commitment
from daecore.memory.records.schema import (
    MemoryEvent,
)
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    prepare_surviving_successors,
    publishable_successions,
    reconcile_successions,
    succession_instances,
)
from daecore.time_utils import format_time


@dataclass
class ErasureCommitCounts:
    """What one committed erasure transaction actually removed."""

    records_deleted: int = 0
    events_deleted: int = 0


@dataclass(frozen=True)
class PreparedErasure:
    """Exact-instance cleanup selected inside the caller's writer transaction.

    Missing instances still need reference cleanup. Present instances with a
    different incarnation are excluded entirely. This preparation must be
    applied in the same transaction, without intervening record changes.
    """

    targets: tuple[tuple[str, str], ...]
    present: frozenset[str]
    successions: tuple[tuple[str, SuccessionEndpoint], ...]
    referenced_instances: tuple[tuple[str, str], ...]
    admitted_successions: tuple[tuple[tuple[str, str], SuccessionEndpoint], ...] | None = None


def _abandon_staging(conn, identity, incarnation, created_at):
    closing = correction_rows.write_abandonment(conn, identity, incarnation, created_at)
    conn.execute('UPDATE records SET closing_operation_key=? WHERE id=?', (closing, identity))


def scrub_references(
    conn, erased: set[str], *, successions: dict[tuple[str, str], SuccessionEndpoint] | None = None,
    keep_citations: bool = False,
):
    """Redact references to leaving identities without authoring a new memory action.

    ``keep_citations`` removes structural links alone: the citations other
    memories made to the leaving identities, and saved results that name
    them, stay as written.
    """
    from daecore.memory.canonical import correction_winners

    owners = correction_winners.replacements_of(conn, erased)
    # Erasure freezes established dates and must also work on damaged date evidence.
    previous_winners = correction_winners.capture(conn, owners, include_dates=False)
    if not keep_citations:
        redact_invocation_results(conn, erased)
    # Text naming a leaving memory is never rewritten, so its written rows find no survivor to scrub.
    linked = "AND owner='structure'" if keep_citations else "AND owner!='written'"
    affected_records: set[str] = set()
    affected_events: set[str] = set()
    excluded = successions or {}
    ordered_instances = sorted(excluded)
    for offset in range(0, len(ordered_instances), 400):
        batch = ordered_instances[offset:offset + 400]
        values = ','.join('(?,?)' for _ in batch)
        for row in conn.execute(
            "SELECT owner_kind,owner_id FROM durable_reference_index WHERE owner='succession' AND owner_kind IN ('record','event') "
            f'AND (target_id,target_incarnation_id) IN (VALUES {values})',
            [part for instance in batch for part in instance],
        ):
            (affected_records if row['owner_kind'] == 'record' else affected_events).add(str(row['owner_id']))
    ordered_erased = sorted(erased)
    for offset in range(0, len(ordered_erased), 400):
        batch = ordered_erased[offset:offset + 400]
        if not batch:
            continue
        placeholders = ','.join('?' for _ in batch)
        for row in conn.execute(
            'SELECT owner_kind, owner_id FROM durable_reference_index '
            f"WHERE owner_kind IN ('record','event') AND target_id IN ({placeholders}) {linked}",
            batch,
        ).fetchall():
            if row['owner_kind'] == 'record':
                affected_records.add(str(row['owner_id']))
            else:
                affected_events.add(str(row['owner_id']))

    held_ids: set[str] = set()
    ordered_affected_records = sorted(affected_records)
    for offset in range(0, len(ordered_affected_records), 400):
        batch = ordered_affected_records[offset:offset + 400]
        if not batch:
            continue
        placeholders = ','.join('?' for _ in batch)
        held_ids.update(
            str(row['record_id'])
            for row in conn.execute(
                'SELECT record_id FROM record_holds '
                f'WHERE record_id IN ({placeholders})',
                batch,
            ).fetchall()
        )
    from daecore.memory.canonical.record_holds import decode_record, payload_sha256

    route_changes = {}
    for survivor_id in sorted(affected_records - erased):
        row = conn.execute(
            'SELECT payload, document, created_at, incarnation_id, closed_by, superseded_by, pending_winner_for, invalid_at'
            ', route_state, route_incarnation_id'
            ' FROM records WHERE id = ?',
            (survivor_id,),
        ).fetchone()
        if row is None:
            continue
        if survivor_id in held_ids:
            try:
                payload = json.loads(row['document'])
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            # A held body still has a stored route and can be an abandoned staging.
            pending_target = retirement.held_staging_target(payload, row['pending_winner_for'], erased)
            scrub_input = payload
            if pending_target is not None:
                scrub_input = {**payload, 'created_at': row['created_at'],
                               'pending_winner_for': pending_target}
            rewritten, changed = scrub_record_references(scrub_input, erased, excluded_instances=excluded,
                                                         keep_citations=keep_citations)
            if scrub_input is not payload:
                if 'created_at' in payload:
                    rewritten['created_at'] = payload['created_at']
                else:
                    rewritten.pop('created_at', None)
            state = retirement.held_erasure_columns(
                payload, rewritten, columns=row, created_at=row['created_at'], erased=erased,
                excluded_instances=excluded, staging_erased=pending_target is not None)
            if pending_target is not None:
                _abandon_staging(conn, survivor_id, row['incarnation_id'], row['created_at'])
            elif row['invalid_at'] is not None and (
                    row['superseded_by'] in erased or succession_instances(payload) & excluded.keys()):
                route_changes[survivor_id] = (row['invalid_at'], row['closed_by'], UNAVAILABLE_SUCCESSION)
            if not changed and state == tuple(row[key] for key in retirement.HELD_COLUMNS):
                continue
            raw = json.dumps(_rows.stored_payload(rewritten), sort_keys=True)
            _rows.write_held_payload(conn, survivor_id, raw, state)
            from daecore.memory.canonical._revisions import advance_record

            advance_record(conn, survivor_id)
            conn.execute(
                'UPDATE record_holds SET payload_sha256 = ? '
                'WHERE record_id = ?',
                (payload_sha256(raw), survivor_id),
            )
            _rows.replace_reference_index(
                conn,
                owner_kind='record',
                owner_id=survivor_id,
                references=indexed_reference_rows(rewritten),
            )
            if not keep_citations:
                conn.execute(
                    'DELETE FROM canonical_citations WHERE holder_id=? '
                    'AND target_id IN (SELECT value FROM json_each(?))',
                    (survivor_id, json.dumps(sorted(erased))),
                )
            continue
        record, failure = decode_record(survivor_id, row['document'])
        if failure is not None or record is None:
            raise MemoryStoreIntegrityError(
                f'reference-indexed survivor {survivor_id!r} cannot '
                'be decoded for erasure convergence'
            )
        route_changed = record.superseded_by in erased or bool(succession_instances(record.to_dict()) & excluded.keys())
        abandoned = record.pending_winner_for in erased
        if scrub_record_fields(record, erased, successions=successions, keep_citations=keep_citations):
            # Erasure redacts retained evidence; it does not author a new
            # memory action or advance its recorded-action timestamp.
            _rows.upsert_record(conn, record, force_projection=True)
            if abandoned:
                _abandon_staging(conn, record.id, record.incarnation_id, format_time(record.created_at))
            elif route_changed and record.invalid_at is not None:
                route_changes[record.id] = (format_time(record.invalid_at), record.closed_by, record.succession)

    changed_decisions = correction_erasure.erase(
        conn, erased, excluded, closing_routes=correction_rows.surviving_routes(conn, route_changes))
    refresh_retirement_activity(conn, changed_decisions)
    correction_winners.publish(conn, previous_winners, include_dates=False)
    for event_id in sorted(affected_events):
        row = conn.execute(
            'SELECT rowid, record_id, payload FROM events WHERE event_id = ?',
            (event_id,),
        ).fetchone()
        if row is None or str(row['record_id']) in erased:
            continue
        try:
            event = MemoryEvent.from_dict(json.loads(row['payload']))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise MemoryStoreIntegrityError(
                f'reference-indexed event {event_id!r} cannot be '
                'decoded for erasure convergence'
            ) from exc
        changed = scrub_event_fields(event, erased, keep_citations=keep_citations)
        if changed:
            payload = event.to_dict()
            conn.execute('UPDATE events SET reason=?, payload=? WHERE event_id=?',
                         (event.reason, json.dumps(payload, sort_keys=True), event_id))
            _rows.write_event_projections(conn, event, int(row['rowid']), payload)


def _read_available_record(conn, identity):
    from daecore.memory.canonical.record_holds import decode_record

    row = conn.execute(
        'SELECT r.document AS payload FROM records r LEFT JOIN record_holds h ON h.record_id=r.id '
        'WHERE r.id=? AND h.record_id IS NULL', (identity,),
    ).fetchone()
    if row is None:
        return None
    record, failure = decode_record(identity, row['payload'])
    return record if failure is None else None


def prepare(
    conn, target_map: dict[str, str], *, retained_successions: dict[str, SuccessionEndpoint] | None = None,
) -> PreparedErasure:
    """Resolve approved identities before any cleanup changes the stored view."""
    ordered_targets = sorted(target_map)
    current_incarnations: dict[str, str] = {}
    for offset in range(0, len(ordered_targets), 400):
        batch = ordered_targets[offset:offset + 400]
        if not batch:
            continue
        placeholders = ','.join('?' for _ in batch)
        current_incarnations.update({
            str(row['id']): str(row['incarnation_id'])
            for row in conn.execute(
                'SELECT id, incarnation_id FROM records '
                f'WHERE id IN ({placeholders})',
                batch,
            ).fetchall()
        })
    # An absent row still owns stale durable references that must be
    # scrubbed. A present row with a DIFFERENT incarnation is a later
    # deliberate re-creation; preserve both it and its references.
    targets = tuple(
        (record_id, target_map[record_id])
        for record_id in ordered_targets
        if current_incarnations.get(record_id) in {None, target_map[record_id]}
    )
    present = frozenset(
        record_id for record_id, incarnation_id in targets
        if current_incarnations.get(record_id) == incarnation_id
    )
    successions = prepare_surviving_successors(
        dict(targets), lambda identity: _read_available_record(conn, identity), retained=retained_successions,
    )
    successions = reconcile_successions(successions, retained_successions or {})
    references = tuple((str(row[0]), str(row[1])) for row in conn.execute(
        "SELECT DISTINCT target_id,target_incarnation_id FROM durable_reference_index WHERE owner='succession'",
    ))
    return PreparedErasure(targets, present, tuple(successions.items()), references)


def apply(conn, prepared: PreparedErasure, *, erasure_generation) -> ErasureCommitCounts:
    """Apply the prepared cleanup inside the same canonical writer transaction."""
    target_map = dict(prepared.targets)
    erased = set(target_map)
    present = prepared.present
    counts = ErasureCommitCounts()
    if prepared.admitted_successions is None:
        raise MemoryStoreIntegrityError('erasure routes were not prepared for application')
    routes = dict(prepared.admitted_successions)
    referenced_ids = sorted({identity for identity, _incarnation in routes})
    existing = set()
    for offset in range(0, len(referenced_ids), 400):
        batch = referenced_ids[offset:offset + 400]
        placeholders = ','.join('?' for _ in batch)
        existing.update(str(row[0]) for row in conn.execute(f'SELECT id FROM records WHERE id IN ({placeholders})', batch))
    # An absent excluded instance has no body to withhold, but its bare stale
    # references still need redaction. A new same-content body stays separate.
    erased.update(set(referenced_ids) - existing)

    if erased - present:
        # A missing target can still have derived rows, but no remaining text
        # proves their keys. Rebuild derived labels after the erasure instead.
        _facet_labels.purge(conn)

    published_routes = publishable_successions(
        routes,
        lambda identity: None if identity in erased else _read_available_record(conn, identity),
    )
    scrub_references(conn, erased, successions=published_routes)
    ordered_erased = sorted(erased)
    _rows.advance_links_revision(conn, ordered_erased)

    for offset in range(0, len(ordered_erased), 400):
        batch = ordered_erased[offset:offset + 400]
        if not batch:
            continue
        placeholders = ','.join('?' for _ in batch)
        _name_history.remove_records(conn, batch, erased=True)
        # Select in SQLite before removing the events: history length must
        # never expand a bounded record batch into an unbounded parameter list.
        conn.execute(
            "DELETE FROM durable_reference_index WHERE owner_kind = 'event' "
            'AND owner_id IN (SELECT event_id FROM events '
            f'WHERE record_id IN ({placeholders}))',
            batch,
        )
        for table in (
            'events',
            'mirror_reconcile_state',
            'record_holds',
            'stamp_ledger',
        ):
            cursor = conn.execute(
                f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
                batch,
            )
            if table == 'events':
                counts.events_deleted += max(0, cursor.rowcount)
        present_batch = [value for value in batch if value in present]
        if present_batch:
            present_placeholders = ','.join('?' for _ in present_batch)
            # Labels describe the erased text itself. Identical text kept
            # elsewhere only becomes owed again and is labeled anew.
            from daecore.classifier.inputs import input_digest, memory_input

            erased_inputs = []
            unknown_input = False
            for row in conn.execute(
                f'SELECT content, payload, classifier_input_digest FROM records WHERE id IN ({present_placeholders})',
                present_batch,
            ):
                try:
                    payload = json.loads(row['payload'])
                    content = row['content']
                    if not isinstance(payload, dict) or not isinstance(content, str) or payload.get('content') != content:
                        raise ValueError('erased input cannot be established')
                    digest = input_digest(memory_input(content))
                    if bytes(row['classifier_input_digest']) != digest:
                        raise ValueError('erased input fingerprint disagrees with its text')
                    erased_inputs.append(digest)
                except (TypeError, ValueError):
                    unknown_input = True
            conn.execute(
                'DELETE FROM records '
                f'WHERE id IN ({present_placeholders}) AND ('
                + ' OR '.join('id = ? AND incarnation_id = ?' for _ in present_batch)
                + ')',
                (
                    *present_batch,
                    *(
                        item
                        for record_id in present_batch
                        for item in (record_id, target_map[record_id])
                    ),
                ),
            )
            conn.execute(
                "DELETE FROM durable_reference_index "
                "WHERE owner_kind = 'record' "
                f'AND owner_id IN ({present_placeholders})',
                present_batch,
            )
            if unknown_input:
                # Held/corrupt rows must not leave derived evidence behind.
                # Unrelated valid text simply becomes owed again.
                _facet_labels.purge(conn)
            else:
                _facet_labels.delete_inputs(conn, erased_inputs)
        counts.records_deleted += len(present_batch)
        for record_id in present_batch:
            _rows.enqueue_projection(conn, record_id, 'delete')
        conn.execute(
            'DELETE FROM durable_reference_index '
            f"WHERE target_id IN ({placeholders}) AND owner!='written'",
            batch,
        )
    _returns.remove_links(
        conn, memory_ids=ordered_erased,
    )
    if erasure_generation is not None:
        advance_generation(conn, erasure_generation)
    if erased:
        _rows.advance_record_revision(conn, withdrawn=True)
    return counts


def advance_generation(conn, generation):
    """Record the authority generation whose complete transition this writer applied."""
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
        'WHERE CAST(excluded.value AS INTEGER) > CAST(daecore_meta.value AS INTEGER)',
        (ERASURE_GENERATION_FLOOR_META_KEY, str(max(0, int(generation)))),
    )


def minimize_cancellation(conn, decision):
    """Remove canceled reasons inside the same transaction as undo or recovery."""
    for part in decision.targets:
        row = conn.execute(
            "SELECT e.rowid,e.payload,p.memory_id,p.incarnation_id,p.role,o.public_id,o.anchor_event_id,"
            "o.decision_at,c.commitment FROM events e LEFT JOIN correction_participants p ON p.entry_id=e.event_id "
            "LEFT JOIN correction_operations o USING(operation_key) LEFT JOIN correction_cancellations c "
            "ON c.operation_key=o.operation_key WHERE e.event_id=?", (part.event_id,)).fetchone()
        if row is None:
            continue  # An erased target has no timeline entry to minimize.
        event = MemoryEvent.from_dict(json.loads(row['payload']))
        if (row['role'] != 'target' or event.record_id != row['memory_id'] or not row['incarnation_id']
                or row['public_id'] != decision.correction_id or row['anchor_event_id'] != decision.header_id
                or row['decision_at'] != decision.original_at or format_time(event.created_at) != decision.original_at
                or instance_commitment(event.record_id, row['incarnation_id']) != part.commitment):
            raise CorrectionHistoryError('a cancellation cannot minimize another decision or saved instance')
        if event.event_type is MemoryEventType.CANCELED_CORRECTION:
            if row['commitment'] != decision.commitment:
                raise CorrectionHistoryError('the canceled fact disagrees with its authenticated decision')
            continue
        if event.event_type is not MemoryEventType.SUPERSEDED or row['commitment'] is not None:
            raise CorrectionHistoryError('only an applied target entry can be canceled')
        event = replace(event, event_type=MemoryEventType.CANCELED_CORRECTION)
        payload = event.to_dict()
        conn.execute('UPDATE events SET event_type=?,reason=?,payload=? WHERE event_id=?',
                     (event.event_type.value, event.reason, json.dumps(payload, sort_keys=True), event.event_id))
        _rows.write_event_projections(conn, event, row['rowid'], payload)

