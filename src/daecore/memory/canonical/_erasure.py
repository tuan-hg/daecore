"""Exact-incarnation erasure and survivor-reference redaction."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import batched

from daecore.memory.canonical import (
    _facet_labels,
    _name_history,
    _returns,
    _rows,
)
from daecore.memory.canonical.correction import erasure, rows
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
    """Apply in the same transaction. Missing instances still need stale references cleaned."""

    targets: tuple[tuple[str, str], ...]
    present: frozenset[str]
    successions: tuple[tuple[str, SuccessionEndpoint], ...]
    referenced_instances: tuple[tuple[str, str], ...]
    admitted_successions: tuple[tuple[tuple[str, str], SuccessionEndpoint], ...] | None = None


def _abandon_staging(conn, identity, incarnation, created_at):
    closing = rows.write_abandonment(conn, identity, incarnation, created_at)
    conn.execute('UPDATE records SET closing_operation_key=? WHERE id=?', (closing, identity))


def scrub_references(
    conn, erased: set[str], *, successions: dict[tuple[str, str], SuccessionEndpoint] | None = None,
    keep_citations: bool = False,
):
    """Redact structural references and preserve citations only when explicitly requested."""
    from daecore.memory.canonical.correction import winners

    owners = winners.replacements_of(conn, erased)
    # Erasure freezes established dates and must also work on damaged date evidence.
    previous_winners = winners.capture(conn, owners, include_dates=False)
    if not keep_citations:
        redact_invocation_results(conn, erased)
    excluded = successions or {}
    affected_records, affected_events = _affected(conn, erased, excluded, keep_citations)
    scrubber = _Survivors(conn, erased, successions, keep_citations)
    route_changes = scrubber.rewrite(affected_records - erased)
    changed_decisions = erasure.erase(
        conn, erased, excluded, closing_routes=rows.surviving_routes(conn, route_changes))
    refresh_retirement_activity(conn, changed_decisions)
    winners.publish(conn, previous_winners, include_dates=False)
    for event_id in sorted(affected_events):
        _scrub_event(conn, event_id, erased, keep_citations)


def _references(conn, erased, excluded, keep_citations):
    for batch in batched(sorted(excluded), 400):
        values = ','.join('(?,?)' for _ in batch)
        yield from conn.execute(
            "SELECT owner_kind,owner_id FROM durable_reference_index WHERE owner='succession' AND owner_kind IN ('record','event') "
            f'AND (target_id,target_incarnation_id) IN (VALUES {values})',
            [part for instance in batch for part in instance],
        )
    # Text naming a leaving memory is never rewritten, so its written rows find no survivor to scrub.
    linked = "AND owner='structure'" if keep_citations else "AND owner!='written'"
    for batch in batched(sorted(erased), 400):
        placeholders = ','.join('?' for _ in batch)
        yield from conn.execute(
            'SELECT owner_kind, owner_id FROM durable_reference_index '
            f"WHERE owner_kind IN ('record','event') AND target_id IN ({placeholders}) {linked}",
            batch,
        )


def _affected(conn, erased, excluded, keep_citations):
    affected = {'record': set(), 'event': set()}
    for row in _references(conn, erased, excluded, keep_citations):
        affected[row['owner_kind']].add(str(row['owner_id']))
    return affected['record'], affected['event']


@dataclass
class _Survivors:
    conn: object
    erased: set[str]
    successions: dict | None
    keep_citations: bool

    def rewrite(self, identities):
        changes = {}
        for survivor_id in sorted(identities):
            row = self.conn.execute(
                'SELECT payload,document,created_at,incarnation_id,closed_by,superseded_by,pending_winner_for,'
                'invalid_at,route_state,route_incarnation_id,EXISTS(SELECT 1 FROM record_holds h '
                'WHERE h.record_id=r.id) AS held FROM records r WHERE id=?', (survivor_id,),
            ).fetchone()
            if row is None:
                continue
            if row['held']:
                self._held(survivor_id, row, changes)
            else:
                self._record(survivor_id, row, changes)
        return changes

    def _held(self, survivor_id, row, route_changes):
        erased, excluded = self.erased, self.successions or {}
        try:
            payload = json.loads(row['document'])
        except (TypeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        pending = retirement.held_staging_target(payload, row['pending_winner_for'], erased)
        rewritten, changed = self._scrub_held(row, payload, pending)
        state = retirement.held_erasure_columns(
            payload, rewritten, columns=row, created_at=row['created_at'], erased=erased,
            excluded_instances=excluded, staging_erased=pending is not None)
        if pending is not None:
            _abandon_staging(self.conn, survivor_id, row['incarnation_id'], row['created_at'])
        elif row['invalid_at'] is not None and self._lost_route(row['superseded_by'], payload):
            route_changes[survivor_id] = (row['invalid_at'], row['closed_by'], UNAVAILABLE_SUCCESSION)
        if changed or state != tuple(row[key] for key in retirement.HELD_COLUMNS):
            self._save_held(survivor_id, rewritten, state)

    def _lost_route(self, target, payload):
        return target in self.erased or bool(succession_instances(payload) & (self.successions or {}).keys())

    def _scrub_held(self, row, payload, pending_target):
        erased, excluded, keep_citations = self.erased, self.successions or {}, self.keep_citations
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
        return rewritten, changed

    def _save_held(self, survivor_id, rewritten, state):
        from daecore.memory.canonical._revisions import advance_record
        from daecore.memory.canonical.record_holds import payload_sha256

        conn, erased, keep_citations = self.conn, self.erased, self.keep_citations
        raw = json.dumps(_rows.stored_payload(rewritten), sort_keys=True)
        _rows.write_held_payload(conn, survivor_id, raw, state)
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

    def _record(self, survivor_id, row, route_changes):
        from daecore.memory.canonical.record_holds import decode_record

        conn, erased = self.conn, self.erased
        record, failure = decode_record(survivor_id, row['document'])
        if failure is not None or record is None:
            raise MemoryStoreIntegrityError(
                f'reference-indexed survivor {survivor_id!r} cannot '
                'be decoded for erasure convergence'
            )
        route_changed = self._lost_route(record.superseded_by, record.to_dict())
        abandoned = record.pending_winner_for in erased
        if not scrub_record_fields(record, erased, successions=self.successions, keep_citations=self.keep_citations):
            return
        _rows.upsert_record(conn, record, force_projection=True)
        if abandoned:
            _abandon_staging(conn, record.id, record.incarnation_id, format_time(record.created_at))
        elif route_changed and record.invalid_at is not None:
            route_changes[record.id] = (format_time(record.invalid_at), record.closed_by, record.succession)


def _scrub_event(conn, event_id, erased, keep_citations):
    row = conn.execute(
        'SELECT rowid, record_id, payload FROM events WHERE event_id = ?',
        (event_id,),
    ).fetchone()
    if row is None or str(row['record_id']) in erased:
        return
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
    current_incarnations = _instances(conn, ordered_targets)
    # Missing targets still have references. Re-created instances must survive.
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


def _instances(conn, ordered_targets):
    current_incarnations = {}
    for batch in batched(ordered_targets, 400):
        placeholders = ','.join('?' for _ in batch)
        current_incarnations.update({
            str(row['id']): str(row['incarnation_id'])
            for row in conn.execute(
                'SELECT id, incarnation_id FROM records '
                f'WHERE id IN ({placeholders})',
                batch,
            ).fetchall()
        })
    return current_incarnations


def apply(conn, prepared: PreparedErasure, *, erasure_generation) -> ErasureCommitCounts:
    """Apply the prepared cleanup inside the same canonical writer transaction."""
    target_map = dict(prepared.targets)
    erased = set(target_map)
    present = prepared.present
    counts = ErasureCommitCounts()
    if prepared.admitted_successions is None:
        raise MemoryStoreIntegrityError('erasure routes were not prepared for application')
    routes = dict(prepared.admitted_successions)
    erased.update(_missing_references(conn, routes))
    conn.executemany('DELETE FROM daecore_meta WHERE key=?',
                     (('import_observation:' + instance,) for instance in target_map.values()))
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

    for batch in batched(ordered_erased, 400):
        _delete_history(conn, batch, counts)
        present_batch = [value for value in batch if value in present]
        if present_batch:
            _delete_records(conn, present_batch, target_map)
        counts.records_deleted += len(present_batch)
        for record_id in present_batch:
            _rows.enqueue_projection(conn, record_id, 'delete')
        placeholders = ','.join('?' for _ in batch)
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


def _missing_references(conn, routes):
    referenced_ids = sorted({identity for identity, _incarnation in routes})
    existing = set()
    for batch in batched(referenced_ids, 400):
        placeholders = ','.join('?' for _ in batch)
        existing.update(str(row[0]) for row in conn.execute(f'SELECT id FROM records WHERE id IN ({placeholders})', batch))
    return set(referenced_ids) - existing


def _delete_history(conn, batch, counts):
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
    ):
        cursor = conn.execute(
            f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
            batch,
        )
        if table == 'events':
            counts.events_deleted += max(0, cursor.rowcount)


def _classifier_digest(row):
    from daecore.classifier.inputs import input_digest, memory_input

    payload = json.loads(row['payload'])
    content = row['content']
    if not isinstance(payload, dict) or not isinstance(content, str):
        raise ValueError('erased input cannot be established')
    if payload.get('content') != content:
        raise ValueError('erased input cannot be established')
    digest = input_digest(memory_input(content))
    if bytes(row['classifier_input_digest']) != digest:
        raise ValueError('erased input fingerprint disagrees with its text')
    return digest


def _delete_records(conn, present_batch, target_map):
    present_placeholders = ','.join('?' for _ in present_batch)
    erased_inputs, unknown_input = _label_inputs(conn, present_batch, present_placeholders)
    _delete_instances(conn, present_batch, target_map, present_placeholders)
    if unknown_input:
        # A damaged row cannot prove which derived labels must go.
        _facet_labels.purge(conn)
    else:
        _facet_labels.delete_inputs(conn, erased_inputs)


def _label_inputs(conn, present_batch, present_placeholders):
    erased_inputs = []
    unknown_input = False
    for row in conn.execute(
        f'SELECT content, payload, classifier_input_digest FROM records WHERE id IN ({present_placeholders})',
        present_batch,
    ):
        try:
            erased_inputs.append(_classifier_digest(row))
        except (TypeError, ValueError):
            unknown_input = True
    return erased_inputs, unknown_input


def _delete_instances(conn, present_batch, target_map, present_placeholders):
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


def advance_generation(conn, generation):
    """Record the authority generation whose complete transition this writer applied."""
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
        'WHERE CAST(excluded.value AS INTEGER) > CAST(daecore_meta.value AS INTEGER)',
        (ERASURE_GENERATION_FLOOR_META_KEY, str(max(0, int(generation)))),
    )


def _require_original(row, event, decision, part):
    actual = row['role'], event.record_id, row['public_id'], row['anchor_event_id'], row['decision_at']
    expected = 'target', row['memory_id'], decision.correction_id, decision.header_id, decision.original_at
    if actual != expected or not row['incarnation_id']:
        raise CorrectionHistoryError('a cancellation cannot minimize another decision or saved instance')
    if (format_time(event.created_at) != decision.original_at
            or instance_commitment(event.record_id, row['incarnation_id']) != part.commitment):
        raise CorrectionHistoryError('a cancellation cannot minimize another decision or saved instance')


def _already_minimized(row, event, decision):
    if event.event_type is MemoryEventType.CANCELED_CORRECTION:
        if row['commitment'] != decision.commitment:
            raise CorrectionHistoryError('the canceled fact disagrees with its authenticated decision')
        return True
    if event.event_type is not MemoryEventType.SUPERSEDED or row['commitment'] is not None:
        raise CorrectionHistoryError('only an applied target entry can be canceled')
    return False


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
        _require_original(row, event, decision, part)
        if _already_minimized(row, event, decision):
            continue
        event = replace(event, event_type=MemoryEventType.CANCELED_CORRECTION)
        payload = event.to_dict()
        conn.execute('UPDATE events SET event_type=?,reason=?,payload=? WHERE event_id=?',
                     (event.event_type.value, event.reason, json.dumps(payload, sort_keys=True), event.event_id))
        _rows.write_event_projections(conn, event, row['rowid'], payload)

