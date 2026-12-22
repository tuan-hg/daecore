"""Check memory documents, events and their derived indexes in one read-only snapshot."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.canonical.record_holds import decode_record, payload_sha256
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent, format_time


def _record_matches(row, record):
    columns = (
        str(row["content"]), str(row["incarnation_id"]), row["superseded_by"], row["pending_winner_for"],
        str(row["correction_revision_identity"]), row["invalid_at"],
    )
    return columns == (
        record.content, record.incarnation_id, record.superseded_by, record.pending_winner_for,
        record.correction_revision_identity, format_time(record.invalid_at) if record.invalid_at else None,
    )


def read_records(connection):
    holds = {
        str(row["record_id"]): row
        for row in connection.execute("SELECT * FROM record_holds").fetchall()
    }
    raw_payloads = {}
    records: dict[str, Any] = {}
    undecoded: dict[str, Any] = {}
    payload_faults = 0
    for row in connection.execute("SELECT * FROM records ORDER BY id"):
        record_id = str(row["id"])
        raw_payloads[record_id] = row["payload"]
        record, failure = decode_record(record_id, row["document"])
        if failure is not None:
            undecoded[record_id] = row["payload"]
            hold = holds.get(record_id)
            if (
                hold is None
                or str(hold["payload_sha256"]) != payload_sha256(row["payload"])
            ):
                payload_faults += 1
            continue
        assert record is not None
        records[record_id] = record
        if not _record_matches(row, record):
            payload_faults += 1
    return records, undecoded, holds, raw_payloads, payload_faults


def _read_event(row):
    payload = json.loads(row["payload"])
    if not isinstance(payload, dict):
        raise ValueError("event payload is not an object")
    event = MemoryEvent.from_dict(payload)
    columns = (str(row["event_id"]), str(row["record_id"]), str(row["event_type"]),
               str(row["created_at"]), row["reason"], int(row["schema_version"]))
    if columns != (event.event_id, event.record_id, event.event_type.value,
                   format_time(event.created_at), event.reason, event.schema_version):
        raise ValueError("event columns and payload differ")
    return event


def read_events(connection, record_ids):
    parsed_events: list[tuple[int, Any]] = []
    event_faults = 0
    for row in connection.execute("SELECT * FROM events ORDER BY rowid"):
        try:
            event = _read_event(row)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            event_faults += 1
            continue
        parsed_events.append((int(row["rowid"]), event))
        if event.record_id not in record_ids:
            event_faults += 1
    return parsed_events, event_faults


def _last_hold_actions(parsed_events):
    actions = {MemoryEventType.HOLD_CREATED, MemoryEventType.HOLD_RELEASED, MemoryEventType.HOLD_REVALIDATION_FAILED}
    return {event.record_id: event.event_type for _, event in parsed_events if event.event_type in actions}


def hold_faults(holds, parsed_events, raw_payloads):
    hold_faults = 0
    last_actions = _last_hold_actions(parsed_events)
    for record_id, hold in holds.items():
        raw_payload = raw_payloads.get(record_id)
        if raw_payload is None or payload_sha256(raw_payload) != str(hold["payload_sha256"]):
            hold_faults += 1
        elif last_actions.get(record_id) in (None, MemoryEventType.HOLD_RELEASED):
            hold_faults += 1
    return hold_faults


def projection_faults(connection, records, holds, record_ids):
    projection_faults = 0
    for row in connection.execute("SELECT record_id, op FROM projection_outbox"):
        record_id = str(row["record_id"])
        record = records.get(record_id)
        held = record_id in holds
        eligible = bool(record is not None and record.is_current and not held)
        if row["op"] == "delete" and eligible:
            projection_faults += 1
        # Upserts and link refreshes can remove stale entries but still need an owner.
        elif row["op"] in {"upsert", "links"} and record_id not in record_ids:
            projection_faults += 1
    return projection_faults


def _citations_agree(record, events):
    from daecore.memory.records.citation_history import (
        citations_match,
        citations_revision_for,
        reduce_citations,
    )

    replayed, revision, consistent = reduce_citations(events, incarnation_id=record.incarnation_id)
    return consistent and citations_match(replayed, record.citations) and revision == citations_revision_for(record)


def citation_faults(records, parsed_events):
    events = {}
    for _, event in parsed_events:
        if event.event_type is MemoryEventType.CITATIONS_CHANGED:
            events.setdefault(event.record_id, []).append(event)
    pending = sum(record.pending_winner_for is not None for record in records.values())
    return pending + sum(not _citations_agree(record, events.get(record.id, [])) for record in records.values())


def query_faults(connection):
    # Each result link needs a query occurrence backed by a response write.
    # A link counted as a distinct return also needs its memory.
    dangling_result_links = int(
        connection.execute(
            "SELECT COUNT(*) FROM query_result_links l "
            "LEFT JOIN query_occurrences q ON q.occurrence_id=l.occurrence_id "
            "LEFT JOIN records r ON r.id=l.memory_id "
            "WHERE q.occurrence_id IS NULL "
            "OR (l.counted=1 AND r.id IS NULL)"
        ).fetchone()[0]
    )
    unrecorded_response_occurrences = int(
        connection.execute(
            "SELECT COUNT(*) FROM query_occurrences q "
            "LEFT JOIN response_writes d ON d.response_id=q.response_id "
            "WHERE d.response_id IS NULL"
        ).fetchone()[0]
    )
    return dangling_result_links + unrecorded_response_occurrences


def index_faults(connection, records, undecoded, parsed_events, expected_reference_rows):
    from daecore.memory.canonical.reference_cleanup import (
        indexed_reference_rows,
    )
    from daecore.memory.canonical.reference_index import stored_reference_rows

    expected_reference_rows.update(
        ('record', record.id, owner, target_id, incarnation)
        for record in records.values()
        for owner, target_id, incarnation in indexed_reference_rows(record.to_dict())
    )
    # A record that no longer decodes, such as a held one, keeps the rows its stored text still gives.
    expected_reference_rows.update(
        ('record', record_id, owner, target_id, incarnation)
        for record_id, raw in undecoded.items()
        for owner, target_id, incarnation in stored_reference_rows(raw)
    )
    expected_reference_rows.update(
        ('event', event.event_id, owner, target_id, incarnation)
        for _rowid, event in parsed_events
        for owner, target_id, incarnation in indexed_reference_rows(event.to_dict(), event=True)
    )
    actual_reference_rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['owner']), str(row['target_id']), str(row['target_incarnation_id']))
        for row in connection.execute(
            'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id '
            'FROM durable_reference_index'
        )
    }
    reference_index_faults = len(
        expected_reference_rows.symmetric_difference(actual_reference_rows)
    )
    return reference_index_faults + _citation_index_faults(connection, records)


def _citation_index_faults(connection, records):
    from daecore.memory.canonical.citation_index import CITATION_COLUMNS, record_citation_rows

    expected_citation_rows = {
        row for record in records.values() for row in record_citation_rows(record.to_dict())
    }
    actual_citation_rows = {
        tuple(row) for row in connection.execute('SELECT ' + ', '.join(CITATION_COLUMNS) + ' FROM canonical_citations')
    }
    return len(expected_citation_rows.symmetric_difference(actual_citation_rows))
