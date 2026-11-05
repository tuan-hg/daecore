"""Every read of retained events and the correction history they record."""
from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent


class HistoryReads:
    """The canonical database's event queries, in durable append order.

    The inheriting database supplies ``_connection``, which every query reads
    through.
    """

    def _connection(self) -> Any:
        raise NotImplementedError

    def list_events(self) -> list[MemoryEvent]:
        conn = self._connection()
        out: list[MemoryEvent] = []
        for row in conn.execute(
            'SELECT payload FROM events ORDER BY rowid ASC'
        ).fetchall():
            out.append(MemoryEvent.from_dict(json.loads(row['payload'])))
        return out

    def event_count(self) -> int:
        """Count retained lifecycle events without decoding their payloads."""
        row = self._connection().execute('SELECT COUNT(*) FROM events').fetchone()
        return int(row[0])

    def matching_correction_ids(self, prefix: str, *, limit: int) -> list[str]:
        """Correction ids matching a prefix among visible owned history.

        Match in the event index, excluding held or erased subjects before
        deduplication and the limit. A merge's events name one correction.
        No event bodies need decoding to resolve a reference.
        """
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql({})
        upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        # Keep this a correction-id range lookup. An event-type index would
        # scan unrelated corrections before applying the prefix and limit.
        return [str(row[0]) for row in self._connection().execute(
            "SELECT DISTINCT json_extract(payload, '$.metadata.correction_id') AS correction_id "
            "FROM events INDEXED BY idx_events_correction "
            "WHERE json_extract(payload, '$.metadata.correction_id') >= ? "
            "AND json_extract(payload, '$.metadata.correction_id') < ? AND event_type IN (?, ?) "
            f'AND EXISTS (SELECT 1 FROM record_queries r WHERE r.id = events.record_id AND {eligible}) '
            'ORDER BY correction_id LIMIT ?',
            (prefix, upper, MemoryEventType.SUPERSEDED.value, MemoryEventType.CANCELED_CORRECTION.value, *parameters, limit),
        )]

    def correction_events(self, correction_id: str) -> list[MemoryEvent]:
        """The operation's applied, canceled and undo facts, in append order.

        Keep every participant here, including a held merge target: the undo
        must refuse the whole operation if any target cannot be restored.
        """
        rows = self._connection().execute(
            "SELECT payload FROM events WHERE json_extract(payload, '$.metadata.correction_id') = ? "
            'AND event_type IN (?, ?, ?) ORDER BY rowid',
            (correction_id, MemoryEventType.SUPERSEDED.value, MemoryEventType.CANCELED_CORRECTION.value,
             MemoryEventType.CORRECTION_REVERTED.value),
        )
        return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]

    def correction_dependents(self, correction_id: str, winner_id: str) -> list[MemoryEvent]:
        """Active later corrections that retire or reuse this correction's winner.

        Follow indexed references, including winner-side references on another
        target's event. Append order distinguishes corrections even at equal
        timestamps. Unrelated history and already reverted operations stay out.
        """
        rows = self._connection().execute(
            'SELECT DISTINCT e.payload FROM durable_reference_index r JOIN events e ON e.event_id=r.owner_id '
            "WHERE r.target_id=? AND r.owner_kind='event' AND e.event_type=? "
            "AND (e.record_id=? OR json_extract(e.payload, '$.metadata.winner_id')=?) "
            'AND e.rowid > (SELECT MAX(rowid) FROM events '
            "WHERE json_extract(payload, '$.metadata.correction_id')=?) "
            'AND NOT EXISTS (SELECT 1 FROM events undo '
            "WHERE json_extract(undo.payload, '$.metadata.correction_id')="
            "json_extract(e.payload, '$.metadata.correction_id') AND undo.event_type=?) "
            'ORDER BY e.rowid',
            (winner_id, MemoryEventType.SUPERSEDED.value, winner_id, winner_id, correction_id,
             MemoryEventType.CORRECTION_REVERTED.value),
        )
        return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]

    def subject_events_after_correction(
        self, record_id: str, correction_id: str, *, applied_only: bool = False,
    ) -> list[MemoryEvent]:
        """Later work in append order, including equal-clock writes."""
        phase = " AND event_type='superseded'" if applied_only else ''
        rows = self._connection().execute(
            'SELECT payload FROM events WHERE record_id=? AND rowid > '
            "(SELECT MAX(rowid) FROM events WHERE json_extract(payload,'$.metadata.correction_id')=?"
            + phase + ') ORDER BY rowid',
            (record_id, correction_id),
        )
        return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]

    def correction_reference_records(self) -> Iterable[str]:
        """Every retained body and note, including retired and unprojected rows.

        A raw substring predicate in SQL cannot cover the written-link parser's
        URL escapes and HTML entities, so every body is read; the dependency
        proof decodes those spellings before deciding which bodies to parse.
        """
        rows = self._connection().execute('SELECT payload FROM records ORDER BY id')
        yield from (str(row[0]) for row in rows)

    def correction_reference_events(self, target_id: str) -> Iterable[str]:
        """Retained event references and relevant assertion chains, in append order."""
        from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES

        event_types = sorted({event.value for event in ASSERTION_EVENT_TYPES} | {'citations_changed'})
        slots = ','.join('?' for _ in event_types)
        rows = self._connection().execute(
            'SELECT e.payload FROM events e WHERE EXISTS (SELECT 1 FROM durable_reference_index d '
            "WHERE d.owner_kind='event' AND d.owner_id=e.event_id AND d.target_id=?) "
            f'OR e.event_type IN ({slots}) OR e.reason IS NOT NULL ORDER BY e.rowid', (target_id, *event_types),
        )
        yield from (str(row[0]) for row in rows)

    def retirement_event(self, record_id: str, correction_id: str) -> MemoryEvent | None:
        """The unique indexed closing event; missing or ambiguous history proves none."""
        rows = self._connection().execute(
            "SELECT payload FROM events WHERE record_id=? AND event_type='superseded' "
            "AND json_extract(payload, '$.metadata.correction_id')=? LIMIT 2",
            (record_id, correction_id),
        ).fetchall()
        return MemoryEvent.from_dict(json.loads(rows[0][0])) if len(rows) == 1 else None

    def correction_relationships(self, record_id: str, **page):
        """Visible, uncanceled correction descriptors and exact snapshot counts."""
        from daecore.memory.canonical.correction_reads import correction_rows

        return correction_rows(self._connection(), record_id, **page)

    def replaced_memories(self, record_id: str) -> tuple[str, ...]:
        """The memories this one replaced, so a reader can tell what lies further back."""
        from daecore.memory.canonical.correction_reads import replaced_memories

        return replaced_memories(self._connection(), record_id)

    def correction_chain(self, record_id: str) -> tuple[str, ...]:
        """The other memories in this one's correction history, earlier or later."""
        from daecore.memory.canonical.correction_reads import correction_chain

        return correction_chain(self._connection(), record_id)

    def latest_transition_for_record(self, record_id: str, *, after: int = 0) -> tuple[int, MemoryEvent] | None:
        """Last correction, inverse or adoption touching a record, by append order.

        The subject index covers a record's own transitions. The reference index
        covers a reused winner or a readoption terminal without duplicating the
        event's subject inside its metadata. Both candidates use one snapshot.
        """
        event_types = (MemoryEventType.SUPERSEDED.value, MemoryEventType.CORRECTION_REVERTED.value,
                       MemoryEventType.READOPTED.value)
        transition = ("e.event_type IN (?, ?, ?) AND (e.event_type='readopted' "
                      "OR json_extract(e.payload, '$.metadata.correction_id') IS NOT NULL)")
        row = self._connection().execute(
            'WITH subject AS (SELECT e.rowid AS position, e.payload FROM events e '
            f'WHERE e.record_id=? AND {transition} AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1), '
            'related AS (SELECT e.rowid AS position, e.payload FROM durable_reference_index r '
            'JOIN events e ON e.event_id=r.owner_id '
            f"WHERE r.target_id=? AND r.owner_kind='event' AND {transition} "
            "AND (json_extract(e.payload, '$.metadata.winner_id')=? "
            "OR (e.event_type='readopted' AND json_extract(e.payload, '$.metadata.path[#-1].id')=?)) "
            'AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1) '
            'SELECT position,payload FROM (SELECT * FROM subject UNION ALL SELECT * FROM related) '
            'ORDER BY position DESC LIMIT 1',
            (record_id, *event_types, after, record_id, *event_types, record_id, record_id, after),
        ).fetchone()
        return (int(row[0]), MemoryEvent.from_dict(json.loads(row[1]))) if row is not None else None

    def subject_events_for_records(
        self, record_ids: Iterable[str],
    ) -> dict[str, list[MemoryEvent]]:
        """Events whose SUBJECT is any of ``record_ids``, grouped by record.

        One index-served read for the whole set, in event order per record.
        Lifecycle, correction, inspection, and composed recall all use this
        one bounded path; no payload scan is needed. Every requested id is a
        key, so a record with no events maps to an empty list.
        """
        ids = list(dict.fromkeys(record_ids))
        events: dict[str, list[MemoryEvent]] = {record_id: [] for record_id in ids}
        if not ids:
            return events
        conn = self._connection()
        placeholders = ','.join('?' * len(ids))
        for row in conn.execute(
            'SELECT record_id, payload FROM events '
            f'WHERE record_id IN ({placeholders}) ORDER BY rowid ASC',
            ids,
        ).fetchall():
            try:
                event = MemoryEvent.from_dict(json.loads(row['payload']))
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise MemoryStoreIntegrityError(
                    f"the event history of {row['record_id']} is unreadable"
                ) from exc
            events[str(row['record_id'])].append(event)
        return events

    def subject_events_for_record(self, record_id: str) -> list[MemoryEvent]:
        """Events whose SUBJECT is ``record_id`` — fully index-served."""
        return self.subject_events_for_records([record_id])[record_id]

    def incoming_citation_candidates(self, target_id: str, *, document, moved, after, limit, consent, history):
        from daecore.memory.canonical.citation_index import incoming_candidates
        from daecore.memory.policy import canonical_selection_sql

        return incoming_candidates(
            self._connection(), target_id, document=document, moved=moved, after=after, limit=limit,
            selection=canonical_selection_sql(consent, current=not history),
        )

    def reason_citation_candidates(self, holder_id: str, *, after, limit, consent, history):
        from daecore.memory.canonical.citation_index import reason_candidates
        from daecore.memory.policy import canonical_selection_sql

        return reason_candidates(self._connection(), holder_id, after=after, limit=limit,
                                 selection=canonical_selection_sql(consent, current=not history))

    def get_event(self, event_id: str) -> MemoryEvent | None:
        """Read one indexed citation owner, never its subject's entire history."""
        row = self._connection().execute('SELECT payload FROM events WHERE event_id=?', (event_id,)).fetchone()
        if row is None:
            return None
        try:
            return MemoryEvent.from_dict(json.loads(row['payload']))
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise MemoryStoreIntegrityError(f'citation event {event_id!r} is unreadable') from exc

    def replacement_details(self, retired_id: str, winner_id: str, correction_id: str | None) -> dict:
        """Distinguish correction, later adoption and erasure-preserved routing."""
        from daecore.memory.records.correction_occurrences import correction_mode
        from daecore.memory.records.succession import erasure_succession

        adoption = self._connection().execute(
            "SELECT e.event_id FROM events e JOIN record_queries p ON p.id=? "
            "WHERE e.event_type='readopted' AND e.record_id=? AND p.superseded_by=e.record_id "
            "AND p.closed_by IS ? "
            "AND json_extract(e.payload,'$.metadata.path[#-1].id')=p.id "
            "AND json_extract(e.payload,'$.metadata.path[#-1].incarnation_id')=p.incarnation_id "
            "AND json_extract(e.payload,'$.metadata.path[#-1].closed_by') IS p.closed_by "
            "AND json_extract(e.payload,'$.metadata.path[#-1].invalid_at')=p.invalid_at "
            'ORDER BY e.rowid DESC LIMIT 1', (retired_id, winner_id, correction_id),
        ).fetchone()
        if adoption is not None:
            return {'adoption_event_id': str(adoption[0])}
        row = self._connection().execute(
            "SELECT json_extract(payload, '$.metadata') FROM events "
            "WHERE record_id=? AND event_type='superseded' "
            "AND json_extract(payload, '$.metadata.correction_id')=? "
            'LIMIT 1',
            (retired_id, correction_id),
        ).fetchone()
        if row is None:
            raise MemoryStoreIntegrityError('the standing replacement has no matching correction event')
        metadata = json.loads(row[0])
        route = erasure_succession(metadata)
        if route is not None and route.target_id == winner_id:
            return {'erasure': True}
        if metadata.get('winner_id') != winner_id:
            raise MemoryStoreIntegrityError('the standing replacement disagrees with its history')
        return {'correction': correction_mode(metadata)}


__all__ = ['HistoryReads']
