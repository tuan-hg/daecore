"""Every read of retained events and the correction history they record."""
from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.operations import (
    CorrectionHistory,
    Transition,
    transition,
)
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

    def matching_correction_ids(self, prefix: str, *, limit: int) -> list[str]:
        """Correction ids matching a prefix among visible owned history.

        Match in the event index, excluding held or erased subjects before
        deduplication and the limit. A merge's events name one correction,
        and an undone one can keep its undo alone, on its replacement.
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
            "AND json_extract(payload, '$.metadata.correction_id') < ? AND event_type IN (?, ?, ?) "
            f'AND EXISTS (SELECT 1 FROM record_queries r WHERE r.id = events.record_id AND {eligible}) '
            'ORDER BY correction_id LIMIT ?',
            (prefix, upper, MemoryEventType.SUPERSEDED.value, MemoryEventType.CANCELED_CORRECTION.value,
             MemoryEventType.CORRECTION_REVERTED.value, *parameters, limit),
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

    def correction_history(self, correction_id: str) -> CorrectionHistory:
        """One correction's retained history, for typed questions about it."""
        return CorrectionHistory(correction_id, self.correction_events(correction_id))

    def correction_dependents(self, correction_id: str, winner_id: str) -> list[str]:
        """Active later corrections that retire or reuse this correction's winner, by id.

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
        return [MemoryEvent.from_dict(json.loads(row[0])).metadata['correction_id'] for row in rows]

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

    def reference_candidates(self, target_id: str) -> tuple[list[str], list[str]]:
        """The stored records and events that can rely on ``target_id``: records by id, events in append order.

        The reference index names every record and event whose structure
        names the memory, and every one whose text spells an ID beginning with
        its first eight digits, the shortest lookup the link parser accepts;
        the proof parses that text to decide. The assertion and citation events
        of the records found come too: an assertion relies on what its record
        names, and a citation event can reassert an edge to the memory without
        naming it.
        """
        from daecore.evidence_identity import MINIMUM_LOOKUP_LENGTH
        from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES

        prefix, _, body = target_id.partition('_')
        owners = ('owners AS (SELECT owner_kind, owner_id FROM durable_reference_index WHERE target_id=:target '
                  "UNION SELECT owner_kind, owner_id FROM durable_reference_index WHERE owner='written' "
                  'AND target_id >= :shortest AND target_id < :beyond)')
        # Every spelling that starts with the shortest lookup sorts before the same text followed by 'g',
        # which follows every hexadecimal digit.
        shortest = f'{prefix}_{body[:MINIMUM_LOOKUP_LENGTH]}'
        found = {'target': target_id, 'shortest': shortest, 'beyond': shortest + 'g'}
        conn = self._connection()
        records = [str(row[0]) for row in conn.execute(
            f'WITH {owners} SELECT payload FROM records '
            "WHERE id IN (SELECT owner_id FROM owners WHERE owner_kind='record') ORDER BY id", found)]
        relying = ', '.join(f"'{kind}'" for kind in sorted(
            {event.value for event in ASSERTION_EVENT_TYPES} | {MemoryEventType.CITATIONS_CHANGED.value}))
        events = [str(row[0]) for row in conn.execute(
            f'WITH {owners}, '
            "named AS (SELECT owner_id AS event_id FROM owners WHERE owner_kind='event'), "
            "holders AS (SELECT owner_id AS record_id FROM owners WHERE owner_kind='record' "
            'UNION SELECT e.record_id FROM named n JOIN events e ON e.event_id=n.event_id) '
            'SELECT payload FROM events WHERE rowid IN ('
            'SELECT e.rowid FROM named n JOIN events e ON e.event_id=n.event_id '
            f'UNION SELECT e.rowid FROM holders h JOIN events e ON e.record_id=h.record_id AND e.event_type IN ({relying})'
            ') ORDER BY rowid', found)]
        return records, events

    def canceled_correction_ids(self) -> list[str]:
        """Every correction that was undone, the only ones whose effects an undo proof passes over."""
        return [str(row[0]) for row in self._connection().execute(
            "SELECT DISTINCT json_extract(payload, '$.metadata.correction_id') FROM events "
            'WHERE event_type IN (?, ?) ORDER BY 1',
            (MemoryEventType.CORRECTION_REVERTED.value, MemoryEventType.CANCELED_CORRECTION.value),
        ) if row[0] is not None]

    def closing_transition(self, record_id: str, correction_id: str) -> Transition | None:
        """The unique indexed step that retired this memory; missing or ambiguous history proves none."""
        rows = self._connection().execute(
            "SELECT payload FROM events WHERE record_id=? AND event_type='superseded' "
            "AND json_extract(payload, '$.metadata.correction_id')=? LIMIT 2",
            (record_id, correction_id),
        ).fetchall()
        return transition(MemoryEvent.from_dict(json.loads(rows[0][0]))) if len(rows) == 1 else None

    def correction_relationships(self, record_id: str, **page):
        """Visible, uncanceled correction descriptors and exact snapshot counts."""
        from daecore.memory.canonical.correction_reads import correction_rows

        return correction_rows(self._connection(), record_id, **page)

    def replaced_memories(self, record_id: str) -> tuple[str, ...]:
        """The memories this one replaced, so a reader can tell what lies further back."""
        from daecore.memory.canonical.correction_reads import replaced_memories

        return replaced_memories(self._connection(), record_id)

    def replacement_relationship(self, record_id: str):
        """The closing relationship, without a presentation page's truncation."""
        from daecore.memory.canonical.correction_reads import replacement_relationship

        return replacement_relationship(self._connection(), record_id)

    def replacement_component(self, record_id: str) -> tuple[str, ...]:
        """The visible graph component, without connecting hidden merge winners."""
        from daecore.memory.canonical.correction_reads import replacement_component

        return replacement_component(self._connection(), record_id)

    def correction_chain(self, record_id: str) -> tuple[str, ...]:
        """The other memories in this one's correction history, earlier or later."""
        from daecore.memory.canonical.correction_reads import correction_chain

        return correction_chain(self._connection(), record_id)

    def latest_transition_for_record(self, record_id: str, *, after: int = 0) -> Transition | None:
        """Last correction, inverse or adoption touching a record, by append order, with its position.

        The subject index covers a record's own transitions. The reference index
        covers a reused winner or a readoption terminal without duplicating the
        event's subject inside its metadata. Both candidates use one snapshot.
        """
        event_types = (MemoryEventType.SUPERSEDED.value, MemoryEventType.CORRECTION_REVERTED.value,
                       MemoryEventType.READOPTED.value)
        steps = ("e.event_type IN (?, ?, ?) AND (e.event_type='readopted' "
                 "OR json_extract(e.payload, '$.metadata.correction_id') IS NOT NULL)")
        row = self._connection().execute(
            'WITH subject AS (SELECT e.rowid AS position, e.payload FROM events e '
            f'WHERE e.record_id=? AND {steps} AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1), '
            'related AS (SELECT e.rowid AS position, e.payload FROM durable_reference_index r '
            'JOIN events e ON e.event_id=r.owner_id '
            f"WHERE r.target_id=? AND r.owner_kind='event' AND {steps} "
            "AND (json_extract(e.payload, '$.metadata.winner_id')=? "
            "OR (e.event_type='readopted' AND json_extract(e.payload, '$.metadata.path[#-1].id')=?)) "
            'AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1) '
            'SELECT position,payload FROM (SELECT * FROM subject UNION ALL SELECT * FROM related) '
            'ORDER BY position DESC LIMIT 1',
            (record_id, *event_types, after, record_id, *event_types, record_id, record_id, after),
        ).fetchone()
        return transition(MemoryEvent.from_dict(json.loads(row[1])), int(row[0])) if row is not None else None

    def subject_events_for_records(
        self, record_ids: Iterable[str], *, event_types=None,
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
        selection, parameters = '', ids
        if event_types is not None:
            kinds = tuple(kind.value for kind in event_types)
            selection = f' AND event_type IN ({",".join("?" for _ in kinds)})'
            parameters = [*ids, *kinds]
        for row in conn.execute(
            'SELECT record_id, payload FROM events '
            f'WHERE record_id IN ({placeholders}){selection} ORDER BY rowid ASC',
            parameters,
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


__all__ = ['HistoryReads']
