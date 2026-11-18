"""Every read of retained events; correction history is read through ``correction_reads``."""
from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from daecore.memory.canonical import correction_reads
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.operations import Transition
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
        """Correction ids matching a prefix among visible owned history."""
        return correction_reads.matching_correction_ids(self._connection(), prefix, limit=limit)

    def undone_effects(self, memory_ids):
        return correction_reads.undone_effects(self._connection(), memory_ids)

    def undone_effects_for_record(self, record_id):
        return self.undone_effects((record_id,))[record_id]

    def correction_events(self, correction_id: str) -> list[MemoryEvent]:
        """The operation's applied, canceled and undo facts, in append order."""
        return correction_reads.correction_events(self._connection(), correction_id)

    def correction_history(self, correction_id: str) -> correction_reads.CorrectionRecord:
        """One correction's retained history, for typed questions about it."""
        return correction_reads.correction_history(self._connection(), correction_id)

    def readoption(self, event_id):
        """The decision recorded by this readoption entry, including its assertion and its reviewed path."""
        from daecore.memory.canonical.correction_rows import read_operation
        from daecore.memory.records.correction_history.contracts import CorrectionHistoryError

        stored = read_operation(self._connection(), event_id)
        if stored is None or stored.assessment.operation.kind != 'readopt':
            raise CorrectionHistoryError('the readoption entry has no recorded decision')
        return stored.assessment.operation

    def corrections_named_by(self, events):
        """The corrections the supplied entries belong to, in encounter order."""
        ids = [event.event_id for event in events]
        held = correction_reads.held_entries(self._connection(), ids)
        return [held[identity].correction_id for identity in ids if identity in held]

    def timeline_participants(self, events):
        return correction_reads.timeline_participants(self._connection(), events)

    def retirement_conflicts(self, memory_ids):
        """Compare the retained correction component with the memories it governs in this snapshot."""
        from daecore.memory.canonical.correction_integrity import check_retirements

        check = check_retirements(self._connection(), memory_ids)
        return check.conflicts | check.drift.keys()

    def correction_dependents(self, correction_id: str, winner_id: str) -> list[str]:
        """Active later corrections that retire or reuse this correction's winner, by id."""
        return correction_reads.correction_dependents(self._connection(), correction_id, winner_id)

    def subject_events_after_correction(
        self, record_id: str, correction_id: str, *, applied_only: bool = False,
    ) -> list[MemoryEvent]:
        """Later work in append order, including equal-clock writes."""
        return correction_reads.subject_events_after_correction(
            self._connection(), record_id, correction_id, applied_only=applied_only)

    def reference_candidates(self, target_id: str):
        """Find records, events and correction decisions that may depend on ``target_id``.

        The index finds exact structural references and possible written links. The caller
        parses the text to resolve abbreviations. Include assertion and citation events for
        matching records because they can reaffirm an existing reference without spelling it.
        Pair each decision's references with a surviving participant so the caller can report
        a dependency even after the entry that first described it has been forgotten.
        """
        from daecore.evidence_identity import MINIMUM_LOOKUP_LENGTH
        from daecore.memory.canonical.correction_references import named_by
        from daecore.memory.canonical.correction_row_data import read_rows_by_key
        from daecore.memory.canonical.correction_winners import replacements_of
        from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES

        conn = self._connection()
        linked = replacements_of(conn, (target_id,))
        prefix, _, body = target_id.partition('_')
        # Each arm starts from the target's own index entries; without the named index a filter on the owner's
        # kind makes the planner read every entry of that kind.
        owners = ('owners AS (SELECT owner_kind, owner_id FROM durable_reference_index '
                  'INDEXED BY idx_durable_reference_target WHERE target_id=:target '
                  'UNION SELECT owner_kind, owner_id FROM durable_reference_index '
                  "INDEXED BY idx_durable_reference_target WHERE owner='written' "
                  'AND target_id >= :shortest AND target_id < :beyond '
                  "UNION SELECT 'record',value FROM json_each(:linked))")
        # Every spelling that starts with the shortest lookup sorts before the same text followed by 'g',
        # which follows every hexadecimal digit.
        shortest = f'{prefix}_{body[:MINIMUM_LOOKUP_LENGTH]}'
        found = {'target': target_id, 'shortest': shortest, 'beyond': shortest + 'g', 'linked': json.dumps(sorted(linked))}
        records = [(str(row[0]), row[1] in linked) for row in conn.execute(
            f'WITH {owners} SELECT document,id FROM records '
            "WHERE id IN (SELECT owner_id FROM owners WHERE owner_kind='record') ORDER BY id", found)]
        relying = ', '.join(f"'{kind}'" for kind in sorted(
            {event.value for event in ASSERTION_EVENT_TYPES} | {MemoryEventType.CITATIONS_CHANGED.value}))
        events = [str(row[0]) for row in conn.execute(
            f'WITH {owners}, '
            "named AS (SELECT owner_id AS event_id FROM owners WHERE owner_kind='event'), "
            "holders AS (SELECT owner_id AS record_id FROM owners WHERE owner_kind='record' "
            'UNION SELECT e.record_id FROM named n CROSS JOIN events e ON e.event_id=n.event_id) '
            'SELECT payload FROM events WHERE rowid IN ('
            'SELECT e.rowid FROM named n CROSS JOIN events e ON e.event_id=n.event_id '
            # The few holders first, each reading its own entries by index, not every entry in the store.
            f'UNION SELECT e.rowid FROM holders h CROSS JOIN events e ON e.record_id=h.record_id AND e.event_type IN ({relying})'
            ') ORDER BY rowid', found)]
        decisions = []
        for (key,) in conn.execute(f"WITH {owners} SELECT owner_id FROM owners WHERE owner_kind='operation'", found):
            rows = read_rows_by_key(conn, int(key), entries=True)
            if rows is None:
                raise MemoryStoreIntegrityError('a reference names an absent correction decision')
            survivor = next((slot['memory_id'] for slot in rows.slots if slot['memory_id'] is not None), None)
            decisions.extend((holder, survivor) for holder in named_by(rows))
        return records, events, decisions

    def canceled_correction_ids(self) -> list[str]:
        """Every correction that was undone, the only ones whose effects an undo proof passes over."""
        return correction_reads.canceled_correction_ids(self._connection())

    def closing_transition(self, record_id: str, correction_id: str) -> Transition | None:
        """The unique indexed step that retired this memory; missing or ambiguous history proves none."""
        return correction_reads.closing_transition(self._connection(), record_id, correction_id)

    def correction_relationships(self, record_id: str, **page):
        """Visible, uncanceled correction descriptors and exact snapshot counts."""
        return correction_reads.correction_rows(self._connection(), record_id, **page)

    def forgotten_predecessors(self, record_id: str, *, component: bool = False):
        return correction_reads.forgotten_predecessors(self._connection(), record_id, component=component)

    def replaced_memories(self, record_id: str) -> tuple[str, ...]:
        """The memories this one replaced, so a reader can tell what lies further back."""
        return correction_reads.replaced_memories(self._connection(), record_id)

    def replacement_relationship(self, record_id: str):
        """The closing relationship, without a presentation page's truncation."""
        return correction_reads.replacement_relationship(self._connection(), record_id)

    def replacement_component(self, record_id: str) -> tuple[str, ...]:
        """The visible graph component, without connecting hidden merge winners."""
        return correction_reads.replacement_component(self._connection(), record_id)

    def correction_chain(self, record_id: str) -> tuple[str, ...]:
        """The other memories in this one's correction history, earlier or later."""
        return correction_reads.correction_chain(self._connection(), record_id)

    def latest_transition_for_record(self, record_id: str, *, after: int = 0) -> Transition | None:
        """Last correction, inverse or adoption touching a record, by append order, with its position."""
        return correction_reads.latest_transition(self._connection(), record_id, after=after)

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
