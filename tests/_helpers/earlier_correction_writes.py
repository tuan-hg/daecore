"""Capture write inputs in the earlier event format for an independent reader of the same synthetic history."""
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace

from daecore.memory.canonical.reference_cleanup import indexed_reference_rows, scrub_event_fields
from daecore.memory.records.contracts import MemoryEventType as Kind
from tests._helpers import earlier_correction_entries as earlier
from tests._helpers.earlier_correction_erasure import redact_erased_entry
from tests._helpers.historical_memory_event import HistoricalEvent


class EarlierWrites:
    def __init__(self):
        self.entries = {}

    def observe(self, database, monkeypatch):
        operation, cancel = database.commit_operation, database.commit_cancellation

        def write(records, recording, **options):
            self.operation(recording)
            return operation(records, recording, **options)

        def cancellation(prepare, admit, complete):
            def capture():
                prepared = prepare()
                self.undo(prepared)
                return prepared
            return cancel(capture, admit, complete)

        monkeypatch.setattr(database, 'commit_operation', write)
        monkeypatch.setattr(database, 'commit_cancellation', cancellation)

    def operation(self, recording):
        decision = recording.operation
        if decision.kind == 'readopt':
            event = HistoricalEvent.from_current(recording.entries[0])
            event.reason = decision.reason
            event.metadata = {**decision.attribution, 'assertion': deepcopy(decision.assertion),
                              'path': [{'id': slot.memory_id, 'incarnation_id': slot.incarnation_id,
                                        **deepcopy(slot.preimage)} for slot in decision.path]}
            self.entries[event.event_id] = event
            return
        assertions, citations = [], []
        for current in recording.entries:
            if current.event_id in decision.ownership.owned_event_ids:
                event = HistoricalEvent.from_current(current)
                if event.event_type is Kind.REAFFIRMED:
                    event.metadata['correction_id'] = decision.public_id
                    assertions.append(event)
                else:
                    citations.append(event)
        for event in earlier.correction_entries(decision, assertions=assertions, citation_effects=citations):
            self.entries[event.event_id] = event

    def undo(self, prepared):
        decision, records, appended, removals, _receipt = prepared
        anchor = self.entries[decision.header_id]
        refs = decision.reference_map
        winner = refs[decision.winner.commitment].record_id if decision.winner else None
        binding = earlier.UndoBinding(decision.correction_id, decision.header_id, anchor.record_id, decision.mode,
                                      decision.commitment, decision.attribution, anchor.created_at)
        records = {record.id: record for record in records}
        effects = [self.entries[identity] for identity in decision.owned_event_ids]
        inverses = []
        for current in appended:
            event = HistoricalEvent.from_current(current)
            binding = replace(binding, at=event.created_at)
            if event.event_type is Kind.CORRECTION_REVERTED:
                if event.record_id == winner:
                    event = earlier.replacement_undo_entry(
                        binding, records[winner], event_id=event.event_id, disposition=decision.winner_disposition,
                        canceled_assertions=[e.event_id for e in effects if e.event_type is Kind.REAFFIRMED],
                        canceled_citations=[e.event_id for e in effects if e.event_type is Kind.CITATIONS_CHANGED])
                else:
                    event = earlier.target_undo_entry(binding, records[event.record_id], event_id=event.event_id,
                                                      replacement_id=winner)
            inverses.append(event)
        earlier.record_inverse_effects(inverses)
        self.entries.update({e.event_id: e for e in inverses})
        for part in decision.targets:
            event = self.entries[part.event_id]
            self.entries[event.event_id] = earlier.canceled_target_entry(
                event, commitment=decision.commitment, canceled_at=decision.canceled_at)
        if removals:
            for event in self.entries.values():
                original = deepcopy(event.metadata)
                scrub_event_fields(event, set(removals))
                event.metadata = redact_erased_entry(event.event_type.value, original, event.metadata,
                                                     set(removals), excluded_instances=removals.items())

    def timeline(self, current):
        entries = []
        for event in current:
            retained = self.entries.get(event.event_id)
            if retained is None:
                retained = HistoricalEvent.from_current(event)
            elif retained.event_type is not event.event_type:
                # Some fixtures explicitly reproduce an older undo that left the retirement notice in place.
                retained = replace(retained, event_type=event.event_type)
            entries.append(retained)
        return entries

    @contextmanager
    def documents(self, conn, events):
        """Let the independent SQL reader see the earlier documents and their own reference index."""
        conn.execute('SAVEPOINT earlier_documents')
        try:
            conn.execute("CREATE INDEX idx_events_winner ON events(event_type,json_extract(payload,'$.metadata.winner_id'),record_id)")
            conn.execute("CREATE INDEX idx_events_correction ON events(json_extract(payload,'$.metadata.correction_id'),event_type,record_id)")
            for event in events:
                payload = event.to_dict()
                conn.execute('UPDATE events SET payload=?,reason=? WHERE event_id=?',
                             (json.dumps(payload), event.reason, event.event_id))
                conn.executemany('INSERT OR IGNORE INTO durable_reference_index'
                                 '(owner_kind,owner_id,owner,target_id,target_incarnation_id) VALUES (?,?,?,?,?)',
                                 [('event', event.event_id, *row) for row in indexed_reference_rows(payload, event=True)])
            yield
        finally:
            conn.execute('ROLLBACK TO earlier_documents')
            conn.execute('RELEASE earlier_documents')
