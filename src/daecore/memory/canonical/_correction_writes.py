"""Commit corrections and their undo."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from daecore.memory.canonical import (
    _erasure,
    _rows,
)
from daecore.memory.canonical._store_writes import StoreWrites, requires_store_effect
from daecore.memory.canonical.correction import winners as correction_winners
from daecore.memory.canonical.correction.integrity import verified_retirement_write
from daecore.memory.canonical.correction.rows import (
    Position,
    write_operation,
    write_undo,
)
from daecore.memory.canonical.errors import CancellationRecoveryPending
from daecore.memory.canonical.query_projection import refresh_retirement_activity
from daecore.memory.canonical.reference_index import rebuild_reference_index
from daecore.memory.canonical.retry_outcomes import (
    current_invocation,
    mutation_transaction,
    mutation_writer,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.operations.contract import Effect

if TYPE_CHECKING:
    from daecore.memory.records.correction_history.recording import PreparedRecording


class CorrectionWrites(StoreWrites):
    """Commit one correction, or undo one, with the history it leaves."""

    @requires_store_effect(Effect.MUTATE)
    def commit_correction(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        enqueue_projection: bool = True,
        expected_revisions: dict[str, str] | None = None,
        revision_ids: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Atomically persist one transaction of changed records and their entries.

        Annotation changes canonical metadata only, so its caller disables
        extra projection work. Text and eligibility changes always queue their
        projection, even when the caller disables an explicit one. A
        correction or readoption commits through :meth:`commit_operation`
        instead.
        """
        return self._commit_changes(records, events, enqueue_projection=enqueue_projection,
                                    expected_revisions=expected_revisions, revision_ids=revision_ids)

    @requires_store_effect(Effect.MUTATE)
    def commit_operation(
        self,
        records: list[MemoryRecord],
        recording: PreparedRecording,
        *,
        expected_revisions: dict[str, str] | None = None,
        revision_ids: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Atomically persist one correction or readoption: the records it changed and the entries it writes."""
        return self._commit_changes(records, list(recording.entries), enqueue_projection=True,
                                    expected_revisions=expected_revisions, revision_ids=revision_ids,
                                    operation=recording.operation)

    def _commit_changes(self, records, events, *, enqueue_projection, expected_revisions, revision_ids, operation=None):
        participants = None if operation is None else {
            part.known_id for part in operation.participants if part.known_id is not None}
        with mutation_transaction(self, records, events, expected_revisions=expected_revisions,
                                  decision_participants=participants) as conn:
            if operation is not None:
                previous_winners = correction_winners.capture(conn, (record.id for record in records))
            for record in records:
                _rows.upsert_record(conn, record, force_projection=enqueue_projection)
            _rows.insert_events(conn, events)
            if operation is not None:
                first = conn.execute('SELECT rowid FROM events WHERE event_id=?', (events[0].event_id,)).fetchone()[0]
                if invocation := current_invocation(self):
                    operation = replace(operation, attribution=invocation.attribute_writer(operation.attribution))
                key = write_operation(conn, operation, position=Position(first))
                if invocation is not None:
                    invocation.references.update(row[0] for row in conn.execute(
                        "SELECT target_id FROM durable_reference_index WHERE owner_kind='operation' AND owner_id=? "
                        "AND owner='structure'", (str(key),)))
                refresh_retirement_activity(conn, (key,))
                correction_winners.publish(conn, previous_winners)
            from daecore.memory.canonical._revisions import receipt_revisions

            revisions = receipt_revisions(conn, revision_ids)
        return revisions

    @requires_store_effect(Effect.MUTATE)
    def commit_cancellation(self, prepare, admit, complete):
        """Validate and stage a full inverse before sealing irreversible authority.

        The domain preparation runs inside the actual writer snapshot. The
        existing erasure owner removes only the proved exact instance. Authority
        is committed before the canonical action and its invocation receipt;
        any failure after that boundary requires forward recovery.
        """
        generation = None
        committed = False
        decision = None
        invocation = current_invocation(self)
        try:
            with mutation_writer(self) as writer:
                decision, records, events, removals, result = prepare()
                participants = {ref.record_id for ref in decision.references if ref.record_id is not None}
                with verified_retirement_write(writer.connection, participants, invocation=invocation, rebind=True):
                    previous_winners = correction_winners.capture(writer.connection, (record.id for record in records))
                    writer.set_changes(records, events)
                    for record in records:
                        _rows.upsert_record(writer.connection, record, force_projection=True)
                    _rows.insert_events(writer.connection, events)
                    _erasure.minimize_cancellation(writer.connection, decision)
                    rebuild_reference_index(writer.connection)
                    erasure = _erasure.prepare(writer.connection, removals)
                    from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION

                    erasure = replace(erasure, admitted_successions=tuple(
                        (pair, UNAVAILABLE_SUCCESSION) for pair in erasure.targets))
                    counts = _erasure.apply(writer.connection, erasure, erasure_generation=None)
                    attribution = invocation.attribute_writer(decision.attribution) if invocation else decision.attribution
                    write_undo(writer.connection, decision, events, attribution=attribution)
                    correction_winners.publish(writer.connection, previous_winners)
                from daecore.testing.crashpoints import crashpoint

                crashpoint('correction-cancel-before-intent')
                generation = admit(decision)
                if invocation is not None:
                    invocation.retain_cancellation(decision.correction_id, generation, complete)
                crashpoint('correction-cancel-intent-committed')
                _erasure.advance_generation(writer.connection, generation)
                from daecore.memory.canonical._revisions import receipt_revisions

                result['memory_revisions'] = receipt_revisions(writer.connection, tuple(record.id for record in records))
                result['removed_count'] = counts.records_deleted
                crashpoint('correction-cancel-before-canonical-commit')
            if invocation is None:
                committed = True
                crashpoint('correction-cancel-canonical-committed')
                try:
                    complete()
                except Exception:  # noqa: BLE001 - a committed cancellation cannot become a failed write
                    result['completion_pending'] = True
            return result
        except Exception as exc:
            if generation is not None and not committed:
                raise CancellationRecoveryPending(decision.correction_id, generation) from exc
            raise
