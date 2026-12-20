"""The encrypted database that holds canonical memory.

This module completes write transactions. Everything else has its own owner and
works through the same connection: admission and read snapshots in
``connections``, and record and history queries in ``_record_reads`` and
``_history_reads``, all of which the class inherits; holds in ``record_holds``;
the reference index in ``reference_index``; and each feature's rows in its
private module.

``commit_record_events(records, events)`` is the one ordinary memory
mutation: records, their typed events and projection obligations in a single
transaction. The specialized atomic transactions (remember, correction, delivery
return recording, mirror reconciliation, native-mirror removal, permanent
erasure, continuity-transfer publication) each touch additional tables or carry
their own idempotency and recovery contract.

There is no general whole-table record or event writer: a semantic
record change commits its history event in the same transaction.

The database serializes every record, event, and edge as its canonical
``to_dict()`` JSON form. Explicit current-schema columns support indexed
queries without parsing the payload; ``from_dict`` remains the single
rehydration boundary.

Lock semantics: the SQLCipher database has its own SQLite WAL coordinator,
but the operator-facing ``MemoryStoreLockTimeout`` / ``MemoryStoreWriteError``
exceptions remain authoritative — :class:`MemoryStore._locked` is the
mutex callers acquire around multi-write transactions (erasure execution,
multi-record activation). The database does not duplicate that lock; it
delegates to the store-level lock and lets SQLite WAL handle low-level
serialization.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from functools import wraps
from typing import TYPE_CHECKING, Any

from daecore.memory.canonical import (
    _erasure,
    _facet_labels,
    _imported_files,
    _mirrors,
    _name_history,
    _projection,
    _returns,
    _rows,
    _transfer,
    word_index,
)
from daecore.memory.canonical._erasure import ErasureCommitCounts
from daecore.memory.canonical._facet_labels import StoredLabel
from daecore.memory.canonical.connections import StoreConnections
from daecore.memory.canonical.correction import winners as correction_winners
from daecore.memory.canonical.correction.integrity import verified_retirement_write
from daecore.memory.canonical.correction.rows import (
    Position,
    bind_closing_operations,
    write_operation,
    write_undo,
)
from daecore.memory.canonical.erasure_ledger import (
    ErasurePermission,
)
from daecore.memory.canonical.errors import (
    CancellationRecoveryPending,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.query_projection import refresh_retirement_activity
from daecore.memory.canonical.reference_index import (
    rebuild_reference_index,
)
from daecore.memory.canonical.retry_outcomes import (
    current_invocation,
    mutation_transaction,
    mutation_writer,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    ProjectionObligation,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.database import EncryptedDbUnavailable

if TYPE_CHECKING:
    from daecore.memory.records.correction_history.recording import PreparedRecording

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


def _requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            self.finish_check()
            return method(self, *args, **kwargs)

        return guarded

    return decorate


class CanonicalDatabase(StoreConnections):
    """The canonical generated-memory database.

    The high-level :class:`MemoryStore` resolves the canonical directory and
    key before construction. The SQLCipher connection opens lazily on first
    use after the active-filesystem guard runs.

    Durable assurance events live in the installation-wide encrypted
    assurance ledger, separate from this installation-wide memory database.
    """

    def project_view(self, registry):
        from daecore.memory.canonical.project_links import project_view

        if self._pooled_admission is not None:
            return project_view(self._connection(), registry)
        with self.query_snapshot() as reader:
            return reader.project_view(registry)

    @_requires_store_effect(Effect.MUTATE)
    def update_project(self, registry, descriptor, *, removed=False, accepted=()):
        from daecore.memory.canonical.project_links import update_local

        with self._worker_transaction() as conn:
            update_local(conn, registry, descriptor, removed=removed, accepted=accepted)

    @_requires_store_effect(Effect.MUTATE)
    def rotate_publication_epoch(self, *, registered_projects=None, missing_descriptors=()) -> None:
        """Retire old edit handles when a fenced replacement becomes publishable."""
        from daecore.memory.canonical._revisions import rotate_publication_epoch

        with mutation_transaction(self, [], []) as conn:
            rotate_publication_epoch(conn)
            if registered_projects is not None:
                from daecore.memory.canonical.project_links import reconcile_restored_projects

                reconcile_restored_projects(conn, registered_projects, missing_descriptors)



    @_requires_store_effect(Effect.MUTATE)
    def commit_remember(
        self,
        record: MemoryRecord,
        event: MemoryEvent,
        *,
        extra_events: tuple[MemoryEvent, ...] | list[MemoryEvent] = (),
    ) -> str:
        """Atomically persist a remember result and its projection obligation.

        ``extra_events`` are further events the same write minted, such as
        the citation change that accompanies a creation; they land in the
        same transaction or not at all.
        """
        with mutation_transaction(self, [record], [event, *extra_events]) as conn:
            _rows.upsert_record(conn, record, force_projection=True)
            _rows.insert_event(conn, event)
            for extra in extra_events:
                _rows.insert_event(conn, extra)
            from daecore.memory.canonical._revisions import receipt_revisions

            revision = receipt_revisions(conn, (record.id,))[record.id]
        return revision

    @_requires_store_effect(Effect.MUTATE)
    def commit_record_events(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        expected_revisions: dict[str, str] | None = None,
        revision_ids: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Commit record changes and their typed history events together.

        The one ordinary-mutation transaction: every changed record, its
        typed events, and one coalesced
        projection obligation per changed record land in a single
        ``BEGIN IMMEDIATE`` or none of them do. The caller supplies
        already-validated domain objects; row encoding, statement order,
        projection coalescing, and rollback stay here.

        Invariants, checked before the transaction opens:

        - the record batch is non-empty and record ids are unique;
        - every changed record carries at least one typed event; and
        - every event names a record in the same batch.

        A held record raises
        rather than being silently skipped, matching :meth:`commit_remember`.
        """

        by_id = {record.id: record for record in records}
        if not records:
            raise ValueError('record event commit requires at least one record')
        if len(by_id) != len(records):
            raise ValueError('record event commit contains duplicate record ids')
        evented = {event.record_id for event in events}
        missing = sorted(evented - set(by_id))
        if missing:
            raise ValueError(
                'record event commit lacks changed record(s): ' + ', '.join(missing)
            )
        uneventful = sorted(set(by_id) - evented)
        if uneventful:
            raise ValueError(
                'record event commit lacks history event(s) for: '
                + ', '.join(uneventful)
            )
        with mutation_transaction(self, records, events, expected_revisions=expected_revisions) as conn:
            for record in records:
                _rows.upsert_record(conn, record, force_projection=True)
            _rows.insert_events(conn, events)
            from daecore.memory.canonical._revisions import receipt_revisions

            revisions = receipt_revisions(conn, revision_ids)
        return revisions

    @_requires_store_effect(Effect.MUTATE)
    def commit_native_file(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        source_id: str,
        path: str,
        digest: str,
        imported_at: float,
        members: list[_imported_files.FileMember],
        awaiting: list[str],
        packing_receipt: str | None = None,
    ) -> None:
        """Persist one refreshed imported file at once: the passages that changed, with their entries and
        projection work, then the file's accepted version and the memories awaiting withdrawal, or none of it. A
        placed member was just read in its file, so any absence evidence it carried goes with the same commit."""
        with mutation_transaction(self, records, events) as conn:
            _imported_files.require_transition(conn, source_id, path, written=(record.id for record in records),
                                               members=members, awaiting=awaiting)
            for record in records:
                _rows.upsert_record(conn, record, force_projection=True)
            _rows.insert_events(conn, events)
            _imported_files.write_file(conn, source_id, path, digest=digest, imported_at=imported_at,
                                       members=members, awaiting=awaiting, packing_receipt=packing_receipt)
            _mirrors.clear_absence(conn, (member.record_id for member in members))

    def native_source_identities(self, consent_key: str, *, held: bool = False) -> frozenset[str]:
        """The source identities one consent unit's readable mirrors carry, or with ``held`` its held ones."""
        holds = 'IN' if held else 'NOT IN'
        return frozenset(row[0] for row in self._connection().execute(
            "SELECT DISTINCT source_id FROM record_queries WHERE origin = 'imported' AND source_consent_key = ? "
            f'AND source_id IS NOT NULL AND id {holds} (SELECT record_id FROM record_holds)', (consent_key,)))

    @_requires_store_effect(Effect.MUTATE)
    def commit_native_source_move(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        from_id: str,
        to_id: str,
    ) -> None:
        """Persist one source's mirrors under ``to_id`` and give it the file records of ``from_id``, or none of it."""
        with mutation_transaction(self, records, events) as conn:
            for record in records:
                _rows.upsert_record(conn, record)
            _rows.insert_events(conn, events)
            _imported_files.move_source(conn, from_id, to_id, moving={record.id for record in records})

    @_requires_store_effect(Effect.MUTATE)
    def confirm_native_file(self, source_id: str, path: str, accepted: _imported_files.ImportedFile,
                            *, packing_receipt: str | None) -> None:
        """Clear absence before a crash can leave a returned passage one look from deletion.

        A full parse can also supply a missing receipt for a file accepted by an earlier runtime.
        Neither action rewrites the file, its history or its pending publication.
        """
        conn = self._connection()
        record_ids = [member.record_id for member in accepted.members]
        if packing_receipt is None and not _mirrors.has_absence(conn, record_ids):
            return
        try:
            conn.execute('BEGIN IMMEDIATE')
            if packing_receipt is not None and _imported_files.read_file(conn, source_id, path) == accepted:
                _imported_files.set_packing_receipt(conn, source_id, path, packing_receipt)
            _mirrors.clear_absence(conn, record_ids)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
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

    @_requires_store_effect(Effect.MUTATE)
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

    @_requires_store_effect(Effect.MUTATE)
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

    @_requires_store_effect(Effect.MUTATE)
    def converge_exclusions(self, exclusions, prepare_inverse, admit, *, converted_records=()):
        return self._converge_exclusions(exclusions, prepare_inverse, admit, converted_records=converted_records)

    def _converge_exclusions(self, exclusions, prepare_inverse, admit, *, converted_records):
        """Apply privacy exclusions and composed inverses as one unpublished transition.

        Existing intermediates may be read to prove their dependencies, but a
        missing body is never reconstructed and no intermediate state commits.
        The caller pins source evidence and holds store/publication coordination.
        """
        from daecore.evidence_identity import EvidenceKind
        from daecore.memory.canonical.correction.erasure import erase_undo_intermediates
        from daecore.memory.records.cancellation import ordered_cancellations
        from daecore.memory.records.correction_history.contracts import WinnerDisposition
        from daecore.memory.records.exclusion_identity import instance_commitment

        with mutation_writer(self) as writer:
            conn = writer.connection
            rebuild_reference_index(conn)
            instances = {identity: incarnation for identity, incarnation in self.record_erasure_target_rows()
                         if identity.startswith(EvidenceKind.MEMORY.prefix)}
            converted_refusals = {identity for identity in converted_records if exclusions.matching(identity)}
            all_removals = {identity: incarnation for identity, incarnation in instances.items()
                            if exclusions.matching(identity, incarnation) or identity in converted_refusals}
            privacy = {identity: incarnation for identity, incarnation in all_removals.items()
                       if identity in converted_refusals or any(exclusions.proofs[key].origin == 'forget'
                              for key in exclusions.matching(identity, incarnation))}
            state = exclusions
            pending_removals = set(all_removals.items())

            def remove(targets):
                nonlocal state
                prepared = _erasure.prepare(conn, targets, retained_successions=state.successions_for(targets))
                state, routes = state.extend_successions(dict(prepared.targets), dict(prepared.successions))
                # A later undo must still see the replacement it owns, including its captured effects.
                # Retire that instance's references in the same step that removes its body.
                pending_removals.difference_update(prepared.targets)
                referenced = state.instance_successions(set(prepared.referenced_instances) - pending_removals)
                permission = ErasurePermission(0, tuple(routes.items()), tuple(referenced.items()))
                prepared = replace(prepared, admitted_successions=tuple(permission.routes_for(prepared.targets).items()))
                return _erasure.apply(conn, prepared, erasure_generation=None)

            counts = remove(privacy)
            records, events, processed, recovered = {}, [], [], []
            removed = set(privacy)
            removing_instances = {instance_commitment(identity, incarnation): (identity, incarnation)
                                  for identity, incarnation in all_removals.items()}
            for decision in ordered_cancellations(tuple(state.cancellations.values())):
                changed, added = prepare_inverse(decision, state, tuple(processed), frozenset(all_removals.items()))
                previous_winners = correction_winners.capture(conn, (record.id for record in changed))
                for record in changed:
                    _rows.upsert_record(conn, record, force_projection=True)
                    records[record.id] = record
                _rows.insert_events(conn, added)
                _erasure.minimize_cancellation(conn, decision)
                if decision.winner_disposition is WinnerDisposition.CREATED:
                    pair = removing_instances.get(decision.winner.commitment)
                    if pair is not None and pair[0] not in removed:
                        result = remove({pair[0]: pair[1]})
                        counts.records_deleted += result.records_deleted
                        counts.events_deleted += result.events_deleted
                        removed.add(pair[0])
                erase_undo_intermediates(conn, decision, removing_instances)
                write_undo(conn, decision, added)
                if changed:
                    # The next sealed undo can verify a shared replacement and its entire history.
                    # Give it the closing keys for the records this inverse just restored.
                    bind_closing_operations(conn, {record.id for record in changed})
                correction_winners.publish(conn, previous_winners)
                events.extend(added)
                processed.append(decision)
                recovered.append((decision, added))
            remaining = remove({identity: incarnation for identity, incarnation in all_removals.items() if identity not in removed})
            counts.records_deleted += remaining.records_deleted
            counts.events_deleted += remaining.events_deleted
            writer.set_changes([record for identity, record in records.items() if identity not in all_removals],
                               [event for event in events if event.record_id not in all_removals], authored_here=False)
            from daecore.memory.canonical.retry_outcomes import recover_cancellation_outcome

            for decision, added in recovered:
                recover_cancellation_outcome(self, conn, decision, events=added)
            generation = admit(state)
            _erasure.advance_generation(conn, generation)
        return counts

    @_requires_store_effect(Effect.MUTATE)
    def commit_mirror_reconciliation(
        self,
        *,
        withdrawn: set[str],
        states: dict[str, Any | None],
    ) -> None:
        """Atomically persist mirror evidence and remove withdrawn mirrors."""

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _mirrors.reconcile(conn, withdrawn=withdrawn, states=states)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_native_mirror_removal(
        self,
        consent_key: str,
        record_ids: set[str],
        source_id: str,
    ) -> int:
        """Atomically validate and remove one revoked native-source mirror.

        Owned memory keeps no structural pointer, citation or cited quote to
        a source the user disconnected: the survivor scrub erasure applies
        runs here first, over the same reverse index, before the mirror's
        own rows go.
        """

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            current_ids = set(_mirrors.record_ids(conn, consent_key))
            if current_ids != record_ids:
                raise ValueError('native mirror changed after removal planning; re-run the plan')
            # Its file versions go with the source, an empty file's included, which no record names.
            _imported_files.forget_source(conn, source_id)
            if not record_ids:
                conn.commit()
                return 0
            rebuild_reference_index(conn)
            removed = _mirrors.remove(conn, record_ids)
            conn.commit()
            return removed
        except BaseException:
            conn.rollback()
            raise


    @_requires_store_effect(Effect.MUTATE)
    def commit_erasure(
        self,
        targets: dict[str, str],
        *,
        erasure_generation: int | None = None,
        retained_successions=None,
        admit: Callable[[_erasure.PreparedErasure], ErasurePermission] | None = None,
    ) -> ErasureCommitCounts:
        """Delete exact historical incarnations and indexed surviving refs.

        ``targets`` binds every public content-derived identity to the opaque
        incarnation that the user approved. A crash retry therefore skips a
        newly remembered incarnation of the same content. The reverse
        reference index bounds survivor work to rows and events that actually
        name an erased identity; the writer transaction never scans unrelated
        payloads.
        """

        target_map = {str(key): str(value) for key, value in targets.items()}
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            rebuild_reference_index(conn)
            prepared = _erasure.prepare(conn, target_map, retained_successions=retained_successions)
            if admit is not None:
                permission = admit(prepared)
                erasure_generation = permission.generation
            else:
                permission = ErasurePermission(erasure_generation or 0, prepared.successions)
            prepared = replace(prepared, admitted_successions=tuple(permission.routes_for(prepared.targets).items()))
            counts = _erasure.apply(conn, prepared, erasure_generation=erasure_generation)
            conn.commit()
            return counts
        except BaseException:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Completed response writes and delivered-query history
    # ------------------------------------------------------------------


    @_requires_store_effect(Effect.MUTATE)
    def commit_query_result_link_removal(
        self,
        result_ids: list[str] | tuple[str, ...] | set[str],
    ) -> None:
        """Atomically withdraw delivered-result links and orphaned queries.

        Source projections and owned records share the same result-link table.
        Their deletion owners pass the exact withdrawn result identities here;
        the storage primitive owns final-link detection so callers cannot drift
        into different occurrence-cleanup rules. Repeating the same identities
        is a no-op.
        """
        ordered = tuple(dict.fromkeys(str(value) for value in result_ids))
        if not ordered:
            return
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _returns.remove_links(conn, memory_ids=ordered)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_return(
        self,
        *,
        response_id: str,
        committed_at: str,
        occurrence: dict[str, Any],
        links: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        """Idempotently commit one completed response write as ONE transaction.

        Inserts the unique response id, its delivered-query occurrence and its
        result links, each marked whether it is a distinct recall return.
        Returns ``'committed'`` with the counted memory ids, or ``'duplicate'``
        with none when the response id was already recorded: the earlier commit
        stands and nothing is written twice.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            outcome, counted = _returns.record(
                conn, response_id=response_id, committed_at=committed_at,
                occurrence=occurrence, links=links,
            )
            if outcome == _returns.OUTCOME_DUPLICATE:
                conn.rollback()
            else:
                conn.commit()
            return outcome, counted
        except BaseException:
            conn.rollback()
            raise


    # ------------------------------------------------------------------
    # Durable projection outbox
    # ------------------------------------------------------------------


    @_requires_store_effect(Effect.MUTATE)
    def enqueue_projection(self, record_id: str, op: str = 'upsert') -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _rows.enqueue_projection(conn, record_id, op)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @contextmanager
    def _worker_transaction(self):
        """Own a worker write without ever committing a request's transaction."""
        if current_invocation(self) is not None:
            raise RuntimeError('worker bookkeeping requires an independent connection')
        conn = self._connection()
        if conn.in_transaction:
            raise RuntimeError('worker connection already has an active transaction')
        try:
            conn.execute('BEGIN IMMEDIATE')
            yield conn
            conn.commit()
        except BaseException as error:
            try:
                conn.rollback()
                if conn.in_transaction:
                    raise RuntimeError('rollback left an active transaction')
            except BaseException as cleanup_error:  # noqa: BLE001 - the original failure is raised with this one noted
                error.add_note(f'worker rollback failed: {cleanup_error}')
                with self._conn_lock:
                    self._conn = None
                    try:
                        conn.close()
                    except BaseException as close_error:  # noqa: BLE001 - the original failure is raised with this one noted
                        error.add_note(f'worker connection close failed: {close_error}')
            raise

    @_requires_store_effect(Effect.MUTATE)
    def complete_projection(self, seq: int) -> None:
        with self._worker_transaction() as conn:
            conn.execute('DELETE FROM projection_outbox WHERE seq = ?', (seq,))

    @_requires_store_effect(Effect.MUTATE)
    def complete_file_publication(self, seq: int) -> None:
        with self._worker_transaction() as conn:
            _imported_files.complete_publication(conn, seq)

    @_requires_store_effect(Effect.MUTATE)
    def record_file_publication_failure(self, seq: int, error: str, *, spend_attempt: bool = True,
                                        retry_at: float | None = None) -> None:
        with self._worker_transaction() as conn:
            _imported_files.publication_failure(conn, seq, error, spend_attempt=spend_attempt, retry_at=retry_at)

    @_requires_store_effect(Effect.MUTATE)
    def queue_every_file_publication(self) -> None:
        """Queue a publication of every imported file the store records, as an update does."""
        with self._worker_transaction() as conn:
            _imported_files.owe_every_publication(conn)

    @_requires_store_effect(Effect.MUTATE)
    def change_name_reviews(self, record_id: str, *, memory_revision: str, assertion_id: str, seen,
                            entries=None, withdraw=()) -> int:
        """Record or withdraw acknowledgments of the memory state the reader reviewed.

        ``seen`` maps every name the request covers, by name key, to the disappearance the reader saw; the whole
        request is refused (``NameReviewChanged``) and changes nothing when the published check no longer shows
        any of them. They are machine-local name history: no record, event or query revision changes.
        """
        from daecore.memory.canonical.errors import NameReviewChanged

        if not {*(entries or {}), *withdraw} <= seen.keys():
            raise ValueError('every reviewed name needs the disappearance its reader saw')
        with mutation_transaction(self, [], [], expected_revisions={record_id: memory_revision}) as conn:
            if changed := _name_history.changed_disappearances(conn, record_id, assertion_id, seen):
                raise NameReviewChanged(changed)
            changed = _name_history.withdraw_reviews(conn, record_id, assertion_id, withdraw)
            return changed + _name_history.record_reviews(conn, record_id, assertion_id, entries or {})

    @staticmethod
    def _name_round_writes(conn, round_id: int, before: int | None, removals: int) -> bool:
        return _name_history.staging(conn, round_id, before, removals)

    @_requires_store_effect(Effect.MUTATE)
    def begin_name_round(self, *, started_at: float, authorities: dict) -> tuple[int, int | None]:
        """Start a round under a new id, retiring one left unfinished; its id and the round it builds from."""
        with self._worker_transaction() as conn:
            return _name_history.begin_round(conn, started_at=started_at, authorities=authorities)

    @_requires_store_effect(Effect.MUTATE)
    def write_name_alias_pairs(self, round_id: int, before: int | None, removals: int, alias_map: str,
                               pairs) -> bool:
        """Stage part of a project's alias map; False when the round can no longer write."""
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.write_alias_pairs(conn, alias_map, pairs)
            return True

    @_requires_store_effect(Effect.MUTATE)
    def write_name_projects(self, round_id: int, before: int | None, removals: int, projects) -> bool:
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.write_projects(conn, round_id, projects)
            return True

    @_requires_store_effect(Effect.MUTATE)
    def write_name_batch(self, round_id: int, before: int | None, removals: int, assertions) -> bool:
        """Stage one batch of a round while each memory still says what the round captured.

        ``assertions`` holds ``(record_id, assertion_id, first, decided)`` for each captured assertion, with
        ``decided`` its ``(target, rows, result)`` names in this batch and ``first`` true in the first batch that
        holds it. One whose memory's instance, text or assertion changed is dropped, and stays dropped for the rest
        of the round even if an undo restores it: its next round decides it afresh. False when the round can no
        longer write; an erasure since the capture is one such case, so every memory the round captured still
        exists here.
        """
        from daecore.memory.name_state import assertion_basis

        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            ids = [record_id for record_id, *_rest in assertions]
            undone = self.undone_effects(ids)
            kept, decided, dropped = [], [], []
            for record_id, assertion_id, first, names in assertions:
                if _name_history.dropped_in(conn, round_id, record_id, assertion_id):
                    continue
                record = self.get_record(record_id)
                basis = assertion_basis(record, self.subject_events_for_record(record_id), undone[record_id])
                if basis.identity != assertion_id or any(
                        target.incarnation_id != record.incarnation_id or target.content_digest != basis.content_digest
                        for target, _rows, _result in names):
                    dropped.append((record_id, assertion_id))
                    continue
                if first:
                    kept.append((record_id, assertion_id))
                decided.extend(names)
            _name_history.write_names(conn, round_id, decided, kept)
            _name_history.write_dropped(conn, round_id, dropped)
            return True

    @_requires_store_effect(Effect.MUTATE)
    def copy_name_retained(self, round_id: int, before: int | None, removals: int, after: int,
                           limit: int) -> int | None | bool:
        """Carry a batch of the names the round did not decide; the last carried, None when done, False when
        the round can no longer write."""
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            return _name_history.copy_retained(conn, round_id, before, after, limit)

    @_requires_store_effect(Effect.MUTATE)
    def seal_name_round(self, round_id: int, before: int | None, removals: int) -> bool:
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.seal(conn, round_id)
            return True

    @_requires_store_effect(Effect.MUTATE)
    def publish_name_round(self, round_id: int, before: int | None, removals: int, *,
                           published_at: float, listing_changes=()) -> bool:
        """Make a sealed round the one readers see, with the changes to its projects' stored listings, in one
        short transaction; False when its predecessor no longer stands or a memory's names left the store since
        it captured them."""
        with self._worker_transaction() as conn:
            return _name_history.publish(conn, round_id, before, removals, published_at=published_at,
                                         listing_changes=listing_changes)

    @_requires_store_effect(Effect.MUTATE)
    def retire_name_rounds(self, limit: int) -> int:
        """Delete one short batch of what retired rounds left; 0 when nothing is left."""
        with self._worker_transaction() as conn:
            return _name_history.retire_step(conn, limit)

    # ------------------------------------------------------------------
    # The word index exact-word reads search
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.MUTATE)
    def repair_word_index(self, *, rebuild: bool) -> dict[str, Any]:
        """Compare the word index with the records, and rebuild it when asked and it differs.

        The comparison needs the write transaction even when nothing is changed.
        ``entry_faults`` and ``text_error`` describe the index as found; a rebuild
        that leaves either standing raises, so ``rebuilt`` means a proven index.
        """
        with self._worker_transaction() as conn:
            found = {'entry_faults': word_index.entry_faults(conn), 'text_error': word_index.text_error(conn),
                     'rebuilt': False}
            if rebuild and (found['entry_faults'] or found['text_error'] is not None):
                word_index.rebuild(conn)
                faults, error = word_index.entry_faults(conn), word_index.text_error(conn)
                if faults or error is not None:
                    raise RuntimeError('the rebuilt word index still differs from the records: '
                                       f'{error or f"{faults} entries"}')
                # Exact-word reads now find what they missed, so a cursor taken
                # before the rebuild must go stale rather than skip those records.
                _rows.advance_record_revision(conn)
                found['rebuilt'] = True
            return found

    # ------------------------------------------------------------------
    # Space on disk
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.MUTATE)
    def compact(self, *, on_start) -> tuple[int, int] | None:
        """Rewrite the store file once without its empty pages: its bytes before and after, None when already done.

        The caller holds the store's lease. Before a rewrite ``on_start`` runs and this owner's connections
        close; the next read reopens them.
        """
        from daecore.memory.canonical.store_schema import validate_encrypted_schema
        from daecore.sqlite_space import observe_pages
        from daecore.storage.database import store_home_for_db
        from daecore.storage.encrypted_snapshot import compact_encrypted_store

        if observe_pages(self._connection()).auto_vacuum == 2:
            return None
        on_start()
        self.close()
        return compact_encrypted_store(self.store_path, self._key, owner_home=store_home_for_db(self.store_path),
                                       validate=validate_encrypted_schema)

    @_requires_store_effect(Effect.MUTATE)
    def reclaim_space(self):
        """Return empty pages to the disk for at most about 100 ms, keeping what ordinary growth reuses."""
        from daecore.sqlite_space import reclaim_for_owner

        return reclaim_for_owner(self._connection(), self.memory_dir)

    # ------------------------------------------------------------------
    # Classifier labels, keyed by the exact text they describe
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.MUTATE)
    def commit_facet_labels(
        self,
        labels: Mapping[bytes, StoredLabel],
        failures: Mapping[bytes, str],
        *,
        contract: str,
        erasure_generation: int,
        now: datetime,
        installation_generation: int,
    ) -> int | None:
        """Store one batch's new labels and failed attempts together.

        An existing label is never replaced; a failed input waits longer
        before its next attempt. ``erasure_generation`` is the floor read
        before the inputs were. When an erasure completed since, the batch
        may describe erased text and is dropped: returns None and the caller
        plans again. Otherwise returns how many labels were new.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            if self.erasure_generation_floor(connection=conn) != int(erasure_generation):
                conn.rollback()
                return None
            from daecore.classifier.installation import read_installation

            state = read_installation()
            if not state.installed or state.generation != installation_generation:
                conn.rollback()
                return None
            inserted = _facet_labels.insert(conn, labels, contract=contract, now=now)
            _facet_labels.record_failures(conn, failures, contract=contract, now=now)
            conn.commit()
            return inserted
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def purge_facet_labels(self) -> int:
        """Remove every label and retry row in one transaction; returns how many labels went."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            removed = _facet_labels.purge(conn)
            conn.commit()
            return removed
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def record_projection_failure(
        self,
        seq: int,
        error: str,
        *,
        spend_attempt: bool = True,
    ) -> None:
        with self._worker_transaction() as conn:
            return _projection.record_failure(conn, seq, error, spend_attempt=spend_attempt)


    # ------------------------------------------------------------------
    # Export reads a coherent snapshot. Import classifies against a pinned view and adds records atomically.
    # ------------------------------------------------------------------

    def import_read_view(self, identities: Iterable[str], *, export_id: str, manifest_digest: str, registry, projects, selected_scopes=None):
        """Read the forget floor, matching memories and project offers from one pinned view."""
        from dataclasses import replace

        from daecore.memory.canonical.project_links import citation_work_bytes

        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            plan = None
            if projects:
                plan = reader.project_view(registry).plan_import(projects, export_id)
                scopes = selected_scopes if selected_scopes is not None else [o.original_id for o in plan.offers if len(o.targets) == 1]
                plan = replace(plan, citation_bytes=citation_work_bytes(conn, scopes))
            return (reader.erasure_generation_floor(), _transfer.import_matches(conn, identities),
                    _transfer.already_applied(conn, export_id, manifest_digest), plan)

    @contextmanager
    def stage_import(self, work, members):
        """Lend an exclusion writer for this group's new database until its connection closes."""
        from daecore.memory.canonical.connections import STORE_FILENAME
        from daecore.memory.canonical.location import memory_store_location_for_home
        from daecore.memory.canonical.store_schema import _initialize_schema
        from daecore.private_files import control_directory
        from daecore.storage.database import open_encrypted_db

        require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
        payload = work.payload_for('transfer-candidate')
        directory = memory_store_location_for_home(payload).store_dir
        path = directory / STORE_FILENAME
        if self.store_path != path or self._conn is not None or self._mode != 'active':
            raise ValueError('the staged store must belong to the import work group')
        # Never adopt an existing payload, including one redirected to another store.
        payload.mkdir(mode=0o700)
        with control_directory(directory, create=True, trusted=True):
            conn = self._conn = open_encrypted_db(path, self._key, durability='full')
            try:
                _initialize_schema(conn)
                self._commit_transfer(members, erasure_generation=0)

                def converge(exclusions, prepare_inverse, admit, *, converted_records):
                    if self._conn is not conn or work.payload_for('transfer-candidate') != payload:
                        raise ValueError('the staged import writer is closed or its work group changed')
                    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
                    return self._converge_exclusions(exclusions, prepare_inverse, admit, converted_records=converted_records)

                yield converge
            finally:
                self.close()

    def iter_transfer_snapshot(self, *, retained_event=None, project_registry=None) -> Iterable[tuple[str, Any]]:
        """Yield one coherent snapshot of the transferable families.

        Every row is read inside a single read transaction, so a concurrent
        writer cannot make the members disagree with each other. A held row
        refuses the whole read, and a malformed row raises rather than being
        quarantined: transfer opens the source read-only and never mutates it.
        Yields ``('meta', dict)`` first, whose ``file_places`` names where each
        imported memory with a place is in its file, then ``('record', MemoryRecord)`` in
        ``(created_at, id)`` order, events in stored order, then the decisions that own their effects.
        """
        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            members = _transfer.members(reader._connection(), retained_event=retained_event)
            kind, metadata = next(members)
            if project_registry is not None:
                metadata['projects'] = reader.project_view(project_registry)
            # Where each imported memory is in its file, from the same snapshot as the memories.
            metadata['file_places'] = _imported_files.read_placed(reader._connection())
            yield kind, metadata
            yield from members

    def import_projection_records(self, obligations):
        """Read only the newly queued identities, in bounded batches, from a single snapshot."""
        from itertools import batched

        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            for batch in batched(obligations, 128):
                rows = conn.execute(
                    'SELECT r.id,r.document,o.seq,o.op FROM json_each(?) wanted '
                    'JOIN records r ON r.id=wanted.value JOIN projection_outbox o ON o.record_id=r.id '
                    'ORDER BY wanted.key', (json.dumps([item[1] for item in batch]),))
                for (seq, identity, op), row in zip(batch, rows, strict=True):
                    if (row[2], row[0], row[3]) != (seq, identity, op):
                        raise MemoryStoreIntegrityError('the selected projection obligation changed')
                    record = MemoryRecord.from_dict(json.loads(row[1]))
                    if record.id != identity or op != ('upsert' if record.is_current else 'delete'):
                        raise MemoryStoreIntegrityError('the projection obligation disagrees with its memory')
                    yield record

    @_requires_store_effect(Effect.MUTATE)
    def link_replayed_projects(self, registry, manifest, digest, observation, pairs):
        from daecore.memory.canonical.project_links import apply_import, project_view

        with self._worker_transaction() as conn:
            if not _transfer.already_applied(conn, manifest.export_id, digest):
                return False
            plan = project_view(conn, registry).plan_import(manifest.projects, manifest.export_id)
            if plan.observation != observation:
                return False
            apply_import(conn, plan, pairs, enqueue=True)
            return True

    def kept_project_citations(self, scopes, through):
        """Stream existing holders from the same before-store boundary used by verification."""
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            rows = conn.execute(
                'SELECT document FROM records WHERE rowid<=? AND id IN '
                '(SELECT holder_id FROM canonical_citations WHERE scope IN (SELECT value FROM json_each(?))) '
                'ORDER BY id', (through, json.dumps(scopes)))
            for row in rows:
                yield MemoryRecord.from_dict(json.loads(row[0]))

    def verified_import_members(self, proof):
        """Read the retained identity set and the added history from one coherent snapshot."""
        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            _transfer.verify_kept(conn, proof)
            yield from _transfer.members(conn, previous=proof)

    @_requires_store_effect(Effect.REPLACE)
    def acknowledge_import_projection(self, obligations):
        with self._worker_transaction() as conn:
            for seq, identity, op in obligations:
                if conn.execute('DELETE FROM projection_outbox WHERE seq=? AND record_id=? AND op=?',
                                (seq, identity, op)).rowcount != 1:
                    raise MemoryStoreIntegrityError('the projection obligation changed during publication')

    @_requires_store_effect(Effect.REPLACE)
    def publish_transfer(
        self,
        members: Iterable[tuple[str, Any]],
        *,
        erasure_generation: int,
        export_id: str,
        manifest_digest: str,
        duplicates: Iterable[tuple[str, Any]] = (),
        project_change=None,
    ) -> _transfer.ImportWrite:
        """Return the committed obligations and the evidence needed for independent readback."""
        from daecore.digests import is_sha256
        from daecore.memory.records.contracts import is_revision_token

        if not is_revision_token(export_id) or not is_sha256(manifest_digest):
            raise ValueError('invalid export identity or manifest digest')
        return self._commit_transfer(members, erasure_generation=erasure_generation,
                                     binding=(export_id, manifest_digest), duplicates=duplicates, project_change=project_change)

    def _commit_transfer(self, members, *, erasure_generation, binding=None, duplicates=(), project_change=None):
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            write = _transfer.start_import(conn) if binding is not None else None
            counts = _transfer.publish(conn, members, erasure_generation=erasure_generation,
                                       binding=binding, duplicates=duplicates, write=write, project_change=project_change)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        if write is not None:
            write.counts = counts
        return write

    # ------------------------------------------------------------------
    # Internal whole-store operations.
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)


__all__ = [
    'EncryptedDbUnavailable',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'CanonicalDatabase',
    'StoredLabel',
]
