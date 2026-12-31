"""Remove memories, imported copies and result links from the store."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from daecore.memory.canonical import (
    _erasure,
    _imported_files,
    _mirrors,
    _returns,
    _rows,
)
from daecore.memory.canonical._erasure import ErasureCommitCounts
from daecore.memory.canonical._store_writes import StoreWrites, requires_store_effect
from daecore.memory.canonical.correction import winners as correction_winners
from daecore.memory.canonical.correction.rows import (
    bind_closing_operations,
    write_undo,
)
from daecore.memory.canonical.erasure_ledger import ErasurePermission
from daecore.memory.canonical.reference_index import rebuild_reference_index
from daecore.memory.canonical.retry_outcomes import mutation_writer
from daecore.operations.contract import Effect


class RemovalWrites(StoreWrites):
    """Remove rows together with everything that names them."""

    @requires_store_effect(Effect.MUTATE)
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
            from daecore.memory.canonical._interrupted_undo import recover_cancellation_outcome

            for decision, added in recovered:
                recover_cancellation_outcome(self, conn, decision, events=added)
            generation = admit(state)
            _erasure.advance_generation(conn, generation)
        return counts

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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
