"""Canonical memory transactions under the store's writer lock."""
from __future__ import annotations

from typing import Any

from daecore.memory.canonical import (
    _imported_files,
    _mirrors,
    _projection,
    _returns,
    _rows,
    word_index,
)
from daecore.memory.canonical._correction_writes import CorrectionWrites
from daecore.memory.canonical._name_writes import NameWrites
from daecore.memory.canonical._store_writes import requires_store_effect
from daecore.memory.canonical._transfer_writes import TransferWrites
from daecore.memory.canonical.retry_outcomes import mutation_transaction
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.operations.contract import Effect


class CanonicalDatabase(CorrectionWrites, NameWrites, TransferWrites):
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

    @requires_store_effect(Effect.MUTATE)
    def update_project(self, registry, descriptor, *, removed=False, accepted=()):
        from daecore.memory.canonical.project_links import update_local

        with self._worker_transaction() as conn:
            update_local(conn, registry, descriptor, removed=removed, accepted=accepted)

    @requires_store_effect(Effect.MUTATE)
    def rotate_publication_epoch(self, *, registered_projects=None, missing_descriptors=()) -> None:
        """Retire old edit handles when a fenced replacement becomes publishable."""
        from daecore.memory.canonical._revisions import rotate_publication_epoch

        with mutation_transaction(self, [], []) as conn:
            rotate_publication_epoch(conn)
            if registered_projects is not None:
                from daecore.memory.canonical.project_links import reconcile_restored_projects

                reconcile_restored_projects(conn, registered_projects, missing_descriptors)

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    # ------------------------------------------------------------------
    # Completed response writes and delivered-query history
    # ------------------------------------------------------------------

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
    def enqueue_projection(self, record_id: str, op: str = 'upsert') -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _rows.enqueue_projection(conn, record_id, op)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @requires_store_effect(Effect.MUTATE)
    def complete_projection(self, seq: int) -> None:
        with self._worker_transaction() as conn:
            conn.execute('DELETE FROM projection_outbox WHERE seq = ?', (seq,))

    @requires_store_effect(Effect.MUTATE)
    def record_projection_failure(
        self,
        seq: int,
        error: str,
        *,
        spend_attempt: bool = True,
    ) -> None:
        with self._worker_transaction() as conn:
            return _projection.record_failure(conn, seq, error, spend_attempt=spend_attempt)

    @requires_store_effect(Effect.MUTATE)
    def complete_file_publication(self, seq: int) -> None:
        with self._worker_transaction() as conn:
            _imported_files.complete_publication(conn, seq)

    @requires_store_effect(Effect.MUTATE)
    def record_file_publication_failure(self, seq: int, error: str, *, spend_attempt: bool = True,
                                        retry_at: float | None = None) -> None:
        with self._worker_transaction() as conn:
            _imported_files.publication_failure(conn, seq, error, spend_attempt=spend_attempt, retry_at=retry_at)

    @requires_store_effect(Effect.MUTATE)
    def queue_every_file_publication(self) -> None:
        """Queue a publication of every imported file the store records, as an update does."""
        with self._worker_transaction() as conn:
            _imported_files.owe_every_publication(conn)

    # ------------------------------------------------------------------
    # The word index exact-word reads search
    # ------------------------------------------------------------------

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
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

    @requires_store_effect(Effect.MUTATE)
    def reclaim_space(self):
        """Return empty pages to the disk for at most about 100 ms, keeping what ordinary growth reuses."""
        from daecore.sqlite_space import reclaim_for_owner

        return reclaim_for_owner(self._connection(), self.memory_dir)

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)


__all__ = ['CanonicalDatabase']
