"""The encrypted database that holds canonical memory.

This module owns three things: admitting connections, giving readers a
consistent snapshot, and completing write transactions. Everything else has its
own owner and works through this connection: record and history queries in
``_record_reads`` and ``_history_reads``, which the class inherits; holds in
``record_holds``; the reference index in ``reference_index``; and each feature's
rows in its private module.

``commit_record_events(records, events)`` is the one ordinary lifecycle
mutation: records, their typed events and projection obligations in a single
transaction. The specialized atomic transactions (remember, correction, delivery
return recording, mirror reconciliation, native-mirror removal, permanent
erasure, continuity-transfer publication) each touch additional tables or carry
their own idempotency and recovery contract.

There is no general whole-table record or event writer: a semantic
record change commits its lifecycle event in the same transaction.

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

import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

from daecore import file_probe, read_posture
from daecore.memory.canonical import (
    _erasure,
    _facet_labels,
    _mirrors,
    _name_history,
    _projection,
    _returns,
    _rows,
    _transfer,
)
from daecore.memory.canonical._erasure import ErasureCommitCounts
from daecore.memory.canonical._facet_labels import StoredLabel
from daecore.memory.canonical._history_reads import HistoryReads
from daecore.memory.canonical._record_reads import RecordReads
from daecore.memory.canonical.erasure_ledger import (
    ErasurePermission,
)
from daecore.memory.canonical.errors import (
    MAX_PROJECTION_ATTEMPTS,
    CancellationRecoveryPending,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.record_holds import revalidate_stale_holds
from daecore.memory.canonical.reference_index import (
    converge_reference_index,
    rebuild_reference_index,
)
from daecore.memory.canonical.retry_outcomes import (
    current_invocation,
    mutation_transaction,
    mutation_writer,
)
from daecore.memory.canonical.store_schema import (
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)
from daecore.memory.records.lifecycle import OUTCOME_DUPLICATE
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    ProjectionObligation,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


def _requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            return method(self, *args, **kwargs)

        return guarded

    return decorate


def _attached_revision(connection: Any, key: str) -> int:
    """One revision as the attached store reports it; unset counts as zero."""
    row = connection.execute(
        'SELECT value FROM canonical_memory.runtime_state WHERE key=?', (key,),
    ).fetchone()
    value = str(row[0]) if row is not None else '0'
    if not value.isdecimal():
        raise MemoryStoreIntegrityError(f'the attached canonical {key} is invalid')
    return int(value)


STORE_FILENAME = 'store.enc'
"""Canonical encrypted store filename within the installation's store directory."""


class CanonicalDatabase(RecordReads, HistoryReads):
    """The canonical generated-memory database.

    The high-level :class:`MemoryStore` resolves the canonical directory and
    key before construction. The SQLCipher connection opens lazily on first
    use after the active-filesystem guard runs.

    Durable assurance events live in the installation-wide encrypted
    assurance ledger, separate from this installation-wide memory database.
    """

    def __init__(
        self,
        memory_dir: Path | str,
        key: bytes,
        *,
        mode: str = 'active',
        repo_root: Path | str | None = None,
    ):
        self.memory_dir = Path(memory_dir)
        self.repo_root = Path(repo_root) if repo_root is not None else None
        self.store_path = self.memory_dir / STORE_FILENAME
        self.lock_path = self.memory_dir / '.store.lock'
        self._key = bytes(key)
        # 'active' is the writable canonical-store posture. 'recovery-ro'
        # threads through to open_encrypted_db so a guard-
        # refused home can still be READ (no WAL, query_only=ON, never
        # creates); see open_encrypted_db's docstring for the full contract.
        self._mode = mode
        self._conn_lock = threading.RLock()
        self._conn: Any | None = None
        self._open_maintenance_pending = False
        from daecore.memory.canonical.admission import CanonicalAdmission
        from daecore.storage.database import ReadPool

        self._admission = CanonicalAdmission()
        self._pooled_admission = None
        self._opened_file_identity = None
        self._query_readers = ReadPool(self._open_query_reader)
        # Diagnostics never compete with recall leases or the writer. Serialize
        # these short reads and reuse their validated handle, not their counts.
        self._health_lock = threading.Lock()
        self._health_readers = ReadPool(self._open_query_reader, capacity=1)
    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def _connection(self) -> Any:
        """Open (or reuse) the SQLCipher connection.

        Lazy open so a database instance that is never read does not
        eagerly materialize ``store.enc`` on disk. Per-instance lock
        guards concurrent first-open under threading; SQLite WAL handles
        cross-thread access after the connection is built.
        """
        invocation = current_invocation(self)
        if invocation is not None:
            return invocation.connection
        if self._conn is not None and (not self._open_maintenance_pending or read_posture.active()):
            return self._conn
        with self._conn_lock:
            if self._conn is not None:
                if self._open_maintenance_pending and not read_posture.active():
                    revalidate_stale_holds(self._conn)
                    converge_reference_index(self._conn)
                    self._open_maintenance_pending = False
                return self._conn
            store_existed = file_probe.path_exists(self.store_path)
            if not store_existed and self._mode != 'recovery-ro':
                # Materializing an empty encrypted store is provisioning,
                # not a user-data mutation: escalate through the registered
                # internal store-mutation coordinator so read-only
                # operations on a fresh encrypted home provision the empty
                # schema instead of crashing on the authority gate.
                from daecore.operations.runtime import domain_authority_scope

                with domain_authority_scope(
                    internal_operation_type=_DIRECT_STORE_MUTATION,
                    authority=Authority.CANONICAL_STORE,
                    effect=Effect.MUTATE,
                ):
                    self._conn = self._open_validated(store_existed)
            else:
                self._conn = self._open_validated(store_existed)
        return self._conn

    def _open_validated(self, store_existed: bool) -> Any:
        """Open the database and prove (or provision) the exact schema."""
        identity = self._bound_file_identity()
        provision = False

        def admit_existing(connection):
            nonlocal provision
            provision = self._needs_provisioning(connection, identity)

        conn = open_encrypted_db(
            self.store_path,
            self._key,
            mode=self._mode,
            durability='full',
            before_write=admit_existing if self._mode == 'active' else None,
        )
        try:
            self._finish_admission(conn, identity, provision=provision)
            self._settle_open(conn, store_existed)
        except BaseException:
            conn.close()
            raise
        return conn

    def _bound_file_identity(self) -> Any:
        """The store file's identity when this open must bind to it, else None."""
        from daecore.memory.canonical.admission import file_identity

        if self._mode != 'active' and self._pooled_admission is None:
            return None
        try:
            return file_identity(self.store_path)
        except FileNotFoundError:
            return None  # The opener owns creation or the missing-store refusal.

    def _needs_provisioning(self, connection: Any, identity: Any) -> bool:
        """Prove the container before any write; True only when it is empty."""
        from daecore.memory.canonical.admission import file_identity
        from daecore.memory.canonical.errors import MemoryQueryChanged

        try:
            if identity is None:
                validate_encrypted_schema(connection)
            else:
                if file_identity(self.store_path) != identity:
                    raise MemoryQueryChanged('canonical store was replaced during open; reopen it')
                self._admission.verify(connection, identity)
                if file_identity(self.store_path) != identity:
                    raise MemoryQueryChanged('canonical store was replaced during open; reopen it')
        except EncryptedSchemaMismatchError:
            # Only a genuinely empty container may be provisioned. A
            # partial or older schema must refuse before writable setup.
            if connection.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
                raise
            return True
        return False

    def _finish_admission(self, conn: Any, identity: Any, *, provision: bool) -> None:
        """Prove what the opener could not, or provision an empty container."""
        if self._pooled_admission is not None:
            self._opened_file_identity = identity
            self._verify_pooled_reader(conn)
        elif self._mode == 'recovery-ro':
            validate_encrypted_schema(conn)
        elif provision:
            from daecore.operations.runtime import domain_authority_scope

            with domain_authority_scope(
                internal_operation_type=_DIRECT_STORE_MUTATION,
                authority=Authority.CANONICAL_STORE,
                effect=Effect.MUTATE,
            ):
                from daecore.testing.crashpoints import crashpoint

                crashpoint('memory-before-initial-schema')
                init_encrypted_schema(conn)

    def _settle_open(self, conn: Any, store_existed: bool) -> None:
        """Run open-time projections, or leave them to the first writable access."""
        if self._mode == 'recovery-ro':
            return
        # These projections can wait; schema and erasure checks cannot.
        # Retry on the same cached database's first writable access.
        self._open_maintenance_pending = read_posture.active()
        if not self._open_maintenance_pending:
            if store_existed:
                revalidate_stale_holds(conn)
            converge_reference_index(conn)

    def close(self) -> None:
        from daecore.memory.canonical.admission import CanonicalAdmission
        from daecore.storage.database import ReadPool

        with self._conn_lock:
            retired = self._query_readers
            health_readers = self._health_readers
            # Like the lazy writer connection, later reads may reopen after
            # close. Existing leases stay with the retired pool until release.
            self._query_readers = ReadPool(self._open_query_reader)
            self._health_readers = ReadPool(self._open_query_reader, capacity=1)
            self._admission = CanonicalAdmission()
            try:
                retired.close()
            finally:
                try:
                    health_readers.close()
                finally:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        finally:
                            self._conn = None

    def _open_query_reader(self):
        from daecore.storage.database import READ_PAGE_CACHE_KIB

        reader = type(self)(self.memory_dir, self._key, mode='recovery-ro')
        reader._pooled_admission = self._admission
        try:
            reader._connection().execute(f'PRAGMA cache_size=-{READ_PAGE_CACHE_KIB}')
        except BaseException:
            reader.close()
            raise
        return reader

    def _check_reader_file(self) -> None:
        from daecore.memory.canonical.admission import file_identity
        from daecore.memory.canonical.errors import MemoryQueryChanged

        try:
            current = file_identity(self.store_path)
        except OSError as exc:
            raise MemoryQueryChanged('canonical store identity is unavailable; reopen the reader') from exc
        if self._opened_file_identity != current:
            raise MemoryQueryChanged('canonical store was replaced; reopen the reader')

    def _verify_pooled_reader(self, connection) -> None:
        self._check_reader_file()
        self._pooled_admission.verify(connection, self._opened_file_identity)
        self._check_reader_file()

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read stable store identity and projection watermarks."""
        from daecore.memory.canonical.store_schema import (
            open_store_snapshot,
            read_encrypted_store_identity,
        )
        from daecore.sqlite_identity import require_database_integrity

        if self._mode == 'recovery-ro':
            # Schema admission already checks row integrity. Keep that proof
            # and the identity on one fresh, pinned read transaction instead
            # of admitting a lazy handle and then scanning a second snapshot.
            # Nothing is cached across identity captures or file replacement.
            with open_store_snapshot(self.store_path, self._key) as conn:
                return read_encrypted_store_identity(conn)

        conn = self._connection()
        conn.execute("BEGIN")
        try:
            require_database_integrity(conn)
            return read_encrypted_store_identity(conn)
        finally:
            conn.rollback()

    def projection_worker_database(self) -> CanonicalDatabase:
        """Return an independent connection owner for the outbox worker.

        The canonical store and background projector must never share one
        SQLite connection: a worker-side commit could otherwise commit or
        roll back a request transaction in another thread. The key remains
        encapsulated inside this database boundary. Provision the canonical
        connection first so a fresh store's schema cannot be observed halfway
        through creation by the worker's independent connection.
        """
        self._connection()
        return type(self)(self.memory_dir, self._key, mode=self._mode)

    @contextmanager
    def query_snapshot(self, *, include_activity: bool = False, frozen: bool = False):
        """Read committed canonical records on an independent query connection.

        The query revision tracks content, eligibility and historical identity.
        Usage and attention updates do not restart reactive retrieval. Every
        reader owns a pooled connection, independent of the writer's transaction.
        A frozen serving owner holds this transaction across calls and performs
        live erasure/access checks itself; later revisions do not invalidate
        that deliberately retained snapshot when it closes.
        """
        from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreReadError
        from daecore.storage.database import DB_ERRORS

        changed = None
        with self._query_readers.acquire() as reader:
            connection = reader._connection()
            revision = reader.activity_revision if include_activity else reader.query_revision

            def observe_revision():
                try:
                    return revision()
                except (MemoryStoreIntegrityError, *DB_ERRORS) as exc:
                    raise MemoryStoreReadError('the canonical snapshot revision could not be read') from exc

            connection.execute('BEGIN')
            try:
                reader._verify_pooled_reader(connection)
                before = observe_revision()
                # The exact revision this snapshot observed, for callers that
                # bind cached work to it without a second revision read.
                reader.snapshot_revision = before
                yield reader
            except MemoryQueryChanged as exc:
                changed = exc
            finally:
                connection.rollback()
            after = observe_revision()
            reader._check_reader_file()
        if changed is not None:
            raise changed
        if not frozen and after != before:
            raise MemoryQueryChanged('canonical memory changed during retrieval')

    def attach_query_snapshot(
        self, connection: Any, *, link_scopes=None, include_metadata: bool = False, include_labels: bool = False,
    ) -> None:
        """Expose this validated snapshot to an index reader's native SQL.

        The caller owns the read-only outer transaction and must detach
        ``canonical_memory`` after rolling it back. The key stays here. Both
        connections must observe the same eligibility revision before ranking;
        their ordinary closing checks still detect a later canonical write.
        Metadata consumers also bind the full record revision so annotation
        and attribution predicates cannot see newer data than hydration, and
        label consumers bind the label revision so facet filters, counts and
        displayed labels come from one set of labels.
        """
        from daecore.memory.canonical.errors import MemoryQueryChanged

        self._require_read_only_pair(connection)
        self._attach_read_only(connection)
        revisions = [(_rows._QUERY_REVISION_KEY, self.query_revision())]
        if include_metadata:
            revisions.append((_rows._RECORD_REVISION_KEY, self.record_revision()))
        if include_labels:
            revisions.append((_facet_labels.LABEL_REVISION_KEY, self.label_revision()))
        for key, expected in revisions:
            if _attached_revision(connection, key) != expected:
                raise MemoryQueryChanged('canonical memory changed before query attachment')
        if link_scopes is not None and _rows.links_revision(
            connection, link_scopes, database='canonical_memory',
        ) != self.links_revision(link_scopes):
            raise MemoryQueryChanged('canonical links changed before query attachment')

    def _require_read_only_pair(self, connection: Any) -> None:
        """Both sides must already hold the read-only snapshots being joined."""
        if (
            self._mode != 'recovery-ro'
            or not self._connection().in_transaction
            or not connection.in_transaction
            or connection.execute('PRAGMA query_only').fetchone()[0] != 1
        ):
            raise ValueError('canonical attachment requires two active read-only snapshots')

    def _attach_read_only(self, connection: Any) -> None:
        """Attach this store to the index reader, or confirm it is already attached."""
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.database import READ_PAGE_CACHE_KIB, format_key_pragma

        attached = next((row[2] for row in connection.execute('PRAGMA database_list')
                         if row[1] == 'canonical_memory'), None)
        if attached is None:
            connection.execute(
                'ATTACH DATABASE ? AS canonical_memory KEY ?',
                (self.store_path.resolve().as_uri() + '?mode=ro', format_key_pragma(self._key)),
            )
        elif Path(attached).resolve() != self.store_path.resolve():
            raise MemoryQueryChanged('the canonical attachment names another store')
        connection.execute(f'PRAGMA canonical_memory.cache_size=-{READ_PAGE_CACHE_KIB}')

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent same-key encrypted snapshot."""

        from daecore.storage.database import store_home_for_db
        from daecore.storage.encrypted_snapshot import backup_encrypted_store

        return backup_encrypted_store(
            self.store_path,
            Path(destination),
            self._key,
            owner_home=store_home_for_db(self.store_path),
        )

    # ------------------------------------------------------------------
    # Diagnostics and bounded observation
    # ------------------------------------------------------------------

    def health_counts(self) -> dict[str, int | float | None]:
        """One read snapshot of counts; never decode content or lifecycle events.

        An empty outbox proves only that no publication work is queued. It
        does not establish agreement with the separately stored search index.
        Use an independent reusable reader so saturated recall readers cannot
        make diagnostics report an otherwise healthy store as unavailable.
        """
        view = read_posture.current()
        with self._health_lock, self._health_readers.acquire() as reader:
            conn = reader._connection()
            conn.execute('BEGIN')
            try:
                reader._verify_pooled_reader(conn)
                current = conn.execute(
                    'SELECT COUNT(*) FROM records WHERE invalid_at IS NULL AND superseded_by IS NULL '
                    'AND pending_winner_for IS NULL'
                ).fetchone()[0]
                held = conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0]
                pending, failed, oldest = conn.execute(
                    'SELECT COUNT(*), COALESCE(SUM(attempts >= ?), 0), '
                    "MAX(0, (julianday(?) - MIN(julianday(enqueued_at))) * 86400) "
                    'FROM projection_outbox', (MAX_PROJECTION_ATTEMPTS,
                                              view.frozen_at.isoformat() if view is not None else 'now'),
                ).fetchone()
                return {'current_memories': int(current), 'held_records': int(held),
                        'pending_updates': int(pending), 'failed_updates': int(failed),
                        'oldest_pending_seconds': None if oldest is None else round(float(oldest), 1)}
            finally:
                conn.rollback()

    @contextmanager
    def metadata_snapshot(self, *, timeout_seconds: float = 2.0):
        """Admit one bounded read transaction without running store maintenance.

        Integrity admission is shared only by this owner and physical file.
        Each refresh has a fresh read transaction; replacement requires a new
        proof. The deadline also covers cold schema/row admission. It cannot
        bound a filesystem or key-provider call outside SQLite.
        """
        import time

        from daecore.memory.canonical.admission import file_identity

        identity = file_identity(self.store_path)
        deadline = time.monotonic() + timeout_seconds
        conn = open_encrypted_db(self.store_path, self._key, mode='recovery-ro', deadline=deadline)
        try:
            conn.execute('BEGIN')
            self._admission.verify(conn, identity, deadline=deadline)
            yield conn
            if file_identity(self.store_path) != identity:
                raise MemoryStoreIntegrityError('memory store changed during observation')
        finally:
            conn.close()

    def inventory_counts(self, *, consent, now, timeout_seconds: float = 2.0) -> dict:
        from daecore.memory import inventory

        with self.metadata_snapshot(timeout_seconds=timeout_seconds) as connection:
            return inventory.counts(connection, consent=consent, now=now)

    @_requires_store_effect(Effect.MUTATE)
    def rotate_publication_epoch(self) -> None:
        """Retire old edit handles when a fenced replacement becomes publishable."""
        from daecore.memory.canonical._revisions import rotate_publication_epoch

        with mutation_transaction(self, [], []) as conn:
            rotate_publication_epoch(conn)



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
        """Commit record changes and their typed lifecycle events together.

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
                'record event commit lacks lifecycle event(s) for: '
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
    def commit_correction(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        enqueue_projection: bool = True,
        expected_revisions: dict[str, str] | None = None,
        revision_ids: tuple[str, ...] = (),
    ) -> dict[str, str]:
        """Atomically persist one correction transaction.

        Annotation changes canonical metadata only, so its caller disables
        extra projection work. Text and eligibility changes always queue their
        projection, even when the caller disables an explicit one.
        """

        with mutation_transaction(self, records, events, expected_revisions=expected_revisions) as conn:
            for record in records:
                _rows.upsert_record(conn, record, force_projection=enqueue_projection)
            _rows.insert_events(conn, events)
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
        """Apply privacy exclusions and composed inverses as one unpublished transition.

        Existing intermediates may be read to prove their dependencies, but a
        missing body is never reconstructed and no intermediate state commits.
        The caller pins source evidence and holds store/publication coordination.
        """
        from daecore.evidence_identity import EvidenceKind
        from daecore.memory.records.cancellation import ordered_cancellations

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

            def remove(targets):
                nonlocal state
                prepared = _erasure.prepare(conn, targets, retained_successions=state.successions_for(targets))
                state, routes = state.extend_successions(dict(prepared.targets), dict(prepared.successions))
                referenced = state.successions_for(dict(prepared.referenced_instances))
                permission = ErasurePermission(0, tuple(routes.items()), tuple(
                    (pair, referenced[pair[0]]) for pair in prepared.referenced_instances if pair[0] in referenced))
                prepared = replace(prepared, admitted_successions=tuple(permission.routes_for(prepared.targets).items()))
                return _erasure.apply(conn, prepared, erasure_generation=None)

            counts = remove(privacy)
            records, events, processed = {}, [], []
            for decision in ordered_cancellations(tuple(state.cancellations.values())):
                changed, added = prepare_inverse(decision, state, tuple(processed), frozenset(all_removals.items()))
                if writer.invocation is not None:
                    writer.invocation.attribute_events(added)
                for record in changed:
                    _rows.upsert_record(conn, record, force_projection=True)
                    records[record.id] = record
                _rows.insert_events(conn, added)
                _erasure.minimize_cancellation(conn, decision)
                events.extend(added)
                processed.append(decision)
            remaining = remove({identity: incarnation for identity, incarnation in all_removals.items() if identity not in privacy})
            counts.records_deleted += remaining.records_deleted
            counts.events_deleted += remaining.events_deleted
            writer.set_changes([record for identity, record in records.items() if identity not in all_removals],
                               [event for event in events if event.record_id not in all_removals])
            from daecore.memory.canonical.retry_outcomes import recover_cancellation_outcome

            for decision in processed:
                recover_cancellation_outcome(self, conn, decision)
            generation = admit(state)
            _erasure.advance_generation(conn, generation)
        return counts

    @_requires_store_effect(Effect.MUTATE)
    def commit_mirror_reconciliation(
        self,
        *,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        states: dict[str, Any | None],
    ) -> None:
        """Atomically persist mirror evidence, withdrawals, and projections."""

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _mirrors.reconcile(conn, records=records, events=events, states=states)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_native_mirror_removal(
        self,
        consent_key: str,
        record_ids: set[str],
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
        records: list[MemoryRecord],
        events: list[MemoryEvent],
    ) -> str:
        """Idempotently commit one completed response write as ONE transaction.

        Inserts the unique response id, its delivered-query occurrence, its
        result links, the qualifying ``RETURNED`` lifecycle events, and the
        rematerialized records together. Returns ``'committed'``, or
        ``'duplicate'`` when the response id was already recorded — the earlier
        commit stands and nothing is written twice.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            outcome = _returns.record(
                conn, response_id=response_id, committed_at=committed_at,
                occurrence=occurrence, links=links, records=records, events=events,
            )
            if outcome == OUTCOME_DUPLICATE:
                conn.rollback()
            else:
                conn.commit()
            return outcome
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
    def change_name_reviews(self, record_id: str, *, memory_revision: str, assertion_id: str,
                            entries=None, withdraw=()) -> int:
        """Record or withdraw acknowledgments of the memory state the reader reviewed.

        They are machine-local name history: no record, event or query revision changes.
        """
        with mutation_transaction(self, [], [], expected_revisions={record_id: memory_revision}) as conn:
            changed = _name_history.withdraw_reviews(conn, record_id, assertion_id, withdraw)
            return changed + _name_history.record_reviews(conn, record_id, assertion_id, entries or {})

    @_requires_store_effect(Effect.MUTATE)
    def invalidate_name_observations(self, *, history_revision: int) -> int | None:
        with self._worker_transaction() as conn:
            if _name_history.revision(conn) != history_revision:
                return None
            return _name_history.invalidate(conn)

    @_requires_store_effect(Effect.MUTATE)
    def commit_name_observations(self, targets, observations, *, erasure_generation: int,
                                 history_revision: int, cancelled=None) -> int | None:
        """Write machine-local observations without changing record or query revisions."""
        with self._worker_transaction() as conn:
            if (self.erasure_generation_floor(connection=conn) != erasure_generation
                    or _name_history.revision(conn) != history_revision):
                return None
            return _name_history.apply_round(conn, targets, observations, record_reader=self.get_record,
                                             event_reader=self.subject_events_for_record, cancelled=cancelled)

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
            from daecore.classifier_installation import read_installation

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
    # Continuity transfer: one coherent read-only snapshot, one empty-store publication.
    # ------------------------------------------------------------------

    # The families a transfer publishes plus the state that only exists for
    # them (holds, obligations, references, classifier stamps, and mirror
    # reconciliation). Query occurrences and response writes are retrieval
    # history that a registered corpus workspace can produce without a memory
    # record, so they do not make the destination non-empty. Result links are
    # allowed only when they name corpus evidence.

    def iter_transfer_snapshot(self) -> Iterable[tuple[str, Any]]:
        """Yield one coherent snapshot of the transferable families.

        Every row is read inside a single read transaction, so a concurrent
        writer cannot make the members disagree with each other. A held row
        refuses the whole read, and a malformed row raises rather than being
        quarantined: transfer opens the source read-only and never mutates it.
        Yields ``('meta', dict)`` first, then ``('record', MemoryRecord)`` in
        ``(created_at, id)`` order, then ``('event', MemoryEvent)`` in stored order.
        """
        conn = self._connection()
        conn.execute('BEGIN')
        try:
            yield from _transfer.members(conn)
        finally:
            if conn.in_transaction:
                conn.rollback()

    @_requires_store_effect(Effect.REPLACE)
    def publish_transfer(
        self,
        members: Iterable[tuple[str, Any]],
        *,
        erasure_generation: int,
    ) -> dict[str, int]:
        """Publish one validated transfer into an empty store as one transaction.

        The store must still be empty inside the transaction: a destination
        that gained memory since the emptiness check refuses instead of being
        replaced. Every record receives one projection obligation so the
        derived index can be regenerated; the erasure floor is re-armed from
        the destination's own permanent authority.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            counts = _transfer.publish(conn, members, erasure_generation=erasure_generation)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return counts

    # ------------------------------------------------------------------
    # Internal whole-store operations.
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Row-builders — explicit-column projection from dataclass.to_dict()
# ----------------------------------------------------------------------


__all__ = [
    'STORE_FILENAME',
    'EncryptedDbUnavailable',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'CanonicalDatabase',
    'StoredLabel',
]
