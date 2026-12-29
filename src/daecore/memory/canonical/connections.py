"""Who may read the canonical database, and what each reader sees.

This class admits connections: it opens the encrypted file lazily, proves or
provisions its exact schema, and binds a connection to the file it proved. It
also gives readers a consistent snapshot: pooled query readers, the attachment
an index reader joins, and bounded observation for diagnostics. The query
methods it inherits read through ``_connection``, and the attachment compares
their revisions, so it sits above them and below the write transactions in
``database``.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Self

from daecore import file_probe, read_posture
from daecore.memory.canonical import _rows
from daecore.memory.canonical._history_reads import HistoryReads
from daecore.memory.canonical._record_reads import RecordReads
from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS, MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import hold_if_damaged, revalidate_stale_holds
from daecore.memory.canonical.reference_index import converge_reference_index
from daecore.memory.canonical.retry_outcomes import current_invocation
from daecore.memory.canonical.store_schema import (
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
    validate_encrypted_structure,
)
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.database import open_encrypted_db

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]

STORE_FILENAME = 'store.enc'
"""Canonical encrypted store filename within the installation's store directory."""


def _attached_revision(connection: Any, key: str) -> int:
    """One revision as the attached store reports it; unset counts as zero."""
    row = connection.execute(
        'SELECT value FROM canonical_memory.runtime_state WHERE key=?', (key,),
    ).fetchone()
    value = str(row[0]) if row is not None else '0'
    if not value.isdecimal():
        raise MemoryStoreIntegrityError(f'the attached canonical {key} is invalid')
    return int(value)


class StoreConnections(RecordReads, HistoryReads):
    """Admission of connections to one canonical store, and its read snapshots."""

    def __init__(
        self,
        memory_dir: Path | str,
        key: bytes,
        *,
        mode: str = 'active',
        repo_root: Path | str | None = None,
        writer_lock=nullcontext,
        stopped: tuple[int, int] | None = None,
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
        self._writer_lock = writer_lock
        self._writer_holds = threading.local()
        self._conn: Any | None = None
        self._open_maintenance_pending = False
        from daecore.memory.canonical.admission import CanonicalAdmission
        from daecore.memory.canonical.erasure_ledger import LedgerReader
        from daecore.storage.database import ReadPool

        self.ledger = LedgerReader()
        self._admission = CanonicalAdmission(stopped)
        self._owns_admission = True
        # A connection opened before this process has checked the rows itself only reads.
        self._awaiting_check = False
        self._pooled_admission = None
        self._opened_file_identity = None
        self._query_readers = ReadPool(self._open_query_reader)
        # Diagnostics never compete with recall leases or the writer. Serialize
        # these short reads and reuse their validated handle, not their counts.
        self._health_lock = threading.Lock()
        self._health_readers = ReadPool(self._open_query_reader, capacity=1)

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
        if self._conn is not None and not self._awaiting_check and not self._maintenance_due():
            return self._conn
        with self._conn_lock:
            if self._conn is None:
                self._open_shared()
            else:
                self._finish_open()
        return self._conn

    def _maintenance_due(self) -> bool:
        return self._open_maintenance_pending and not read_posture.active()

    def _finish_open(self) -> None:
        """Settle what the first open left owed, unless the store is still served before its check."""
        if self._awaiting_check:
            if self._admission.vouched:
                return
            self.finish_check()  # Already passed, or it failed and fails here again.
            self._conn.execute('PRAGMA query_only=OFF')
            self._awaiting_check = False
        if self._maintenance_due():
            with self._private_writer() as maintenance:
                revalidate_stale_holds(maintenance)
                converge_reference_index(maintenance)
            self._open_maintenance_pending = False

    def _open_shared(self) -> None:
        store_existed = file_probe.path_exists(self.store_path)
        if store_existed or self._mode == 'recovery-ro':
            self._conn = self._open_validated(store_existed)
            return
        # Creating an empty encrypted store is provisioning, not a user's change. The registered internal
        # operation lets a read on a fresh home create it instead of failing the authority check.
        from daecore.operations.runtime import domain_authority_scope

        with domain_authority_scope(
            internal_operation_type=_DIRECT_STORE_MUTATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self._conn = self._open_validated(store_existed)

    @property
    def check_owed(self) -> bool:
        """Whether reads are served before this process has checked every row itself."""
        return self._admission.owed

    @property
    def checked(self) -> bool:
        return self._admission.proven

    def abandon_check(self) -> None:
        self._admission.abandon()

    def finish_check(self, *, timeout_seconds: float | None = None) -> None:
        """Check every row that readers were let in before; nothing to do for a store opened the ordinary way.

        Every write waits for this first. The check reads through a connection of its own, so other reads go on
        beside it. Whoever comes first runs it, and the rest wait for at most ``timeout_seconds``.
        """
        import time

        from daecore.memory.canonical.admission import file_identity
        from daecore.storage.database import DB_ERRORS, is_database_interruption

        admission = self._admission
        if not admission.owed:
            return
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        with closing(open_encrypted_db(self.store_path, self._key, mode='recovery-ro')) as conn:
            conn.set_progress_handler(lambda: int(admission.abandoned), 1000)
            try:
                admission.verify(conn, file_identity(self.store_path), deadline=deadline)
            except DB_ERRORS as exc:
                if admission.abandoned and is_database_interruption(exc):
                    raise InterruptedError('the memory store closed before its check finished') from exc
                raise

    @contextmanager
    def _private_writer(self):
        from daecore.memory.canonical.admission import file_identity
        from daecore.operations.runtime import domain_authority_scope

        self.finish_check()  # Unlike the proof below, a closing store can end this wait.
        identity = file_identity(self.store_path)
        with domain_authority_scope(internal_operation_type=_DIRECT_STORE_MUTATION,
                                    authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE), closing(
            open_encrypted_db(self.store_path, self._key, durability='full',
                              before_write=lambda conn: self._admission.verify(conn, identity))
        ) as conn:
            yield conn

    def _persist_holds(self, identities):
        with self._private_writer() as conn:
            conn.execute('BEGIN IMMEDIATE')
            with conn:
                for identity in identities:
                    hold_if_damaged(conn, identity)

    @contextmanager
    def writer_hold_scope(self):
        """A rolled-back writer must still isolate any damaged committed row it encountered."""
        holds = self._writer_holds
        if not getattr(holds, 'depth', 0):
            holds.depth = 0
            holds.pending = set()
        holds.depth += 1
        try:
            yield
        finally:
            # A tool invocation can retain a nested lock after its domain writer returns.
            holds.depth -= 1
            if not holds.depth:
                pending = holds.pending
                del holds.pending
                unheld = [identity for identity in pending if not self.is_record_held(identity)]
                if unheld:
                    self._persist_holds(unheld)

    def _isolate_record(self, identity):
        pending = getattr(self._writer_holds, 'pending', None)
        if pending is not None:
            conn = self._connection()
            if conn.in_transaction:
                pending.add(identity)
                hold_if_damaged(conn, identity)
                return
        with self._writer_lock() if pending is None else nullcontext():
            self._persist_holds((identity,))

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
            from daecore.storage.database import sql_read_budget

            with sql_read_budget((conn,)):
                self._finish_admission(conn, identity, provision=provision)
                self._awaiting_check = self._mode == 'active' and self._admission.owed
                if self._awaiting_check:
                    # SQLite itself then refuses a write that did not wait for the check.
                    conn.execute('PRAGMA query_only=ON')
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
        try:
            if identity is None:
                validate_encrypted_schema(connection)
            else:
                self._require_same_file(identity)
                self._admission.admit_reader(connection, identity)
                self._require_same_file(identity)
        except EncryptedSchemaMismatchError:
            # Only a genuinely empty container may be provisioned. A
            # partial or older schema must refuse before writable setup.
            if connection.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
                raise
            return True
        return False

    def _require_same_file(self, identity: Any) -> None:
        from daecore.memory.canonical.admission import file_identity
        from daecore.memory.canonical.errors import MemoryQueryChanged

        if file_identity(self.store_path) != identity:
            raise MemoryQueryChanged('canonical store was replaced during open; reopen it')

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
        self._open_maintenance_pending = read_posture.active() or self._awaiting_check
        if not self._open_maintenance_pending:
            if store_existed:
                revalidate_stale_holds(conn)
            converge_reference_index(conn)

    def close(self) -> None:
        from daecore.memory.canonical.admission import CanonicalAdmission
        from daecore.memory.canonical.erasure_ledger import LedgerReader
        from daecore.storage.database import ReadPool

        with self._conn_lock:
            retired = self._query_readers
            health_readers = self._health_readers
            # Like the lazy writer connection, later reads may reopen after
            # close. Existing leases stay with the retired pool until release.
            self._query_readers = ReadPool(self._open_query_reader)
            self._health_readers = ReadPool(self._open_query_reader, capacity=1)
            if self._owns_admission:
                self._admission.abandon()
            self._admission, self._owns_admission = CanonicalAdmission(), True
            self._awaiting_check = False
            # A prepared reply keeps the retired reader, which holds no file open again.
            ledger, self.ledger = self.ledger, LedgerReader()
            conn, self._conn = self._conn, None
            # Last in, first out, and each one closes even when another fails.
            with ExitStack() as resources:
                if conn is not None:
                    resources.callback(conn.close)
                resources.callback(ledger.close)
                resources.callback(health_readers.close)
                resources.callback(retired.close)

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
        self._pooled_admission.admit_reader(connection, self._opened_file_identity)
        self._check_reader_file()

    def _provision_snapshot_source(self):
        if self._mode != 'recovery-ro':
            self._connection()  # Provision a fresh active store before opening the read-only snapshot.

    def read_identity_snapshot(self, *, known: Callable[[], Mapping[str, object] | None] | None = None) -> Mapping[str, object]:
        """Read stable store identity and projection watermarks.

        ``known`` is asked inside the read, after the key and structure are proven and before any
        row is: an identity it returns stands in for reading them.
        """
        from daecore.memory.canonical.store_schema import (
            open_store_snapshot,
            read_encrypted_store_identity,
        )
        from daecore.sqlite_identity import require_database_integrity

        self._provision_snapshot_source()
        with open_store_snapshot(self.store_path, self._key, prove_rows=False) as conn:
            if known is not None and (identity := known()) is not None:
                return identity
            require_database_integrity(conn)
            return read_encrypted_store_identity(conn)

    def projection_worker_database(self) -> Self:
        """Return an independent connection owner for the outbox worker.

        The canonical store and background projector must never share one
        SQLite connection: a worker-side commit could otherwise commit or
        roll back a request transaction in another thread. The key remains
        encapsulated inside this database boundary. Provision the canonical
        connection first so a fresh store's schema cannot be observed halfway
        through creation by the worker's independent connection.

        The worker shares this owner's proof of the file, so one service reads
        every row once. A replaced file or changed schema still needs its own.
        """
        self._connection()
        worker = type(self)(self.memory_dir, self._key, mode=self._mode)
        worker._admission, worker._owns_admission = self._admission, False
        return worker

    def _observed_revision(self, *, include_activity: bool, withdrawals_only: bool):
        """The revision whose change would invalidate a snapshot of this kind."""
        from daecore.memory.canonical.errors import MemoryStoreReadError
        from daecore.storage.database import DB_ERRORS

        try:
            if withdrawals_only:
                return self.withdrawal_revision()
            return self.activity_revision() if include_activity else self.query_revision()
        except (MemoryStoreIntegrityError, *DB_ERRORS) as exc:
            raise MemoryStoreReadError('the canonical snapshot revision could not be read') from exc

    @contextmanager
    def query_snapshot(self, *, include_activity: bool = False, frozen: bool = False,
                       withdrawals_only: bool = False):
        """Read committed canonical records on an independent query connection.

        The query revision tracks content, eligibility and historical identity.
        Recorded recall returns do not restart reactive retrieval. Every
        reader owns a pooled connection, independent of the writer's transaction.
        Its reads stop at the read budget of the call that opened it.
        A frozen serving owner holds this transaction across calls and performs
        live erasure/access checks itself; later revisions do not invalidate
        that deliberately retained snapshot when it closes, and no one call's
        budget limits it.
        """
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.database import sql_read_budget

        if include_activity and withdrawals_only:
            raise ValueError('an activity snapshot cannot ignore activity changes')
        observed = dict(include_activity=include_activity, withdrawals_only=withdrawals_only)
        changed = None
        with self._query_readers.acquire() as reader:
            connection = reader._connection()
            connection.execute('BEGIN')
            try:
                reader._verify_pooled_reader(connection)
                before = reader._observed_revision(**observed)
                # The exact revision this snapshot observed, for callers that
                # bind cached work to it without a second revision read.
                reader.snapshot_revision = before
                with nullcontext() if frozen else sql_read_budget((connection,)):
                    yield reader
            except MemoryQueryChanged as exc:
                changed = exc
            finally:
                connection.rollback()
            after = reader._observed_revision(**observed)
            reader._check_reader_file()
        if changed is not None:
            raise changed
        if not frozen and after != before:
            raise MemoryQueryChanged('canonical memory changed during retrieval')

    def attach_query_snapshot(
        self, connection: Any, *, link_scopes=None, include_metadata: bool = False,
        delivery_revision: tuple | None = None,
    ) -> None:
        """Expose this validated snapshot to an index reader's native SQL.

        The caller owns the read-only outer transaction and must detach
        ``canonical_memory`` after rolling it back. The key stays here. Both
        connections must observe the same eligibility revision before ranking;
        their ordinary closing checks still detect a later canonical write.
        Metadata consumers also bind the full record revision so annotation
        and attribution predicates cannot see newer data than hydration.
        """
        from daecore.memory.canonical.errors import MemoryQueryChanged

        self._require_read_only_pair(connection)
        self._attach_read_only(connection)
        if delivery_revision is not None:
            from daecore.memory.canonical import recall_returns

            if recall_returns.revision(connection, database='canonical_memory') != delivery_revision:
                raise MemoryQueryChanged('recall deliveries changed before query attachment')
        self._require_attached_records(connection, include_metadata=include_metadata)
        if link_scopes is not None and _rows.links_revision(
            connection, link_scopes, database='canonical_memory',
        ) != self.links_revision(link_scopes):
            raise MemoryQueryChanged('canonical links changed before query attachment')

    def _require_attached_records(self, connection: Any, *, include_metadata: bool) -> None:
        from daecore.memory.canonical.errors import MemoryQueryChanged

        revisions = [(_rows._QUERY_REVISION_KEY, self.query_revision())]
        if include_metadata:
            revisions.append((_rows._RECORD_REVISION_KEY, self.record_revision()))
        for key, expected in revisions:
            if _attached_revision(connection, key) != expected:
                raise MemoryQueryChanged('canonical memory changed before query attachment')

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

    def health_counts(self) -> dict[str, int | float | None]:
        """One read snapshot of counts; never decode content or history events.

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
                    # A memory's search update and an imported file's publication are the same pending work.
                    'FROM (SELECT attempts, enqueued_at FROM projection_outbox '
                    'UNION ALL SELECT attempts, enqueued_at FROM imported_file_publications)', (MAX_PROJECTION_ATTEMPTS,
                                              view.frozen_at.isoformat() if view is not None else 'now'),
                ).fetchone()
                return {'current_memories': int(current), 'held_records': int(held),
                        'pending_updates': int(pending), 'failed_updates': int(failed),
                        'oldest_pending_ms': None if oldest is None else round(float(oldest) * 1000)}
            finally:
                conn.rollback()

    @contextmanager
    def metadata_snapshot(self, *, timeout_seconds: float = 2.0, prove_rows: bool = True):
        """Admit one bounded read transaction without running store maintenance.

        Integrity admission is shared only by this owner and physical file.
        Each refresh has a fresh read transaction; replacement requires a new
        proof. The deadline also covers cold schema/row admission. It cannot
        bound a filesystem or key-provider call outside SQLite.
        ``prove_rows=False`` checks the store's structure and skips the row
        proof, records nothing as admitted, and suits only counts shown at a glance.
        """
        import time

        from daecore.memory.canonical.admission import file_identity

        identity = file_identity(self.store_path)
        deadline = time.monotonic() + timeout_seconds
        conn = open_encrypted_db(self.store_path, self._key, mode='recovery-ro', deadline=deadline)
        try:
            from daecore.storage.database import sql_read_budget

            with sql_read_budget((conn,), until=deadline):
                conn.execute('BEGIN')
                if prove_rows:
                    self._admission.admit_reader(conn, identity, deadline=deadline)
                else:
                    validate_encrypted_structure(conn)
                yield conn
                if file_identity(self.store_path) != identity:
                    raise MemoryStoreIntegrityError('memory store changed during observation')
        finally:
            conn.close()

    def inventory_counts(self, *, consent, now, timeout_seconds: float = 2.0, prove_rows: bool = True,
                         recent_returns: bool = False) -> dict:
        from daecore.memory import inventory
        from daecore.memory.canonical import recall_returns

        with self.metadata_snapshot(timeout_seconds=timeout_seconds, prove_rows=prove_rows) as connection:
            counts = inventory.counts(connection, consent=consent, now=now)
            if recent_returns:
                counts.update(recall_returns.summary(connection, now, sharing=False))
            return counts


__all__ = ['STORE_FILENAME', 'StoreConnections']
