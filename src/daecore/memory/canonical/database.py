"""Encrypted canonical generated-memory database.

Public API matches the public surface used by :class:`MemoryStore` and
the final-erasure engine:

  - ``read_records()``
  - ``commit_record_events(records, events)`` — the one ordinary
    lifecycle mutation: records, their typed events and
    projection obligations in a single transaction
  - the specialized atomic transactions (remember, correction, delivery
    return recording, mirror reconciliation, native-mirror removal, permanent erasure,
    continuity-transfer publication), each of which touches additional tables
    or carries its own idempotency and recovery contract
  - ``list_events()``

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

import hmac
import json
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
from daecore.memory.canonical.citation_index import write_event_citations, write_record_citations
from daecore.memory.canonical.erasure_ledger import (
    ERASURE_GENERATION_FLOOR_META_KEY,
    ErasurePermission,
)
from daecore.memory.canonical.errors import (
    MAX_PROJECTION_ATTEMPTS,
    CancellationRecoveryPending,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    succession_join_sql,
    write_record_query,
)
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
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
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.lifecycle import OUTCOME_DUPLICATE
from daecore.memory.records.revisions import ObservedMemory
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    ProjectionObligation,
    parse_time,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]
DURABLE_REFERENCE_INDEX_REVISION = 8
"""Semantic revision of the reconstructible durable-reference projection."""
_REFERENCE_INDEX_STATE_KEY = 'durable_reference_index_revision'
_OBSERVED_RECORDS_SQL = (
    'SELECT id, incarnation_id, payload, state_revision, '
    '(SELECT value FROM daecore_meta WHERE key=?) AS publication_epoch '
    'FROM records WHERE id NOT IN (SELECT record_id FROM record_holds)'
)


def _requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            return method(self, *args, **kwargs)

        return guarded

    return decorate

STORE_FILENAME = 'store.enc'
"""Canonical encrypted store filename within the installation's store directory."""


class CanonicalDatabase:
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
                    self._revalidate_stale_holds(self._conn)
                    self._converge_reference_index(self._conn)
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
        from daecore.memory.canonical.admission import file_identity
        from daecore.memory.canonical.errors import MemoryQueryChanged

        provision = False
        identity = None
        if self._mode == 'active' or self._pooled_admission is not None:
            try:
                identity = file_identity(self.store_path)
            except FileNotFoundError:
                pass  # The opener owns creation or the missing-store refusal.

        def admit_existing(connection):
            nonlocal provision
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
                provision = True
            else:
                provision = False

        conn = open_encrypted_db(
            self.store_path,
            self._key,
            mode=self._mode,
            durability='full',
            before_write=admit_existing if self._mode == 'active' else None,
        )
        try:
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
            if self._mode != 'recovery-ro':
                # These projections can wait; schema and erasure checks cannot.
                # Retry on the same cached database's first writable access.
                self._open_maintenance_pending = read_posture.active()
                if not self._open_maintenance_pending:
                    if store_existed:
                        self._revalidate_stale_holds(conn)
                    self._converge_reference_index(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    def _revalidate_stale_holds(self, conn: Any) -> None:
        """Release only exact held bytes that pass the current validator."""

        from daecore.memory.canonical.record_holds import (
            decode_record,
            payload_sha256,
            record_revalidation_failure,
            release_hold,
            runtime_identity,
            stale_holds,
        )
        from daecore.operations.runtime import domain_authority_scope

        current_runtime = runtime_identity()
        rows = stale_holds(conn, current_runtime_identity=current_runtime)
        if not rows:
            return
        with domain_authority_scope(
            internal_operation_type=_DIRECT_STORE_MUTATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            try:
                conn.execute('BEGIN IMMEDIATE')
            except Exception as exc:  # noqa: BLE001 - opportunistic maintenance
                # Revalidation is opportunistic: a concurrent writer holding
                # the database lock must not fail this open. The holds stay
                # held (their records remain withheld — fail-safe) and the
                # next open retries.
                if 'locked' in str(exc).lower() or 'busy' in str(exc).lower():
                    return
                raise
            try:
                # Re-read under the write transaction so a concurrent recovery
                # cannot replace bytes between proof and release.
                rows = stale_holds(conn, current_runtime_identity=current_runtime)
                for held in rows:
                    record_id = str(held['record_id'])
                    raw_payload = held['payload']
                    if raw_payload is None:
                        record_revalidation_failure(
                            conn,
                            record_id=record_id,
                            reason_code='held_record_missing',
                            current_runtime_identity=current_runtime,
                            record_schema_version=held['record_schema_version'],
                        )
                        continue
                    raw_hash = payload_sha256(raw_payload)
                    if not hmac.compare_digest(raw_hash, str(held['payload_sha256'])):
                        record_revalidation_failure(
                            conn,
                            record_id=record_id,
                            reason_code='held_payload_hash_changed',
                            current_runtime_identity=current_runtime,
                            record_schema_version=held['record_schema_version'],
                        )
                        continue
                    record, failure = decode_record(record_id, raw_payload)
                    if failure is not None or record is None:
                        record_revalidation_failure(
                            conn,
                            record_id=record_id,
                            reason_code=(
                                failure.reason_code
                                if failure is not None
                                else 'payload_schema_invalid'
                            ),
                            current_runtime_identity=current_runtime,
                            record_schema_version=(
                                failure.record_schema_version
                                if failure is not None
                                else held['record_schema_version']
                            ),
                        )
                        continue
                    release_hold(
                        conn,
                        record_id=record_id,
                        raw_hash=raw_hash,
                        current_runtime_identity=current_runtime,
                    )
                    payload = record.to_dict()
                    rowid = conn.execute('SELECT rowid FROM records WHERE id=?', (record.id,)).fetchone()[0]
                    write_record_query(conn, rowid, record.id, payload)
                    write_record_citations(conn, payload)
                    _rows.enqueue_projection(
                        conn,
                        record_id,
                        'upsert' if record.is_current else 'delete',
                    )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    @staticmethod
    def _reference_index_revision(conn: Any) -> int:
        row = conn.execute(
            'SELECT value FROM runtime_state WHERE key = ?',
            (_REFERENCE_INDEX_STATE_KEY,),
        ).fetchone()
        if row is None:
            return 0
        try:
            revision = int(row[0])
        except (TypeError, ValueError) as exc:
            raise MemoryStoreIntegrityError(
                'durable reference-index revision is malformed'
            ) from exc
        if revision < 0:
            raise MemoryStoreIntegrityError(
                'durable reference-index revision cannot be negative'
            )
        if revision > DURABLE_REFERENCE_INDEX_REVISION:
            raise MemoryStoreIntegrityError(
                'the durable reference index was written by a newer runtime'
            )
        return revision

    @classmethod
    def _rebuild_reference_index_core(cls, conn: Any) -> bool:
        """Rebuild the derived index under the caller's write transaction.

        The index is reconstructible state, so a semantic change advances one
        durable revision and rebuilds through this permanent mechanism. Invalid
        payloads contribute no rows: they are already withheld by their own
        hold/event integrity path and cannot be served as evidence.
        """

        if cls._reference_index_revision(conn) == DURABLE_REFERENCE_INDEX_REVISION:
            return False
        conn.execute('DELETE FROM durable_reference_index')
        conn.execute('DELETE FROM canonical_citations')
        for row in conn.execute('SELECT id, payload FROM records ORDER BY id'):
            references = set()
            try:
                payload = json.loads(row['payload'])
                references = (
                    indexed_reference_rows(payload)
                    if isinstance(payload, dict)
                    else set()
                )
                if isinstance(payload, dict):
                    MemoryRecord.from_dict(payload)
                    write_record_citations(conn, payload)
            except (KeyError, TypeError, ValueError, RecursionError):
                # Malformed citations cannot be navigated, but erasure must
                # retain any structural references already extracted.
                pass
            _rows.replace_reference_index(
                conn,
                owner_kind='record',
                owner_id=str(row['id']),
                references=references,
            )
        for row in conn.execute('SELECT event_id, payload FROM events ORDER BY rowid'):
            references = set()
            try:
                payload = json.loads(row['payload'])
                references = (
                    indexed_reference_rows(payload, event=True)
                    if isinstance(payload, dict)
                    else set()
                )
                if isinstance(payload, dict):
                    MemoryEvent.from_dict(payload)
                    write_event_citations(conn, payload)
            except (KeyError, TypeError, ValueError, RecursionError):
                pass
            _rows.replace_reference_index(
                conn,
                owner_kind='event',
                owner_id=str(row['event_id']),
                references=references,
            )
        conn.execute(
            'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
            (_REFERENCE_INDEX_STATE_KEY, str(DURABLE_REFERENCE_INDEX_REVISION)),
        )
        return True

    def _converge_reference_index(self, conn: Any) -> None:
        """Bring the derived index to the current body/reference policy once."""

        if self._reference_index_revision(conn) == DURABLE_REFERENCE_INDEX_REVISION:
            return
        from daecore.operations.runtime import domain_authority_scope

        with domain_authority_scope(
            internal_operation_type=_DIRECT_STORE_MUTATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            try:
                conn.execute('BEGIN IMMEDIATE')
            except Exception as exc:  # noqa: BLE001 - translate driver lock errors
                if 'locked' in str(exc).lower() or 'busy' in str(exc).lower():
                    raise MemoryStoreWriteError(
                        'the durable reference index needs a one-time rebuild, '
                        'but another process is using the memory store; retry '
                        'after that operation finishes'
                    ) from exc
                raise
            try:
                self._rebuild_reference_index_core(conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def _decode_or_hold(self, row: Any) -> MemoryRecord | None:
        """Decode one row or atomically isolate its exact malformed payload."""

        from daecore.memory.canonical.record_holds import (
            create_hold,
            decode_record,
            runtime_identity,
        )
        from daecore.operations.runtime import domain_authority_scope

        record_id = str(row['id'])
        record, failure = decode_record(record_id, row['payload'])
        if failure is None:
            return record
        if self._mode == 'recovery-ro':
            raise MemoryStoreIntegrityError(
                f"record {record_id!r} fails the current memory contract "
                f"({failure.reason_code}); read-only recovery left it unchanged"
            )
        with domain_authority_scope(
            internal_operation_type=_DIRECT_STORE_MUTATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            conn = self._connection()
            try:
                conn.execute('BEGIN IMMEDIATE')
                if create_hold(
                    conn,
                    record_id=record_id,
                    raw_payload=row['payload'],
                    failure=failure,
                    current_runtime_identity=runtime_identity(),
                ):
                    # Canonical eligibility hides the held record immediately;
                    # the index copy goes too.
                    _rows.enqueue_projection(conn, record_id, 'delete')
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return None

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
        from daecore.storage.database import READ_PAGE_CACHE_KIB, format_key_pragma

        if (
            self._mode != 'recovery-ro'
            or not self._connection().in_transaction
            or not connection.in_transaction
            or connection.execute('PRAGMA query_only').fetchone()[0] != 1
        ):
            raise ValueError('canonical attachment requires two active read-only snapshots')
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
        revisions = [(_rows._QUERY_REVISION_KEY, self.query_revision())]
        if include_metadata:
            revisions.append((_rows._RECORD_REVISION_KEY, self.record_revision()))
        if include_labels:
            revisions.append((_facet_labels.LABEL_REVISION_KEY, self.label_revision()))
        for key, expected in revisions:
            row = connection.execute(
                'SELECT value FROM canonical_memory.runtime_state WHERE key=?', (key,),
            ).fetchone()
            value = str(row[0]) if row is not None else '0'
            if not value.isdecimal():
                raise MemoryStoreIntegrityError(f'the attached canonical {key} is invalid')
            if int(value) != expected:
                raise MemoryQueryChanged('canonical memory changed before query attachment')
        if link_scopes is not None and _rows.links_revision(
            connection, link_scopes, database='canonical_memory',
        ) != self.links_revision(link_scopes):
            raise MemoryQueryChanged('canonical links changed before query attachment')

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
    # Public API — records
    # ------------------------------------------------------------------

    def read_records(self) -> dict[str, MemoryRecord]:
        """Return ``{id: MemoryRecord}`` for every stored record."""
        conn = self._connection()
        out: dict[str, MemoryRecord] = {}
        for row in conn.execute(
            'SELECT id, payload FROM records '
            'WHERE id NOT IN (SELECT record_id FROM record_holds)'
        ).fetchall():
            record = self._decode_or_hold(row)
            if record is not None:
                out[record.id] = record
        return out

    def has_records(self) -> bool:
        """Whether the canonical store contains any memory identity."""
        conn = self._connection()
        return conn.execute('SELECT 1 FROM records LIMIT 1').fetchone() is not None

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

    def read_native_mirror_record_ids(
        self,
        consent_key: str,
    ) -> tuple[str, ...]:
        """Return one consent unit's exact identities, including held rows."""

        return _mirrors.record_ids(
            self._connection(),
            consent_key,
        )

    def read_native_file_records(self, consent_key: str, source_path: str) -> list[MemoryRecord]:
        """Read a source file's current and withdrawn identities through its index.

        Withdrawn identities remain reserved. An unreadable or held member
        refuses reconciliation instead of being mistaken for a new passage.
        """
        rows = self._connection().execute(
            'SELECT r.id, r.payload, h.record_id AS held FROM record_queries q '
            'JOIN records r ON r.id = q.id '
            'LEFT JOIN record_holds h ON h.record_id = r.id '
            "WHERE q.origin = 'imported' AND q.source_consent_key = ? "
            'AND q.source_path = ? ORDER BY r.id',
            (consent_key, source_path),
        ).fetchall()
        records = []
        for row in rows:
            record = None if row['held'] is not None else self._decode_or_hold(row)
            if record is None:
                raise MemoryStoreIntegrityError(
                    f'native file reconciliation cannot read {row["id"]}; '
                    'run `daecore doctor --verbose`'
                )
            records.append(record)
        return records

    def iter_record_batches(self, *, batch_size: int = 256):
        """Read bounded keyset pages without pinning a cursor during inference."""
        if batch_size < 1:
            raise ValueError("record batch size must be positive")
        last_id: str | None = None
        while True:
            if last_id is None:
                rows = self._connection().execute(
                    "SELECT id, payload FROM records "
                    "WHERE id NOT IN (SELECT record_id FROM record_holds) "
                    "ORDER BY id LIMIT ?",
                    (batch_size,),
                ).fetchall()
            else:
                rows = self._connection().execute(
                    "SELECT id, payload FROM records WHERE id > ? "
                    "AND id NOT IN (SELECT record_id FROM record_holds) "
                    "ORDER BY id LIMIT ?",
                    (last_id, batch_size),
                ).fetchall()
            if not rows:
                break
            last_id = str(rows[-1]["id"])
            decoded = [self._decode_or_hold(row) for row in rows]
            yield [record for record in decoded if record is not None]

    def record_erasure_target_rows(self) -> list[tuple[str, str]]:
        """Every record's public id and authoritative incarnation id.

        Held rows are included and no payload is decoded. Ordering remains
        stable for approval output without making wall time part of erasure
        identity.
        """

        return [
            (str(row['id']), str(row['incarnation_id']))
            for row in self._connection().execute(
                'SELECT id, incarnation_id FROM records '
                'ORDER BY created_at, id'
            ).fetchall()
        ]

    def record_incarnations(self, record_ids: Iterable[str]) -> dict[str, str]:
        """Indexed incarnation lookup for an exact planning set."""

        ordered = tuple(dict.fromkeys(str(value) for value in record_ids))
        out: dict[str, str] = {}
        for offset in range(0, len(ordered), 400):
            batch = ordered[offset:offset + 400]
            if not batch:
                continue
            placeholders = ','.join('?' for _ in batch)
            out.update({
                str(row['id']): str(row['incarnation_id'])
                for row in self._connection().execute(
                    'SELECT id, incarnation_id FROM records '
                    f'WHERE id IN ({placeholders})',
                    batch,
                ).fetchall()
            })
        return out

    def _record_row(self, record_id: str):
        from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY

        return self._connection().execute(
            _OBSERVED_RECORDS_SQL + ' AND id=?',
            (PUBLICATION_EPOCH_KEY, record_id),
        ).fetchone()

    def get_record(self, record_id: str) -> MemoryRecord | None:
        """O(1) single-record read by primary key — NOT a full-store scan.

        ``read_records`` deserializes every row (O(store)); this reads exactly
        one via the ``id`` PK index. Because supersession is lossless (tombstones
        accumulate while the recallable set stays bounded), reading a specific
        record — e.g. a reaped supersession tombstone — must stay constant-time
        as the store grows. Returns terminal/superseded records too: state
        gating is a recall-layer concern, not a get-by-id concern.
        """
        row = self._record_row(record_id)
        if row is None:
            return None
        return self._decode_or_hold(row)

    def observe_record(self, record_id: str) -> ObservedMemory | None:
        """Read a body and its edit token in one SQL snapshot, or withhold both."""
        return self._observe_row(self._record_row(record_id))

    def observe_records(self) -> list[ObservedMemory]:
        """Read the full population and its tokens without decoding each body twice."""
        from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY

        rows = self._connection().execute(_OBSERVED_RECORDS_SQL, (PUBLICATION_EPOCH_KEY,)).fetchall()
        return [observed for row in rows if (observed := self._observe_row(row)) is not None]

    def _observe_row(self, row) -> ObservedMemory | None:
        from daecore.memory.canonical._revisions import observe

        if row is None:
            return None
        record = self._decode_or_hold(row)
        return observe(record, row) if record is not None else None

    @_requires_store_effect(Effect.MUTATE)
    def rotate_publication_epoch(self) -> None:
        """Retire old edit handles when a fenced replacement becomes publishable."""
        from daecore.memory.canonical._revisions import rotate_publication_epoch

        with mutation_transaction(self, [], []) as conn:
            rotate_publication_epoch(conn)

    def require_write_time(self, record_ids: Iterable[str], at: datetime) -> None:
        """Refuse a local change earlier than its records, current notes or retained events.

        Call under the canonical writer lock, before mutating storage. The
        event-time index includes removals whose citation set is now empty; a
        withdrawn note keeps no time. Receipt starts a new local clock
        boundary; carried source dates, those of a note still as it was
        carried included, remain provenance and cannot block an immediate
        edit. A note written or edited here counts again.
        """
        from daecore.memory.canonical.errors import MemoryWriteTimeError
        from daecore.memory.records.contracts import ANNOTATIONS_KEY

        at = parse_time(at)
        conn = self._connection()
        event_time = padded_time_sql('created_at')
        for record_id in dict.fromkeys(record_ids):
            row = conn.execute(
                'SELECT created_at, updated_at, invalid_at, payload FROM records WHERE id=?', (record_id,),
            ).fetchone()
            if row is None:
                continue
            times = [value for value in tuple(row)[:3] if value is not None]
            try:
                if any(not isinstance(value, str) or not value for value in times):
                    raise ValueError('missing stored date')
                stored_times = [parse_time(value) for value in times]
                receipt = conn.execute(
                    "SELECT rowid, payload FROM events WHERE record_id=? AND event_type='arrived' "
                    'ORDER BY rowid DESC LIMIT 1',
                    (record_id,),
                ).fetchone()
                local_clause = ' AND rowid >= ?' if receipt is not None else ''
                parameters = (record_id, receipt[0]) if receipt is not None else (record_id,)
                latest_event = conn.execute(
                    f'SELECT {event_time} AS at FROM events WHERE record_id=?{local_clause} '
                    f'ORDER BY {event_time} DESC LIMIT 1', parameters,
                ).fetchone()
                carried = set()
                if receipt is not None:
                    stored_times = []
                    carried = set(json.loads(receipt['payload'])['metadata']['carried_notes'])
                # A note records no event: its write time is stored with it.
                metadata = json.loads(row['payload']).get('metadata') or {}
                stored_times.extend(parse_time(note['at']) for note in metadata.get(ANNOTATIONS_KEY) or []
                                    if note['revision'] not in carried)
                if latest_event is not None:
                    if not isinstance(latest_event['at'], str) or not latest_event['at']:
                        raise ValueError('missing event date')
                    stored_times.append(parse_time(latest_event['at']))
                latest = max(stored_times)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                raise MemoryStoreIntegrityError(f'memory {record_id} has an invalid stored timestamp') from exc
            if at < latest:
                raise MemoryWriteTimeError.precedes(record_id, at, latest)

    def predecessors_of(self, record_id: str) -> list[MemoryRecord]:
        """Records whose ``superseded_by`` points at ``record_id`` — the reverse
        supersession edge, used to walk a correction chain backward from a head.

        Served from ``idx_records_superseded_by`` so it stays cheap as the
        tombstone set grows. Usually 0 or 1 row; >1 only under content-addressed
        convergence (two records corrected to the same winner id), which the
        caller resolves deterministically. Returns terminal/superseded rows
        (those ARE the predecessors); never the record itself.
        """
        conn = self._connection()
        rows = conn.execute(
            'SELECT r.id, r.payload FROM records r JOIN record_queries p ON p.id=r.id '
            f'JOIN record_queries w ON {succession_join_sql("p", "w")} WHERE w.id=? '
            'AND r.id NOT IN (SELECT record_id FROM record_holds)',
            (record_id,),
        ).fetchall()
        decoded = [self._decode_or_hold(row) for row in rows]
        return [record for record in decoded if record is not None]

    def record_exists(self, record_id: str) -> bool:
        """Identity-level presence check — held rows included.

        Erasure planning must be able to seal a quarantined record: its
        payload is unreadable, but its identity row is exactly what the
        erasure transaction deletes, so existence here is decided without
        decoding anything and without the hold exclusion serving reads apply.
        """
        row = self._connection().execute(
            'SELECT 1 FROM records WHERE id = ?', (record_id,),
        ).fetchone()
        return row is not None


    def query_revision(self) -> int:
        """Read only the changes that can invalidate a relevance snapshot."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_rows._QUERY_REVISION_KEY,),
        ).fetchone()
        value = row[0] if row is not None else '0'
        if not str(value).isdecimal():
            raise MemoryStoreIntegrityError('the canonical query revision is invalid')
        return int(value)


    def links_revision(self, scopes) -> int:
        """Canonical graph changes visible to these scopes, independent of indexing."""
        return _rows.links_revision(self._connection(), scopes)

    def activity_revision(self) -> tuple[int, int]:
        """Eligibility and committed activity changes, without scanning event history.

        An existing store starts at zero until its next activity write. Bodies
        and cursors are process-owned, so no persisted cache needs that store's
        historical event count. Record/erasure changes also advance query_revision.
        """
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_rows._ACTIVITY_REVISION_KEY,),
        ).fetchone()
        value = str(row[0]) if row is not None else '0'
        if not value.isascii() or not value.isdecimal():
            raise MemoryStoreIntegrityError('the canonical activity revision is invalid')
        return self.query_revision(), int(value)

    def record_revision(self) -> int:
        """Return the record-table revision without observing other tables."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key = ?',
            (_rows._RECORD_REVISION_KEY,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row[0])
        except (TypeError, ValueError) as exc:
            raise MemoryStoreIntegrityError(
                'memory record revision is malformed'
            ) from exc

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
                self._rebuild_reference_index_core(writer.connection)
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
            self._rebuild_reference_index_core(conn)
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

    def read_mirror_presence_states(self) -> dict[str, Any]:
        """Read durable native-mirror absence evidence."""

        return _mirrors.presence_states(self._connection())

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
            self._rebuild_reference_index_core(conn)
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
            self._rebuild_reference_index_core(conn)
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

    def erasure_generation_floor(self, *, connection=None) -> int:
        """The monotone completed-erasure floor this store proves existed."""
        row = (connection if connection is not None else self._connection()).execute(
            'SELECT value FROM daecore_meta WHERE key = ?',
            (ERASURE_GENERATION_FLOOR_META_KEY,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return max(0, int(str(row['value']).strip()))
        except (TypeError, ValueError) as exc:
            raise MemoryStoreIntegrityError(
                'the stored erasure-generation floor is malformed'
            ) from exc

    def publication_generation_floor(self) -> int:
        """Read fresh publication state using this owner's file/schema admission.

        No generation value or connection is retained. Reusing the existing
        integrity proof avoids a whole-store scan at preparation and handoff;
        a replacement or schema change still requires full validation.
        """
        with self.metadata_snapshot() as connection:
            return self.erasure_generation_floor(connection=connection)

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

    def query_occurrences_for_record(
        self,
        record_id: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Retained delivered-query occurrences naming ``record_id``, newest first."""
        return _returns.query_occurrences_for_record(self._connection(), record_id, limit=limit)

    def query_occurrence_count_for_record(self, record_id: str) -> int:
        """Exact retained delivered-query count naming ``record_id``."""
        return _returns.query_occurrence_count_for_record(self._connection(), record_id)

    def query_occurrence(self, occurrence_id: str) -> dict[str, Any] | None:
        """One occurrence with its retained result links, or None."""
        return _returns.query_occurrence(self._connection(), occurrence_id)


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

    def pending_projection(
        self,
        *,
        limit: int | None = None,
        max_attempts: int | None = None,
        newest_first: bool = False,
    ) -> list[ProjectionObligation]:
        return _projection.pending(
            self._connection(), limit=limit, max_attempts=max_attempts, newest_first=newest_first,
        )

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

    def is_record_held(self, record_id: str) -> bool:
        """Whether maintenance currently holds this record against mutation."""
        row = self._connection().execute(
            'SELECT 1 FROM record_holds WHERE record_id = ?', (record_id,),
        ).fetchone()
        return row is not None

    def name_targets(self, *, cancelled=None):
        return tuple(_name_history.read_targets(self._connection(), cancelled=cancelled))

    def name_assertion_targets(self, record_ids):
        return _name_history.assertion_targets(self._connection(), record_ids)

    def name_histories(self, record_ids):
        return _name_history.histories(self._connection(), record_ids)

    def name_history_revision(self):
        return _name_history.revision(self._connection())

    def name_reviews(self, record_ids):
        return _name_history.reviews(self._connection(), record_ids)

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

    def facet_labels(self, digests: Iterable[bytes], *, contract: str) -> dict[bytes, StoredLabel]:
        """The labels stored for these inputs under ``contract``; an unlabeled input is absent."""
        return _facet_labels.read(self._connection(), digests, contract=contract)

    def facet_label_count(self) -> int:
        """All retained derived labels, including superseded inference contracts."""
        return int(self._connection().execute('SELECT COUNT(*) FROM facet_labels').fetchone()[0])

    def owed_memory_inputs(self, *, contract: str, now: datetime, limit: int) -> list[tuple[str, bytes]]:
        """Records whose input still lacks a label under ``contract`` and is due for an attempt."""
        return _facet_labels.owed_records(self._connection(), contract=contract, now=now, limit=limit)

    def owed_memory_digests(self, *, contract: str) -> dict[bytes, int]:
        """Each memory input still lacking a label under ``contract``, with its record count."""
        return _facet_labels.owed_record_inputs(self._connection(), contract=contract)

    def facet_label_retries(self, *, contract: str) -> dict[bytes, datetime]:
        """When each input that failed under ``contract`` may be attempted again."""
        return _facet_labels.retries(self._connection(), contract=contract)

    def label_revision(self) -> int:
        return _facet_labels.revision(self._connection())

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

    def pending_projection_observations(self, *, limit: int | None = None) -> list[ObservedMemory]:
        """Records behind pending upsert obligations, oldest-first.

        Capped at the drainer's retry budget on purpose. A dead-lettered row
        (attempts at or past the cap) will never be projected by the drainer,
        so it is NOT an acknowledged-but-imminently-indexed write; serving it
        here made a permanently failing record occupy a reserved recall slot
        for the life of the store, invisible to the very drainer expected to
        clear it.

        ``limit`` selects the NEWEST obligations and the result is returned in
        oldest-first order, so a bounded read cannot starve the most recent
        write.
        """
        items = self.pending_projection(
            limit=limit,
            max_attempts=MAX_PROJECTION_ATTEMPTS,
            newest_first=limit is not None,
        )
        if limit is not None:
            items = list(reversed(items))
        out: list[ObservedMemory] = []
        for item in items:
            if item.op != 'upsert':
                continue
            observation = self.observe_record(item.record_id)
            if observation is not None:
                out.append(observation)
        return out


    # ------------------------------------------------------------------
    # Public API — events
    # ------------------------------------------------------------------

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

    def carried_correction_dates(self) -> list[tuple[str, dict]]:
        """Only correction-date metadata, without decoding unrelated memory bodies."""
        from daecore.memory.records.contracts import SAC_FIRST_RECORDED_KEY

        path = '$.metadata.' + SAC_FIRST_RECORDED_KEY
        return [(str(row[0]), json.loads(row[1])) for row in self._connection().execute(
            "SELECT id,json_extract(payload,?) FROM records WHERE json_type(payload,?)='object' ORDER BY id",
            (path, path),
        )]

    def has_held_records(self) -> bool:
        """Whether unreadable retained rows prevent a complete reference proof."""
        return self._connection().execute('SELECT 1 FROM record_holds LIMIT 1').fetchone() is not None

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

    def predecessor_ids(self, record_id: str, *, after: str, limit: int, consent: dict) -> list[str]:
        """One visible page of a replacement's predecessors, before hydration."""
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql(consent, alias='p')
        rows = self._connection().execute(
            f'SELECT p.id FROM record_queries p JOIN record_queries w ON {succession_join_sql("p", "w")} '
            f'WHERE w.id=? AND p.id>? AND {eligible} ORDER BY p.id LIMIT ?',
            (record_id, after, *parameters, limit),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def predecessor_count(self, record_id: str, *, consent: dict) -> int:
        """Count the same visible predecessor population without reading bodies."""
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql(consent, alias='p')
        row = self._connection().execute(
            f'SELECT COUNT(*) FROM record_queries p JOIN record_queries w ON {succession_join_sql("p", "w")} '
            f'WHERE w.id=? AND {eligible}', (record_id, *parameters),
        ).fetchone()
        return int(row[0])

    # ------------------------------------------------------------------
    # Continuity transfer: one coherent read-only snapshot, one empty-store publication.
    # ------------------------------------------------------------------

    # The families a transfer publishes plus the state that only exists for
    # them (holds, obligations, references, classifier stamps, and mirror
    # reconciliation). Query occurrences and response writes are retrieval
    # history that a registered corpus workspace can produce without a memory
    # record, so they do not make the destination non-empty. Result links are
    # allowed only when they name corpus evidence.

    def transfer_population_is_empty(self) -> bool:
        """Whether every canonical family that a transfer publishes is empty."""
        return _transfer.population_is_empty(self._connection())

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
    # Internal whole-store operations used by the lifecycle engine.
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Row-builders — explicit-column projection from dataclass.to_dict()
# ----------------------------------------------------------------------


__all__ = [
    'DURABLE_REFERENCE_INDEX_REVISION',
    'STORE_FILENAME',
    'EncryptedDbUnavailable',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'CanonicalDatabase',
    'StoredLabel',
]
