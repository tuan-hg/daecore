"""Encrypted canonical generated-memory backend.

Public API matches the public surface used by :class:`MemoryStore` and
the final-erasure engine:

  - ``read_records()`` / ``read_events()``
  - ``commit_record_events(records, events)`` — the one ordinary
    lifecycle mutation: records, their typed events and
    projection obligations in a single transaction
  - ``commit_lifecycle_state(record, event=None)`` — an event-free repair or
    audited tier change whose fields do not enter the retrieval projection
  - the specialized atomic transactions (remember, correction, delivery
    return recording, mirror reconciliation, native-mirror removal, permanent erasure,
    continuity-transfer publication), each of which touches additional tables
    or carries its own idempotency and recovery contract
  - ``list_events()``

There is no general whole-table record or event writer: a semantic
record change commits its lifecycle event in the same transaction. The sole
event-free exception repairs stale materialized lifecycle fields from history
that is already durable.

The backend serializes every record, event, and edge as its canonical
``to_dict()`` JSON form. Explicit current-schema columns support indexed
queries without parsing the payload; ``from_dict`` remains the single
rehydration boundary.

Lock semantics: the SQLCipher database has its own SQLite WAL coordinator,
but the operator-facing ``MemoryStoreLockTimeout`` / ``MemoryStoreWriteError``
exceptions remain authoritative — :class:`MemoryStore._locked` is the
mutex callers acquire around multi-write transactions (erasure execution,
multi-record activation). The backend does not duplicate that lock; it
delegates to the store-level lock and lets SQLite WAL handle low-level
serialization.
"""
from __future__ import annotations

import hmac
import json
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

from daecore import read_posture
from daecore.memory.canonical import (
    _erasure,
    _history,
    _mirrors,
    _projection,
    _returns,
    _rows,
    _transfer,
)
from daecore.memory.canonical._erasure import ErasureCommitCounts
from daecore.memory.canonical.citation_index import write_event_citations, write_record_citations
from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.canonical.errors import (
    MAX_PROJECTION_ATTEMPTS,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    write_record_query,
)
from daecore.memory.canonical.reference_cleanup import (
    event_reference_rows,
    record_reference_rows,
)
from daecore.memory.canonical.retry_outcomes import (
    current_invocation,
    mutation_transaction,
)
from daecore.memory.canonical.store_schema import (
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.lifecycle import OUTCOME_DUPLICATE
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    ProjectionObligation,
    format_time,
    parse_time,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]
DURABLE_REFERENCE_INDEX_REVISION = 6
"""Semantic revision of the reconstructible durable-reference projection."""
_REFERENCE_INDEX_STATE_KEY = 'durable_reference_index_revision'


@dataclass(frozen=True)
class RecordPopulationPreview:
    """Read-only validation census used by classifier recovery preview."""

    records: tuple[MemoryRecord, ...]
    held_count: int
    records_requiring_hold: int


def _requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            return method(self, *args, **kwargs)

        return guarded

    return decorate

STORE_FILENAME = 'store.enc'
"""Per-project encrypted store filename under <memory_dir>/."""


class SqlcipherBackend:
    """The canonical generated-memory backend.

    The high-level :class:`MemoryStore` resolves the canonical directory and
    key before construction. The SQLCipher connection opens lazily on first
    use after the active-filesystem guard runs.

    Durable assurance events live in the installation-wide encrypted
    assurance ledger, outside individual project stores.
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

        Lazy open so a backend instance that is never read does not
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
            store_existed = self.store_path.exists()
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
                    init_encrypted_schema(conn)
            if self._mode != 'recovery-ro':
                # These projections can wait; schema and erasure checks cannot.
                # Retry on the same cached backend's first writable access.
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
        from daecore.memory.records.coordinates import has_complete_facet_stamp
        from daecore.memory.records.schema import classification_eligible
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
                anchor_row = conn.execute(
                    "SELECT value FROM daecore_meta WHERE key = 'classifier_version'"
                ).fetchone()
                current_anchor = str(anchor_row[0]) if anchor_row is not None else None
                classifier_anchor_invalid = False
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
                    queued_classification = conn.execute(
                        "SELECT 1 FROM projection_outbox WHERE record_id=? AND op='classify'",
                        (record_id,),
                    ).fetchone()
                    if queued_classification is None or not classification_eligible(record):
                        _rows.enqueue_projection(
                            conn,
                            record_id,
                            'upsert' if record.is_current else 'delete',
                        )
                    if current_anchor is not None:
                        classifier_anchor_invalid |= not (
                            record.classifier_version == current_anchor
                            and has_complete_facet_stamp(
                                record.content_types,
                                record.facet_posteriors,
                                record.classifier_version,
                                record.tau_version,
                            )
                        )
                if classifier_anchor_invalid:
                    # A released row whose exact stamp does not match the
                    # store-wide anchor was outside the proven population.
                    # Current, complete rows preserve the anchor instead of
                    # forcing an unnecessary full-store reclassification.
                    conn.execute(
                        "DELETE FROM daecore_meta WHERE key = 'classifier_version'"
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
                    record_reference_rows(payload)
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
                    event_reference_rows(payload)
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
                    # Canonical eligibility hides the held record immediately.
                    # Retain its first-classification job for repair instead
                    # of replacing it with disposable index cleanup.
                    if not self.has_pending_classification(record_id):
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

    def projection_worker_backend(self) -> SqlcipherBackend:
        """Return an independent connection owner for the outbox worker.

        The canonical store and background projector must never share one
        SQLite connection: a worker-side commit could otherwise commit or
        roll back a request transaction in another thread. The key remains
        encapsulated inside this backend boundary. Provision the canonical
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

    def attach_query_snapshot(self, connection: Any, *, link_scopes=None, include_metadata: bool = False) -> None:
        """Expose this validated snapshot to an index reader's native SQL.

        The caller owns the read-only outer transaction and must detach
        ``canonical_memory`` after rolling it back. The key stays here. Both
        connections must observe the same eligibility revision before ranking;
        their ordinary closing checks still detect a later canonical write.
        Metadata consumers also bind the full record revision so annotation,
        attribution and facet predicates cannot see newer data than hydration.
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
        conn = open_encrypted_db(self.store_path, self._key, mode='recovery-ro')
        deadline = time.monotonic() + timeout_seconds
        try:
            conn.execute('PRAGMA busy_timeout=100')
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            conn.execute('BEGIN')
            self._admission.verify(conn, identity)
            yield conn
            if file_identity(self.store_path) != identity:
                raise MemoryStoreIntegrityError('memory store changed during observation')
        finally:
            conn.close()

    def inventory_counts(self, *, consent, now, timeout_seconds: float = 2.0) -> dict:
        from daecore.memory import inventory

        with self.metadata_snapshot(timeout_seconds=timeout_seconds) as connection:
            return inventory.counts(connection, consent=consent, now=now)

    def read_records_exact(self) -> dict[str, MemoryRecord]:
        """Return every stored record or refuse an incomplete read.

        Ordinary serving may quarantine one malformed row and continue with
        the healthy corpus. Export and other custody boundaries cannot make
        that trade: silently omitting a held or newly malformed row would
        produce a success-shaped incomplete artifact.
        """

        conn = self._connection()
        stored_count = int(
            conn.execute('SELECT COUNT(*) FROM records').fetchone()[0]
        )
        records = self.read_records()
        if len(records) != stored_count:
            held_count = int(
                conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0]
            )
            raise MemoryStoreIntegrityError(
                'complete memory read refused: '
                f'{stored_count} stored record(s), {len(records)} readable, '
                f'{held_count} held; run `daecore doctor --verbose`'
            )
        return records


    def read_native_mirror_record_ids(
        self,
        consent_key: str | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Return exact native-mirror identities, including held rows."""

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

    def preview_record_population(self) -> RecordPopulationPreview:
        """Decode readable rows without creating holds or mutating the store."""
        from daecore.memory.canonical.record_holds import decode_record

        conn = self._connection()
        held_ids = {
            str(row['record_id'])
            for row in conn.execute('SELECT record_id FROM record_holds').fetchall()
        }
        records: list[MemoryRecord] = []
        requiring_hold = 0
        for row in conn.execute(
            'SELECT id, payload FROM records ORDER BY id'
        ).fetchall():
            if str(row['id']) in held_ids:
                continue
            record, failure = decode_record(str(row['id']), row['payload'])
            if failure is not None:
                requiring_hold += 1
            elif record is not None:
                records.append(record)
        return RecordPopulationPreview(
            records=tuple(records),
            held_count=len(held_ids),
            records_requiring_hold=requiring_hold,
        )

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

    def get_record(self, record_id: str) -> MemoryRecord | None:
        """O(1) single-record read by primary key — NOT a full-store scan.

        ``read_records`` deserializes every row (O(store)); this reads exactly
        one via the ``id`` PK index. Because supersession is lossless (tombstones
        accumulate while the recallable set stays bounded), reading a specific
        record — e.g. a reaped supersession tombstone — must stay constant-time
        as the store grows. Returns terminal/superseded records too: state
        gating is a recall-layer concern, not a get-by-id concern.
        """
        conn = self._connection()
        row = conn.execute(
            'SELECT id, payload FROM records WHERE id = ? '
            'AND id NOT IN (SELECT record_id FROM record_holds)',
            (record_id,),
        ).fetchone()
        if row is None:
            return None
        return self._decode_or_hold(row)

    def require_write_time(self, record_ids: Iterable[str], at: datetime) -> None:
        """Refuse a local change earlier than its records or retained events.

        Call under the canonical writer lock, before mutating storage. The
        event-time index includes withdrawals whose active note/citation set
        is now empty. Receipt starts a new local clock boundary; carried
        source dates remain provenance and cannot block an immediate edit.
        """
        from daecore.memory.canonical.errors import MemoryWriteTimeError

        at = parse_time(at)
        conn = self._connection()
        event_time = padded_time_sql('created_at')
        for record_id in dict.fromkeys(record_ids):
            row = conn.execute(
                'SELECT created_at, updated_at, invalid_at FROM records WHERE id=?', (record_id,),
            ).fetchone()
            if row is None:
                continue
            times = [value for value in row if value is not None]
            try:
                if any(not isinstance(value, str) or not value for value in times):
                    raise ValueError('missing stored date')
                stored_times = [parse_time(value) for value in times]
                receipt = conn.execute(
                    "SELECT rowid FROM events WHERE record_id=? AND event_type='arrived' ORDER BY rowid DESC LIMIT 1",
                    (record_id,),
                ).fetchone()
                local_clause = ' AND rowid >= ?' if receipt is not None else ''
                parameters = (record_id, receipt[0]) if receipt is not None else (record_id,)
                latest_event = conn.execute(
                    f'SELECT {event_time} AS at FROM events WHERE record_id=?{local_clause} '
                    f'ORDER BY {event_time} DESC LIMIT 1', parameters,
                ).fetchone()
                if receipt is not None:
                    stored_times = []
                if latest_event is not None:
                    if not isinstance(latest_event['at'], str) or not latest_event['at']:
                        raise ValueError('missing event date')
                    stored_times.append(parse_time(latest_event['at']))
                latest = max(stored_times)
            except (ValueError, TypeError, OverflowError) as exc:
                raise MemoryStoreIntegrityError(f'memory {record_id} has an invalid stored timestamp') from exc
            if at < latest:
                raise MemoryWriteTimeError(
                    f'the clock time {format_time(at)} precedes retained state at {format_time(latest)} '
                    f'for {record_id}; no change was saved. Correct the clock or wait until that time. '
                    'Existing timestamps were preserved.'
                )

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
            'SELECT id, payload FROM records WHERE superseded_by = ? '
            'AND id NOT IN (SELECT record_id FROM record_holds)',
            (record_id,),
        ).fetchall()
        decoded = [self._decode_or_hold(row) for row in rows]
        return [record for record in decoded if record is not None]

    def historical_versions_at(self, head_id: str, at: datetime):
        """Stream the versions the store actually held at an instant.

        Validity comes from the append-only event log, never from the record's
        mutable columns. A revert restores ``invalid_at`` and ``superseded_by``
        in place, so a column-derived interval rewrites the past every time a
        correction is undone; the log keeps the supersession AND its revert, so
        a record can hold several disjoint intervals and each one stays true.

        Lineage is the correction graph. No arbitrary chain-depth cutoff may
        turn an older, retained version into a false out-of-period result, and
        UNION terminates even corrupt cycles. A held row and an uncommitted
        mint are fenced by current state rather than by an interval: neither is
        history. The caller owns the enclosing query snapshot. An unreadable
        matching version yields None so the caller can disclose incomplete
        coverage.
        """
        conn = self._connection()
        matched = _history.matching_versions(conn, head_id, at)
        if not matched:
            return
        cursor = None
        try:
            placeholders = ','.join('?' for _ in matched)
            cursor = conn.execute(
                f'SELECT r.id, r.payload FROM records r WHERE r.id IN ({placeholders}) '
                'AND r.id NOT IN (SELECT record_id FROM record_holds) '
                'AND r.pending_winner_for IS NULL '
                'ORDER BY r.created_at, r.id',
                tuple(sorted(matched)),
            )
            while rows := cursor.fetchmany(64):
                for row in rows:
                    try:
                        record = self._decode_or_hold(row)
                    except MemoryStoreIntegrityError:
                        record = None
                    yield record
        finally:
            if cursor is not None:
                cursor.close()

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

    def held_record_ids(self) -> set[str]:
        """Ids of every quarantined record row."""
        return {
            str(row['record_id'])
            for row in self._connection().execute(
                'SELECT record_id FROM record_holds'
            ).fetchall()
        }

    def held_record_erasure_rows(self) -> list[tuple[str, str, str]]:
        """Held identity, incarnation, and raw payload for scope planning.

        Workspace erasure must include quarantined rows when their retained
        payload still proves workspace attribution. It never treats a failed
        decode as absence, and it reports rows whose attribution cannot be
        read instead of guessing.
        """

        return [
            (str(row['id']), str(row['incarnation_id']), str(row['payload']))
            for row in self._connection().execute(
                'SELECT record.id, record.incarnation_id, record.payload '
                'FROM records AS record JOIN record_holds AS hold '
                'ON hold.record_id = record.id ORDER BY record.id'
            ).fetchall()
        ]

    def predecessor_ids_of(self, record_id: str) -> list[str]:
        """Reverse supersession edge over the indexed column — held included.

        ``predecessors_of`` serves recall and excludes quarantined rows; this
        identity-level variant exists for erasure planning, where a held
        predecessor revision must still enter the sealed record set. No
        payload is decoded.
        """
        return [
            str(row['id'])
            for row in self._connection().execute(
                'SELECT id FROM records WHERE superseded_by = ?',
                (record_id,),
            ).fetchall()
        ]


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
        stamp_entry: dict[str, Any] | None = None,
        extra_events: tuple[MemoryEvent, ...] | list[MemoryEvent] = (),
        classify: bool = False,
    ) -> None:
        """Atomically persist a remember result and its projection obligation.

        ``extra_events`` are further events the same write minted, such as
        the citation change that accompanies a creation; they land in the
        same transaction or not at all. With ``classify`` the record's first
        classification is queued as a durable stage bound to this exact
        incarnation and content; publication then derives from that stage
        instead of being queued here.
        """
        with mutation_transaction(self, [record], [event, *extra_events]) as conn:
            if classify:
                _rows.enqueue_projection(
                    conn, record.id, 'classify',
                    incarnation_id=str(record.incarnation_id),
                    content_revision=str(record.correction_revision_identity),
                )
            _rows.upsert_record(conn, record, force_projection=True)
            _rows.insert_event(conn, event)
            for extra in extra_events:
                _rows.insert_event(conn, extra)
            if stamp_entry is not None:
                _rows.append_stamp(conn, stamp_entry)

    @_requires_store_effect(Effect.MUTATE)
    def commit_record_events(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
    ) -> None:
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
        with mutation_transaction(self, records, events) as conn:
            for record in records:
                _rows.upsert_record(conn, record, force_projection=True)
            _rows.insert_events(conn, events)

    @_requires_store_effect(Effect.MUTATE)
    def commit_lifecycle_state(
        self,
        record: MemoryRecord,
        event: MemoryEvent | None = None,
    ) -> None:
        """Persist lifecycle state without projecting unchanged retrieval fields.

        Tier recovery either repairs materialized fields from unchanged event
        history or appends one ``TIER_MODE_CHANGED`` event. Tier and attention
        are absent from ``memory.index_projection``, so queuing an embedding
        and index write would produce byte-identical retrieval state. The
        caller holds the canonical writer lock while this transaction commits.
        The shared record writer still queues any text or eligibility change.
        """
        if event is not None and event.record_id != record.id:
            raise ValueError('lifecycle event must name the changed record')
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            _rows.upsert_record(conn, record)
            if event is not None:
                _rows.insert_event(conn, event)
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
    ) -> None:
        """Atomically persist one correction transaction.

        Annotation changes canonical metadata only, so its caller disables
        extra projection work. Text and eligibility changes always queue their
        projection, even when the caller disables an explicit restamp.
        """

        with mutation_transaction(self, records, events) as conn:
            for record in records:
                _rows.upsert_record(conn, record, force_projection=enqueue_projection)
            _rows.insert_events(conn, events)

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
            current_ids = set(_mirrors.record_ids(conn, consent_key).get(consent_key, ()))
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
            counts = _erasure.remove(conn, target_map, erasure_generation=erasure_generation)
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

    # ------------------------------------------------------------------
    # Completed response writes and encrypted query history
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

        Inserts the unique response id, the encrypted query occurrence, its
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
    # Durable projection outbox + encrypted classifier stamp ledger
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
        include_held_classification: bool = True,
    ) -> list[ProjectionObligation]:
        return _projection.pending(
            self._connection(), limit=limit, max_attempts=max_attempts,
            newest_first=newest_first, include_held_classification=include_held_classification,
        )

    @contextmanager
    def _projection_transaction(self):
        """Own a worker write without ever committing a request's transaction."""
        if current_invocation(self) is not None:
            raise RuntimeError('projection bookkeeping requires an independent worker connection')
        conn = self._connection()
        if conn.in_transaction:
            raise RuntimeError('projection connection already has an active transaction')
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
                error.add_note(f'projection rollback failed: {cleanup_error}')
                with self._conn_lock:
                    self._conn = None
                    try:
                        conn.close()
                    except BaseException as close_error:  # noqa: BLE001 - the original failure is raised with this one noted
                        error.add_note(f'projection connection close failed: {close_error}')
            raise

    @_requires_store_effect(Effect.MUTATE)
    def complete_projection(self, seq: int) -> None:
        with self._projection_transaction() as conn:
            conn.execute('DELETE FROM projection_outbox WHERE seq = ?', (seq,))

    def is_record_held(self, record_id: str) -> bool:
        """Whether maintenance currently holds this record against mutation."""
        row = self._connection().execute(
            'SELECT 1 FROM record_holds WHERE record_id = ?', (record_id,),
        ).fetchone()
        return row is not None

    def has_pending_classification(self, record_id: str) -> bool:
        """Whether a classification stage is still queued for this record.

        A stage that spent its budget has become a plain publication, so
        readiness reports such a record unavailable and leaves it for
        ``reclassify`` instead of promising a stamp.
        """
        row = self._connection().execute(
            "SELECT 1 FROM projection_outbox WHERE record_id = ? AND op = 'classify'",
            (record_id,),
        ).fetchone()
        return row is not None

    @_requires_store_effect(Effect.MUTATE)
    def commit_classification(
        self,
        seq: int,
        record: MemoryRecord | None,
        events: list[MemoryEvent],
        *,
        stamp_entry: dict[str, Any] | None = None,
    ) -> bool:
        """Finish one classification stage, fenced on its own sequence.

        The stage row is deleted first, by exact sequence; a row that a newer
        obligation already replaced leaves nothing to delete, and then
        nothing is written. Otherwise the record (already carrying the stamp
        the caller applied under the writer lock), its events, and the
        stamp ledger entry commit together with the publication obligation
        the completed stage derives. Returns whether the stage was current.
        """
        with self._projection_transaction() as conn:
            return _projection.classify(conn, seq, record, events, stamp_entry=stamp_entry)

    @_requires_store_effect(Effect.MUTATE)
    def record_projection_failure(
        self,
        seq: int,
        error: str,
        *,
        spend_attempt: bool = True,
    ) -> None:
        with self._projection_transaction() as conn:
            return _projection.record_failure(conn, seq, error, spend_attempt=spend_attempt)

    def pending_projection_records(self, *, limit: int | None = None) -> list[MemoryRecord]:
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
        out: list[MemoryRecord] = []
        for item in items:
            # A record behind a classification stage is just as unprojected
            # as one behind a plain upsert; its publication follows the stage.
            if item.op not in {'upsert', 'classify'}:
                continue
            record = self.get_record(item.record_id)
            if record is not None:
                out.append(record)
        return out


    def read_stamp_ledger(self) -> list[dict[str, Any]]:
        return [
            json.loads(row['payload'])
            for row in self._connection().execute(
                'SELECT payload FROM stamp_ledger ORDER BY seq ASC'
            ).fetchall()
        ]

    # ------------------------------------------------------------------
    # Public API — events
    # ------------------------------------------------------------------

    def read_events(self) -> list[MemoryEvent]:
        return self.list_events()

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
            "AND json_extract(payload, '$.metadata.correction_id') < ? AND event_type = ? "
            f'AND EXISTS (SELECT 1 FROM record_queries r WHERE r.id = events.record_id AND {eligible}) '
            'ORDER BY correction_id LIMIT ?',
            (prefix, upper, MemoryEventType.SUPERSEDED.value, *parameters, limit),
        )]

    def correction_events(self, correction_id: str) -> list[MemoryEvent]:
        """The exact operation's supersession and revert events, in append order.

        Keep every participant here, including a held merge target: the undo
        must refuse the whole operation if any target cannot be restored.
        """
        rows = self._connection().execute(
            "SELECT payload FROM events WHERE json_extract(payload, '$.metadata.correction_id') = ? "
            'AND event_type IN (?, ?) ORDER BY rowid',
            (correction_id, MemoryEventType.SUPERSEDED.value, MemoryEventType.CORRECTION_REVERTED.value),
        )
        return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]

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
            events[str(row['record_id'])].append(
                MemoryEvent.from_dict(json.loads(row['payload']))
            )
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

    def replacement_kind(self, retired_id: str, winner_id: str, correction_id: str | None) -> str:
        """The specific standing correction's label, even for a reused winner."""
        row = self._connection().execute(
            "SELECT json_extract(payload, '$.metadata.merge') FROM events "
            "WHERE record_id=? AND event_type='superseded' "
            "AND json_extract(payload, '$.metadata.correction_id')=? "
            "AND json_extract(payload, '$.metadata.winner_id')=? LIMIT 1",
            (retired_id, correction_id, winner_id),
        ).fetchone()
        if row is None:
            raise MemoryStoreIntegrityError('the standing replacement has no matching correction event')
        return 'merge' if row[0] else 'replace'

    def predecessor_ids(self, record_id: str, *, after: str, limit: int, consent: dict) -> list[str]:
        """One visible page of a replacement's predecessors, before hydration."""
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql(consent)
        rows = self._connection().execute(
            'SELECT p.id FROM records p JOIN record_queries r ON r.id=p.id '
            f'WHERE p.superseded_by=? AND p.id>? AND {eligible} ORDER BY p.id LIMIT ?',
            (record_id, after, *parameters, limit),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def annotation_history(self, record_id: str, *, limit: int) -> list[MemoryEvent]:
        """A bounded note-event read, excluding unrelated usage and lifecycle work.

        Each event-type lane takes at most the requested bound before merging
        by append order. Receipt snapshots separate foreign from local clocks;
        revision tokens still own the order inside each note's edit chain.
        The caller requests one extra row when detecting exhaustion.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError('annotation history limit must be a positive integer')
        lanes = ('annotated', 'annotation_edited', 'annotation_withdrawn', 'arrived')
        rows = []
        for kind in lanes:
            rows.extend(self._connection().execute(
                'SELECT rowid, payload FROM events WHERE record_id=? AND event_type=? ORDER BY rowid LIMIT ?',
                (record_id, kind, limit),
            ).fetchall())
        rows.sort(key=lambda row: row['rowid'])
        rows = rows[:limit]
        try:
            return [MemoryEvent.from_dict(json.loads(row['payload'])) for row in rows]
        except (TypeError, ValueError, KeyError) as exc:
            raise MemoryStoreIntegrityError('retained annotation history is unreadable') from exc

    def _recent_events(self, *, max_bytes: int | None = None) -> list[MemoryEvent]:
        """Return recent events for the engine's intake-pressure check.

        The intake-pressure heuristic walks newest-first and accumulates
        ``LENGTH(payload)`` bytes, including the row that crosses the budget.
        With no byte budget it uses the established bounded row cap.
        """
        conn = self._connection()
        if max_bytes is None:
            # No byte budget: use the established bounded row cap.
            rows = conn.execute(
                'SELECT payload FROM events ORDER BY rowid DESC LIMIT 5000'
            ).fetchall()
        else:
            # Walk newest-first; accumulate payload byte sizes; stop once
            # the byte budget is exhausted.  Include the row that first
            # crosses the threshold so boundary behavior stays conservative.
            rows = conn.execute(
                'SELECT payload, LENGTH(payload) AS payload_len '
                'FROM events ORDER BY rowid DESC'
            ).fetchall()
            selected: list = []
            accumulated = 0
            for row in rows:
                selected.append(row)
                accumulated += row['payload_len']
                if accumulated >= max_bytes:
                    break
            rows = selected

        out: list[MemoryEvent] = []
        for row in rows:
            try:
                out.append(MemoryEvent.from_dict(json.loads(row['payload'])))
            except (json.JSONDecodeError, ValueError):
                continue
        # Restore append order after the newest-first bounded scan.
        out.reverse()
        return out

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

    # ------------------------------------------------------------------
    # Store-wide meta k/v (inside store.enc)
    # ------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        """Read one row from the encrypted ``daecore_meta`` k/v table, or
        ``None`` when absent. The table is created by ``init_encrypted_schema``
        on every connection open, so this is safe on a fresh store. Backend
        value lives inside ``store.enc``."""
        conn = self._connection()
        row = conn.execute(
            'SELECT value FROM daecore_meta WHERE key = ?', (key,)
        ).fetchone()
        return row['value'] if row is not None else None

    @_requires_store_effect(Effect.MUTATE)
    def set_meta(self, key: str, value: str) -> None:
        """Upsert one row into the encrypted ``daecore_meta`` table.

        Plain last-writer-wins string UPSERT — deliberately NOT the
        monotonic-integer guard ``init_encrypted_schema`` uses for
        ``encrypted_schema_version`` (a classifier-bundle tag is a string, so
        ``CAST(... AS INTEGER)`` would collapse it to 0 and the guard would
        drop every write). ``daecore_meta`` is separate from snapshot-owned
        tables; ``BEGIN IMMEDIATE`` serializes it against concurrent writers."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute(
                'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                (key, value),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


# ----------------------------------------------------------------------
# Row-builders — explicit-column projection from dataclass.to_dict()
# ----------------------------------------------------------------------


# --------------------------------------------------------------------------
# Historical validity — reconstructed from the append-only correction log
# --------------------------------------------------------------------------


__all__ = [
    'DURABLE_REFERENCE_INDEX_REVISION',
    'STORE_FILENAME',
    'EncryptedDbUnavailable',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'SqlcipherBackend',
]
