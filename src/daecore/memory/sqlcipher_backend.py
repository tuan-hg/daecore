"""Encrypted canonical generated-memory backend.

Public API matches the public surface used by :class:`MemoryStore` and
the final-erasure engine:

  - ``read_records()`` / ``read_events()`` / ``read_edges()``
  - ``commit_record_events(records, events, edges=None)`` — the one ordinary
    lifecycle mutation: records, their typed events, optional topology, and
    projection obligations in a single transaction
  - ``commit_lifecycle_state(record, event=None)`` — an event-free repair or
    audited tier change whose fields do not enter the retrieval projection
  - the specialized atomic transactions (remember, correction, delivery
    settlement, mirror reconciliation, native-mirror removal, permanent erasure,
    continuity-transfer publication), each of which touches additional tables
    or carries its own idempotency and recovery contract
  - ``list_events()`` / ``list_edges()`` / ``last_observed_at()``

There is no general whole-table record, event, or edge writer: a semantic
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
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

from daecore.evidence_identity import EvidenceKind
from daecore.memory.backend_errors import (
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.lifecycle import OUTCOME_COMMITTED, OUTCOME_DUPLICATE
from daecore.memory.reference_cleanup import (
    owned_event_references,
    owned_record_references,
    scrub_event_fields,
    scrub_record_fields,
    scrub_record_references,
)
from daecore.memory.schema import (
    ACTIVITY_EVENT_TYPES,
    MemoryEdge,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    ProjectionObligation,
    format_time,
    parse_time,
    utc_now,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.encrypted import (
    EncryptedDbUnavailable,
    open_encrypted_db,
)
from daecore.storage.encrypted_schema import (
    RECORD_COLUMNS,
    init_encrypted_schema,
    validate_encrypted_schema,
)

from daecore.storage.query_projection import write_event_activity, write_record_query

_RECORD_INSERT_SQL = (
    "INSERT INTO records ("
    + ", ".join(RECORD_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in RECORD_COLUMNS)
    + ") ON CONFLICT(id) DO UPDATE SET "
    + ", ".join(f"{column}=excluded.{column}" for column in RECORD_COLUMNS if column != 'id')
    + " RETURNING rowid"
)


_EVENT_INSERT_SQL = (
    'INSERT INTO events ('
    'event_id, record_id, event_type, created_at, reason, '
    'schema_version, payload'
    ') VALUES (?,?,?,?,?,?,?) RETURNING rowid'
)

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]
_RECORD_REVISION_KEY = 'record_revision'
_QUERY_REVISION_KEY = 'query_revision'
_ACTIVITY_REVISION_KEY = 'activity_event_revision'
_ERASURE_FLOOR_KEY = ERASURE_GENERATION_FLOOR_META_KEY
DURABLE_REFERENCE_INDEX_REVISION = 2
"""Semantic revision of the reconstructible durable-reference projection."""
_REFERENCE_INDEX_STATE_KEY = 'durable_reference_index_revision'


@dataclass
class ErasureCommitCounts:
    """What one committed erasure transaction actually removed."""

    records_deleted: int = 0
    events_deleted: int = 0
    edges_deleted: int = 0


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
        from daecore.storage.read_pool import ReadPool

        self._query_readers = ReadPool(self._open_query_reader)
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
        if self._conn is not None:
            return self._conn
        with self._conn_lock:
            if self._conn is not None:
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
        conn = open_encrypted_db(
            self.store_path,
            self._key,
            mode=self._mode,
            durability='full',
        )
        try:
            if not store_existed:
                init_encrypted_schema(conn)
            else:
                validate_encrypted_schema(conn)
            if self._mode != 'recovery-ro':
                if store_existed:
                    self._revalidate_stale_holds(conn)
                self._converge_reference_index(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    def _revalidate_stale_holds(self, conn: Any) -> None:
        """Release only exact held bytes that pass the current validator."""

        from daecore.memory.record_holds import (
            decode_record,
            payload_sha256,
            record_revalidation_failure,
            release_hold,
            runtime_identity,
            stale_holds,
        )
        from daecore.memory.schema import has_complete_facet_stamp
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
                    self._enqueue_projection_core(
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
        for row in conn.execute('SELECT id, payload FROM records ORDER BY id'):
            try:
                payload = json.loads(row['payload'])
                references = (
                    owned_record_references(payload)
                    if isinstance(payload, dict)
                    else set()
                )
            except (TypeError, ValueError, RecursionError):
                references = set()
            cls._replace_reference_index_core(
                conn,
                owner_kind='record',
                owner_id=str(row['id']),
                references=references,
            )
        for row in conn.execute('SELECT event_id, payload FROM events ORDER BY rowid'):
            try:
                payload = json.loads(row['payload'])
                references = (
                    owned_event_references(payload)
                    if isinstance(payload, dict)
                    else set()
                )
            except (TypeError, ValueError, RecursionError):
                references = set()
            cls._replace_reference_index_core(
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

        from daecore.memory.record_holds import (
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
                    self._enqueue_projection_core(conn, record_id, 'delete')
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return None

    def close(self) -> None:
        from daecore.storage.read_pool import ReadPool

        with self._conn_lock:
            retired = self._query_readers
            # Like the lazy writer connection, later reads may reopen after
            # close. Existing leases stay with the retired pool until release.
            self._query_readers = ReadPool(self._open_query_reader)
            try:
                retired.close()
            finally:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    finally:
                        self._conn = None

    def _open_query_reader(self):
        reader = type(self)(self.memory_dir, self._key, mode='recovery-ro')
        try:
            reader._connection()
        except BaseException:
            reader.close()
            raise
        return reader

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read stable store identity and projection watermarks."""
        from daecore.sqlite_identity import require_database_integrity
        from daecore.storage.encrypted_schema import read_encrypted_store_identity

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
    def query_snapshot(self, *, include_activity: bool = False):
        """Read committed canonical records on an independent query connection.

        The query revision tracks content, eligibility and historical identity.
        Usage and attention updates do not restart reactive retrieval. Every
        reader owns a pooled connection, independent of the writer's transaction.
        """
        from daecore.memory.backend_errors import MemoryQueryChanged, MemoryStoreReadError
        from daecore.storage.encrypted import DB_ERRORS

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
                before = observe_revision()
                yield reader
            except MemoryQueryChanged as exc:
                changed = exc
            finally:
                connection.rollback()
            after = observe_revision()
        if changed is not None:
            raise changed
        if after != before:
            raise MemoryQueryChanged('canonical memory changed during retrieval')

    def attach_query_snapshot(self, connection: Any) -> None:
        """Expose this validated snapshot to an index reader's native SQL.

        The caller owns the read-only outer transaction and must detach
        ``canonical_memory`` after rolling it back. The key stays here. Both
        connections must observe the same eligibility revision before ranking;
        their ordinary closing checks still detect a later canonical write.
        """
        from daecore.memory.backend_errors import MemoryQueryChanged
        from daecore.storage.encrypted import _format_key_pragma

        if (
            self._mode != 'recovery-ro'
            or not self._connection().in_transaction
            or not connection.in_transaction
            or connection.execute('PRAGMA query_only').fetchone()[0] != 1
        ):
            raise ValueError('canonical attachment requires two active read-only snapshots')
        connection.execute(
            'ATTACH DATABASE ? AS canonical_memory KEY ?',
            (self.store_path.resolve().as_uri() + '?mode=ro', _format_key_pragma(self._key)),
        )
        row = connection.execute(
            'SELECT value FROM canonical_memory.runtime_state WHERE key=?', (_QUERY_REVISION_KEY,),
        ).fetchone()
        value = str(row[0]) if row is not None else '0'
        if not value.isdecimal():
            raise MemoryStoreIntegrityError('the attached canonical query revision is invalid')
        if int(value) != self.query_revision():
            raise MemoryQueryChanged('canonical memory changed before query attachment')

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent same-key encrypted snapshot."""

        from daecore.backup.core import backup_encrypted_store

        return backup_encrypted_store(
            self.store_path,
            Path(destination),
            self._key,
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

    @staticmethod
    def _native_mirror_record_ids_core(
        conn: Any,
        consent_key: str | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Return imported record ids by consent key without rehydrating rows.

        Disconnect inventory must include held records that ordinary reads omit.
        A typed imported row whose raw payload cannot identify its consent unit
        makes exact cleanup impossible, so this boundary refuses instead of
        reporting a falsely complete removal.
        """

        records: dict[str, list[str]] = {}
        for row in conn.execute(
            'SELECT id, payload FROM records ORDER BY id'
        ).fetchall():
            record_id = str(row['id'])
            try:
                payload = json.loads(row['payload'])
            except (TypeError, ValueError):
                if record_id.startswith(EvidenceKind.IMPORTED.prefix):
                    raise MemoryStoreIntegrityError(
                        'native mirror inventory cannot classify held imported '
                        f'record {record_id}; run `daecore doctor --verbose`'
                    ) from None
                continue
            if not isinstance(payload, dict) or payload.get('origin') != 'imported':
                continue
            metadata = payload.get('metadata')
            family = (
                metadata.get('_daecore_source_consent_key')
                if isinstance(metadata, dict)
                else None
            )
            if not isinstance(family, str) or not family:
                raise MemoryStoreIntegrityError(
                    'native mirror inventory cannot classify imported record '
                    f'{record_id}; run `daecore doctor --verbose`'
                )
            if consent_key is None or family == consent_key:
                records.setdefault(family, []).append(record_id)
        return {
            family: tuple(record_ids)
            for family, record_ids in records.items()
        }

    def read_native_mirror_record_ids(
        self,
        consent_key: str | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Return exact native-mirror identities, including held rows."""

        return self._native_mirror_record_ids_core(
            self._connection(),
            consent_key,
        )

    def preview_record_population(self) -> RecordPopulationPreview:
        """Decode readable rows without creating holds or mutating the store."""
        from daecore.memory.record_holds import decode_record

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

    def predecessors_of(self, record_id: str) -> list[MemoryRecord]:
        """Records whose ``superseded_by`` points at ``record_id`` — the reverse
        supersession edge, used to walk a bi-temporal chain backward from a head.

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
        """Stream versions known at an instant through indexed reverse lineage.

        SQLite walks identities and dates; only matching payloads are decoded.
        UNION terminates even corrupt cycles. No arbitrary chain-depth cutoff
        may turn an older, retained version into a false out-of-period result.
        The caller owns the enclosing query snapshot. An unreadable matching
        version yields None so the caller can disclose incomplete coverage.
        """
        conn = self._connection()

        def known_at(created, superseded, invalid):
            start = parse_time(created)
            end = parse_time(superseded or invalid) if superseded or invalid else None
            return start <= at and (end is None or at < end)

        conn.create_function('daecore_history_known_at', 3, known_at, deterministic=True)
        cursor = None
        try:
            cursor = conn.execute(
                'WITH RECURSIVE history(id) AS ('
                'SELECT ? UNION SELECT r.id FROM records r JOIN history h ON r.superseded_by=h.id) '
                'SELECT r.id, r.payload FROM history h JOIN records r ON r.id=h.id '
                'WHERE r.id NOT IN (SELECT record_id FROM record_holds) '
                'AND daecore_history_known_at(r.created_at, r.superseded_at, r.invalid_at) '
                'ORDER BY r.created_at, r.id', (head_id,),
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
            conn.create_function('daecore_history_known_at', 3, None)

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

    @staticmethod
    def _record_references(record: MemoryRecord) -> set[str]:
        return owned_record_references(record.to_dict())

    @staticmethod
    def _event_references(event: MemoryEvent) -> set[str]:
        return SqlcipherBackend._event_references_from_payload(event.to_dict())

    @staticmethod
    def _event_references_from_payload(payload: dict[str, Any]) -> set[str]:
        return owned_event_references(payload)

    @staticmethod
    def _replace_reference_index_core(
        conn: Any,
        *,
        owner_kind: str,
        owner_id: str,
        references: set[str],
    ) -> None:
        conn.execute(
            'DELETE FROM durable_reference_index '
            'WHERE owner_kind = ? AND owner_id = ?',
            (owner_kind, owner_id),
        )
        if references:
            conn.executemany(
                'INSERT INTO durable_reference_index('
                'owner_kind, owner_id, target_id) VALUES (?, ?, ?)',
                [
                    (owner_kind, owner_id, target_id)
                    for target_id in sorted(references)
                ],
            )

    @staticmethod
    def _insert_event_core(conn: Any, event: MemoryEvent) -> None:
        payload = event.to_dict()
        rowid = conn.execute(_EVENT_INSERT_SQL, _event_row(event, payload=payload)).fetchone()[0]
        write_event_activity(conn, rowid, payload)
        if event.event_type in ACTIVITY_EVENT_TYPES:
            advanced = conn.execute(
                'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+1 '
                "WHERE value<>'' AND value NOT GLOB '*[^0-9]*' "
                'AND CAST(value AS INTEGER)<9223372036854775807',
                (_ACTIVITY_REVISION_KEY, '1'),
            )
            if advanced.rowcount != 1:
                raise MemoryStoreIntegrityError('the canonical activity revision cannot advance')
        SqlcipherBackend._replace_reference_index_core(
            conn,
            owner_kind='event',
            owner_id=event.event_id,
            references=SqlcipherBackend._event_references_from_payload(payload),
        )

    def _insert_events_core(self, conn: Any, events: list[MemoryEvent]) -> None:
        for event in events:
            self._insert_event_core(conn, event)

    def _upsert_record_core(
        self, conn: Any, record: MemoryRecord, *, force_projection: bool = False,
    ) -> None:
        from daecore.memory.validation import validate_record

        validate_record(record)
        held = conn.execute(
            'SELECT 1 FROM record_holds WHERE record_id = ?', (record.id,)
        ).fetchone()
        if held is not None:
            raise ValueError(f'record {record.id!r} is held and cannot be mutated')
        payload = record.to_dict()
        previous = conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()
        try:
            old_payload = json.loads(previous[0]) if previous is not None else None
            query_changed = self._query_state(old_payload) != self._query_state(payload)
        except (ValueError, TypeError, AttributeError):
            query_changed = True
        _write_record(conn, record, payload)
        self._replace_reference_index_core(
            conn,
            owner_kind='record',
            owner_id=record.id,
            references=owned_record_references(payload),
        )
        self._invalidate_classifier_anchor_for_incomplete_records(conn, (record,))
        self._advance_record_revision_core(conn, query_changed=query_changed)
        # Callers may request a restamp, but cannot suppress an obligation for
        # changed text or eligibility. A revision counter alone cannot repair
        # an already stale projection when the next query begins.
        if query_changed or force_projection:
            self._enqueue_projection_core(conn, record.id, 'upsert')

    @staticmethod
    def _query_state(payload):
        """Fields affecting current eligibility, exact text, identity or historical validity.

        Lifecycle usage/attention and presentation-only annotations are a valid
        part of an earlier read snapshot; they do not require reranking it.
        """
        if payload is None:
            return None
        return (
            tuple(payload.get(field) for field in (
                'id', 'incarnation_id', 'content', 'origin', 'origin_subtype',
                'created_at', 'observed_at', 'valid_at', 'invalid_at',
                'superseded_by', 'superseded_at', 'correction_revision_identity',
            )),
            (payload.get('metadata') or {}).get('_daecore_source_consent_key'),
        )

    @staticmethod
    def _invalidate_classifier_anchor_for_incomplete_records(
        conn: Any,
        records,
    ) -> None:
        """Make a readable incomplete write an explicit recovery obligation."""
        from daecore.memory.schema import has_complete_facet_stamp

        if any(
            not has_complete_facet_stamp(
                record.content_types,
                record.facet_posteriors,
                record.classifier_version,
                record.tau_version,
            )
            for record in records
        ):
            conn.execute(
                "DELETE FROM daecore_meta WHERE key = 'classifier_version'"
            )

    @staticmethod
    def _advance_record_revision_core(conn: Any, *, query_changed: bool = True) -> None:
        """Advance record and, when relevant, query revisions in one transaction."""
        keys = (_RECORD_REVISION_KEY, _QUERY_REVISION_KEY) if query_changed else (_RECORD_REVISION_KEY,)
        conn.executemany(
            'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value = CAST(runtime_state.value AS INTEGER) + 1',
            [(key, '1') for key in keys],
        )

    def query_revision(self) -> int:
        """Read only the changes that can invalidate a relevance snapshot."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_QUERY_REVISION_KEY,),
        ).fetchone()
        value = row[0] if row is not None else '0'
        if not str(value).isdecimal():
            raise MemoryStoreIntegrityError('the canonical query revision is invalid')
        return int(value)

    def activity_revision(self) -> tuple[int, int]:
        """Eligibility and committed activity changes, without scanning event history.

        An existing store starts at zero until its next activity write. Bodies
        and cursors are process-owned, so no persisted cache needs that store's
        historical event count. Record/erasure changes also advance query_revision.
        """
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_ACTIVITY_REVISION_KEY,),
        ).fetchone()
        value = str(row[0]) if row is not None else '0'
        if not value.isascii() or not value.isdecimal():
            raise MemoryStoreIntegrityError('the canonical activity revision is invalid')
        return self.query_revision(), int(value)

    def record_revision(self) -> int:
        """Return the record-table revision without observing other tables."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key = ?',
            (_RECORD_REVISION_KEY,),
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
    ) -> None:
        """Atomically persist a remember result and its projection obligation."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._upsert_record_core(conn, record, force_projection=True)
            self._insert_event_core(conn, event)
            if stamp_entry is not None:
                self._append_stamp_core(conn, stamp_entry)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_record_events(
        self,
        records: list[MemoryRecord],
        events: list[MemoryEvent],
        *,
        edges: dict[str, MemoryEdge] | None = None,
    ) -> None:
        """Commit record changes and their typed lifecycle events together.

        The one ordinary-mutation transaction: every changed record, its
        typed events, an optional replacement topology, and one coalesced
        projection obligation per changed record land in a single
        ``BEGIN IMMEDIATE`` or none of them do. The caller supplies
        already-validated domain objects; row encoding, statement order,
        projection coalescing, and rollback stay here.

        Invariants, checked before the transaction opens:

        - the record batch is non-empty and record ids are unique;
        - every changed record carries at least one typed event; and
        - every event names a record in the same batch.

        ``edges=None`` means the topology is unchanged. A held record raises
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
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for record in records:
                self._upsert_record_core(conn, record, force_projection=True)
            self._insert_events_core(conn, events)
            if edges is not None:
                self._write_edges_core(conn, edges)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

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
            self._upsert_record_core(conn, record)
            if event is not None:
                self._insert_event_core(conn, event)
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

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for record in records:
                self._upsert_record_core(conn, record, force_projection=enqueue_projection)
            self._insert_events_core(conn, events)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def read_mirror_presence_states(self) -> dict[str, Any]:
        """Read durable native-mirror absence evidence."""

        from daecore.memory.mirror_reconcile import MirrorPresenceState

        out: dict[str, MirrorPresenceState] = {}
        for row in self._connection().execute(
            'SELECT record_id, missing_readable_epochs, last_missing_epoch_id, '
            'last_missing_at, transient_unavailable FROM mirror_reconcile_state'
        ).fetchall():
            out[str(row['record_id'])] = MirrorPresenceState(
                disposition='persisted',
                missing_readable_epochs=int(row['missing_readable_epochs']),
                last_missing_epoch_id=(
                    None
                    if row['last_missing_epoch_id'] is None
                    else str(row['last_missing_epoch_id'])
                ),
                last_missing_at=(
                    None
                    if row['last_missing_at'] is None
                    else parse_time(str(row['last_missing_at']))
                ),
                transient_unavailable=bool(row['transient_unavailable']),
            )
        return out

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
            for record in records:
                self._upsert_record_core(conn, record, force_projection=True)
            if events:
                self._insert_events_core(conn, events)
            for record_id, state in states.items():
                if state is None:
                    conn.execute(
                        'DELETE FROM mirror_reconcile_state WHERE record_id = ?',
                        (record_id,),
                    )
                    continue
                conn.execute(
                    'INSERT INTO mirror_reconcile_state ('
                    'record_id, missing_readable_epochs, last_missing_epoch_id, '
                    'last_missing_at, transient_unavailable'
                    ') VALUES (?, ?, ?, ?, ?) '
                    'ON CONFLICT(record_id) DO UPDATE SET '
                    'missing_readable_epochs=excluded.missing_readable_epochs, '
                    'last_missing_epoch_id=excluded.last_missing_epoch_id, '
                    'last_missing_at=excluded.last_missing_at, '
                    'transient_unavailable=excluded.transient_unavailable',
                    (
                        record_id,
                        int(state.missing_readable_epochs),
                        state.last_missing_epoch_id,
                        (
                            format_time(state.last_missing_at)
                            if state.last_missing_at is not None
                            else None
                        ),
                        int(bool(state.transient_unavailable)),
                    ),
                )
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
        """Atomically validate and remove one revoked native-source mirror."""

        conn = self._connection()
        ordered = sorted(record_ids)
        try:
            conn.execute('BEGIN IMMEDIATE')
            current_ids = set(
                self._native_mirror_record_ids_core(conn, consent_key).get(
                    consent_key,
                    (),
                )
            )
            if current_ids != record_ids:
                raise ValueError(
                    'native mirror changed after removal planning; re-run the plan'
                )
            if not ordered:
                conn.commit()
                return 0
            placeholders = ','.join('?' for _ in ordered)
            conn.execute(
                "DELETE FROM durable_reference_index WHERE owner_kind = 'event' "
                'AND owner_id IN (SELECT event_id FROM events '
                f'WHERE record_id IN ({placeholders}))',
                ordered,
            )
            conn.execute(
                "DELETE FROM durable_reference_index WHERE owner_kind = 'record' "
                f'AND owner_id IN ({placeholders})',
                ordered,
            )
            for table in (
                'events',
                'memory_source_bindings',
                'mirror_reconcile_state',
                'record_holds',
                'stamp_ledger',
            ):
                conn.execute(
                    f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
                    ordered,
                )
            conn.execute(
                f'DELETE FROM coactivation_edges WHERE source_id IN ({placeholders}) '
                f'OR target_id IN ({placeholders})',
                (*ordered, *ordered),
            )
            # Consent revocation removes delivered-query links and any
            # occurrence made unreachable by those exact removals.  The
            # receipt-settlement ledger deliberately survives.
            self._delete_query_result_links_core(conn, memory_ids=ordered)
            conn.execute(
                f'DELETE FROM records WHERE id IN ({placeholders})',
                ordered,
            )
            self._advance_record_revision_core(conn)
            for record_id in ordered:
                self._enqueue_projection_core(conn, record_id, 'delete')
            conn.commit()
            return len(ordered)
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
        ordered_targets = sorted(target_map)
        counts = ErasureCommitCounts()
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._rebuild_reference_index_core(conn)
            current_incarnations: dict[str, str] = {}
            for offset in range(0, len(ordered_targets), 400):
                batch = ordered_targets[offset:offset + 400]
                if not batch:
                    continue
                placeholders = ','.join('?' for _ in batch)
                current_incarnations.update({
                    str(row['id']): str(row['incarnation_id'])
                    for row in conn.execute(
                        'SELECT id, incarnation_id FROM records '
                        f'WHERE id IN ({placeholders})',
                        batch,
                    ).fetchall()
                })
            # An absent row still owns stale durable references that must be
            # scrubbed. A present row with a DIFFERENT incarnation is a later
            # deliberate re-creation; preserve both it and its references.
            erased = {
                record_id
                for record_id, incarnation_id in target_map.items()
                if current_incarnations.get(record_id) in {None, incarnation_id}
            }
            present = {
                record_id
                for record_id in erased
                if current_incarnations.get(record_id) == target_map[record_id]
            }

            affected_records: set[str] = set()
            affected_events: set[str] = set()
            ordered_erased = sorted(erased)
            for offset in range(0, len(ordered_erased), 400):
                batch = ordered_erased[offset:offset + 400]
                if not batch:
                    continue
                placeholders = ','.join('?' for _ in batch)
                for row in conn.execute(
                    'SELECT owner_kind, owner_id FROM durable_reference_index '
                    f'WHERE target_id IN ({placeholders})',
                    batch,
                ).fetchall():
                    if row['owner_kind'] == 'record':
                        affected_records.add(str(row['owner_id']))
                    else:
                        affected_events.add(str(row['owner_id']))

            held_ids: set[str] = set()
            ordered_affected_records = sorted(affected_records)
            for offset in range(0, len(ordered_affected_records), 400):
                batch = ordered_affected_records[offset:offset + 400]
                if not batch:
                    continue
                placeholders = ','.join('?' for _ in batch)
                held_ids.update(
                    str(row['record_id'])
                    for row in conn.execute(
                        'SELECT record_id FROM record_holds '
                        f'WHERE record_id IN ({placeholders})',
                        batch,
                    ).fetchall()
                )
            from daecore.memory.record_holds import decode_record, payload_sha256

            for survivor_id in sorted(affected_records - erased):
                row = conn.execute(
                    'SELECT payload FROM records WHERE id = ?',
                    (survivor_id,),
                ).fetchone()
                if row is None:
                    continue
                if survivor_id in held_ids:
                    try:
                        payload = json.loads(row['payload'])
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(payload, dict):
                        continue
                    rewritten, changed = scrub_record_references(payload, erased)
                    if not changed or not isinstance(rewritten, dict):
                        continue
                    if rewritten.get('superseded_by') is None:
                        rewritten['superseded_at'] = None
                    raw = json.dumps(rewritten, sort_keys=True)
                    conn.execute(
                        'UPDATE records SET payload = ?, superseded_by = ?, '
                        'superseded_at = ? WHERE id = ?',
                        (
                            raw,
                            rewritten.get('superseded_by'),
                            rewritten.get('superseded_at'),
                            survivor_id,
                        ),
                    )
                    conn.execute(
                        'UPDATE record_holds SET payload_sha256 = ? '
                        'WHERE record_id = ?',
                        (payload_sha256(raw), survivor_id),
                    )
                    self._replace_reference_index_core(
                        conn,
                        owner_kind='record',
                        owner_id=survivor_id,
                        references=owned_record_references(rewritten),
                    )
                    continue
                record, failure = decode_record(survivor_id, row['payload'])
                if failure is not None or record is None:
                    raise MemoryStoreIntegrityError(
                        f'reference-indexed survivor {survivor_id!r} cannot '
                        'be decoded for erasure convergence'
                    )
                if scrub_record_fields(record, erased):
                    record.updated_at = utc_now()
                    self._upsert_record_core(conn, record, force_projection=True)

            for event_id in sorted(affected_events):
                row = conn.execute(
                    'SELECT record_id, payload FROM events WHERE event_id = ?',
                    (event_id,),
                ).fetchone()
                if row is None or str(row['record_id']) in erased:
                    continue
                try:
                    event = MemoryEvent.from_dict(json.loads(row['payload']))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise MemoryStoreIntegrityError(
                        f'reference-indexed event {event_id!r} cannot be '
                        'decoded for erasure convergence'
                    ) from exc
                if scrub_event_fields(event, erased):
                    conn.execute('DELETE FROM events WHERE event_id = ?', (event_id,))
                    self._insert_event_core(conn, event)

            for offset in range(0, len(ordered_erased), 400):
                batch = ordered_erased[offset:offset + 400]
                if not batch:
                    continue
                placeholders = ','.join('?' for _ in batch)
                event_ids = [
                    str(row['event_id'])
                    for row in conn.execute(
                        f'SELECT event_id FROM events WHERE record_id IN ({placeholders})',
                        batch,
                    ).fetchall()
                ]
                for table in (
                    'events',
                    'memory_source_bindings',
                    'mirror_reconcile_state',
                    'record_holds',
                    'stamp_ledger',
                ):
                    cursor = conn.execute(
                        f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
                        batch,
                    )
                    if table == 'events':
                        counts.events_deleted += max(0, cursor.rowcount)
                cursor = conn.execute(
                    f'DELETE FROM coactivation_edges WHERE source_id IN ({placeholders}) '
                    f'OR target_id IN ({placeholders})',
                    (*batch, *batch),
                )
                counts.edges_deleted += max(0, cursor.rowcount)
                if event_ids:
                    event_placeholders = ','.join('?' for _ in event_ids)
                    conn.execute(
                        "DELETE FROM durable_reference_index "
                        "WHERE owner_kind = 'event' "
                        f'AND owner_id IN ({event_placeholders})',
                        event_ids,
                    )
                present_batch = [value for value in batch if value in present]
                if present_batch:
                    present_placeholders = ','.join('?' for _ in present_batch)
                    conn.execute(
                        'DELETE FROM records '
                        f'WHERE id IN ({present_placeholders}) AND ('
                        + ' OR '.join('id = ? AND incarnation_id = ?' for _ in present_batch)
                        + ')',
                        (
                            *present_batch,
                            *(
                                item
                                for record_id in present_batch
                                for item in (record_id, target_map[record_id])
                            ),
                        ),
                    )
                    conn.execute(
                        "DELETE FROM durable_reference_index "
                        "WHERE owner_kind = 'record' "
                        f'AND owner_id IN ({present_placeholders})',
                        present_batch,
                    )
                counts.records_deleted += len(present_batch)
                for record_id in present_batch:
                    self._enqueue_projection_core(conn, record_id, 'delete')
                conn.execute(
                    'DELETE FROM durable_reference_index '
                    f'WHERE target_id IN ({placeholders})',
                    batch,
                )
            self._delete_query_result_links_core(
                conn, memory_ids=ordered_erased,
            )
            if erasure_generation is not None:
                conn.execute(
                    'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
                    'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
                    'WHERE CAST(excluded.value AS INTEGER) > '
                    'CAST(daecore_meta.value AS INTEGER)',
                    (_ERASURE_FLOOR_KEY, str(max(0, int(erasure_generation)))),
                )
            if erased:
                self._advance_record_revision_core(conn)
            conn.commit()
            return counts
        except BaseException:
            conn.rollback()
            raise

    def erasure_generation_floor(self) -> int:
        """The monotone completed-erasure floor this store proves existed."""
        row = self._connection().execute(
            'SELECT value FROM daecore_meta WHERE key = ?',
            (_ERASURE_FLOOR_KEY,),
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
    # Trusted-delivery settlement and encrypted query history
    # ------------------------------------------------------------------

    @staticmethod
    def _delete_query_result_links_core(
        conn: Any,
        *,
        memory_ids: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> None:
        """Delete result links and only the occurrences those deletes orphan.

        The caller owns the surrounding transaction.  Removals first capture
        the affected occurrence ids through the indexed memory-id lookup,
        delete the requested links, and then delete an occurrence only when an
        indexed existence probe finds no surviving link.  Work scales with
        links being removed; ordinary mutation never scans the full occurrence
        table.
        """
        ordered = tuple(dict.fromkeys(str(value) for value in memory_ids or ()))
        if not ordered:
            return

        affected_occurrences: set[str] = set()
        # Stay below conservative SQLite bind limits while keeping every probe
        # index-local.  A bulk removal may contain many records, but it never
        # turns into a scan of unrelated query history.
        for offset in range(0, len(ordered), 400):
            batch = ordered[offset:offset + 400]
            placeholders = ','.join('?' for _ in batch)
            affected_occurrences.update(
                str(row['occurrence_id'])
                for row in conn.execute(
                    'SELECT DISTINCT occurrence_id FROM query_result_links '
                    f'WHERE memory_id IN ({placeholders})',
                    batch,
                ).fetchall()
            )
            conn.execute(
                'DELETE FROM query_result_links '
                f'WHERE memory_id IN ({placeholders})',
                batch,
            )

        ordered_occurrences = sorted(affected_occurrences)
        for offset in range(0, len(ordered_occurrences), 400):
            batch = ordered_occurrences[offset:offset + 400]
            placeholders = ','.join('?' for _ in batch)
            conn.execute(
                'DELETE FROM query_occurrences '
                f'WHERE occurrence_id IN ({placeholders}) '
                'AND NOT EXISTS ('
                'SELECT 1 FROM query_result_links '
                'WHERE query_result_links.occurrence_id = '
                'query_occurrences.occurrence_id'
                ')',
                batch,
            )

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
            self._delete_query_result_links_core(conn, memory_ids=ordered)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_delivery_settlement(
        self,
        *,
        receipt_id: str,
        committed_at: str,
        occurrence: dict[str, Any],
        links: list[dict[str, Any]],
        records: list[MemoryRecord],
        events: list[MemoryEvent],
    ) -> str:
        """Idempotently commit one acknowledged delivery as ONE transaction.

        Inserts the unique receipt id, the encrypted query occurrence, its
        result links, the qualifying ``DELIVERED`` lifecycle events, and the
        rematerialized records together. Returns ``'committed'``, or
        ``'duplicate'`` when the receipt id already settled — the earlier
        commit stands and nothing is written twice.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            already = conn.execute(
                'SELECT 1 FROM delivery_receipts WHERE receipt_id = ?',
                (receipt_id,),
            ).fetchone()
            if already is not None:
                conn.rollback()
                return OUTCOME_DUPLICATE
            conn.execute(
                'INSERT INTO delivery_receipts(receipt_id, committed_at) '
                'VALUES (?, ?)',
                (receipt_id, committed_at),
            )
            # A source-only receipt can reach settlement after every delivered
            # source row was withdrawn. The receipt id still commits so a replay
            # is a duplicate, but no link means there is no retained query
            # occurrence to create. This preserves the final-link invariant at
            # the same transaction boundary as ordinary settlement.
            if links:
                conn.execute(
                    'INSERT INTO query_occurrences ('
                    'occurrence_id, query, focus, created_at, requester, '
                    'retrieval_identity, receipt_id, schema_version, payload'
                    ') VALUES (?,?,?,?,?,?,?,?,?)',
                    (
                        str(occurrence['occurrence_id']),
                        str(occurrence['query']),
                        occurrence.get('focus'),
                        str(occurrence['created_at']),
                        occurrence.get('requester'),
                        occurrence.get('retrieval_identity'),
                        receipt_id,
                        int(occurrence['schema_version']),
                        json.dumps(occurrence, sort_keys=True),
                    ),
                )
                conn.executemany(
                    'INSERT INTO query_result_links ('
                    'occurrence_id, memory_id, revision_identity, kind, '
                    'final_rank, score_kind, lifecycle_credit'
                    ') VALUES (?,?,?,?,?,?,?)',
                    [
                        (
                            str(occurrence['occurrence_id']),
                            str(link['memory_id']),
                            link.get('revision_identity'),
                            str(link['kind']),
                            int(link['final_rank']),
                            link.get('score_kind'),
                            int(bool(link.get('lifecycle_credit'))),
                        )
                        for link in links
                    ],
                )
            for record in records:
                self._upsert_record_core(conn, record)
            if events:
                self._insert_events_core(conn, events)
            # Ordinary settlement changes only lifecycle fields and updated_at.
            # The shared writer avoids that redundant projection while still
            # enforcing an obligation if text or eligibility changes.
            conn.commit()
            return OUTCOME_COMMITTED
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
        conn = self._connection()
        rows = conn.execute(
            'SELECT o.payload AS payload, l.final_rank AS final_rank, '
            'l.score_kind AS score_kind, l.lifecycle_credit AS lifecycle_credit '
            'FROM query_result_links l '
            'JOIN query_occurrences o ON o.occurrence_id = l.occurrence_id '
            'WHERE l.memory_id = ? '
            'ORDER BY o.created_at DESC, l.link_id DESC LIMIT ?',
            (record_id, max(0, int(limit))),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            occurrence = json.loads(row['payload'])
            out.append({
                'occurrence_id': occurrence.get('occurrence_id'),
                'query': occurrence.get('query'),
                'focus': occurrence.get('focus'),
                'created_at': occurrence.get('created_at'),
                'requester': occurrence.get('requester'),
                'retrieval_identity': occurrence.get('retrieval_identity'),
                'final_rank': int(row['final_rank']),
                'score_kind': row['score_kind'],
                'lifecycle_credit': bool(row['lifecycle_credit']),
            })
        return out

    def query_occurrence_count_for_record(self, record_id: str) -> int:
        """Exact retained delivered-query count naming ``record_id``."""
        row = self._connection().execute(
            'SELECT COUNT(*) FROM query_result_links WHERE memory_id = ?',
            (record_id,),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def query_occurrence(self, occurrence_id: str) -> dict[str, Any] | None:
        """One occurrence with its retained result links, or None."""
        conn = self._connection()
        row = conn.execute(
            'SELECT payload FROM query_occurrences WHERE occurrence_id = ?',
            (occurrence_id,),
        ).fetchone()
        if row is None:
            return None
        occurrence = json.loads(row['payload'])
        occurrence['links'] = [
            {
                'memory_id': str(link['memory_id']),
                'kind': str(link['kind']),
                'final_rank': int(link['final_rank']),
                'score_kind': link['score_kind'],
                'lifecycle_credit': bool(link['lifecycle_credit']),
            }
            for link in conn.execute(
                'SELECT memory_id, kind, final_rank, score_kind, '
                'lifecycle_credit FROM query_result_links '
                'WHERE occurrence_id = ? ORDER BY final_rank ASC',
                (occurrence_id,),
            ).fetchall()
        ]
        return occurrence

    def delivery_receipt_epoch(self) -> int:
        """The durable delivery-receipt epoch (installation control metadata)."""
        conn = self._connection()
        row = conn.execute(
            "SELECT value FROM runtime_state WHERE key = 'delivery_receipt_epoch'"
        ).fetchone()
        return int(row['value']) if row is not None else 1

    @_requires_store_effect(Effect.MUTATE)
    def advance_delivery_receipt_epoch(self) -> int:
        """Atomically advance and persist the epoch; late old-epoch tokens die."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute(
                "SELECT value FROM runtime_state WHERE key = 'delivery_receipt_epoch'"
            ).fetchone()
            new_epoch = (int(row['value']) if row is not None else 1) + 1
            conn.execute(
                'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                ('delivery_receipt_epoch', str(new_epoch)),
            )
            conn.commit()
            return new_epoch
        except BaseException:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Durable projection outbox + encrypted classifier stamp ledger
    # ------------------------------------------------------------------

    def _enqueue_projection_core(
        self, conn: Any, record_id: str, op: str,
    ) -> None:
        if op not in {'upsert', 'delete'}:
            raise ValueError(f'unsupported projection operation: {op!r}')
        # Replace instead of updating in place so every newer obligation gets
        # a distinct acknowledgement token. A worker that already read the old
        # sequence may finish later, but deleting that old sequence can never
        # consume the replacement written concurrently.
        conn.execute(
            'DELETE FROM projection_outbox WHERE record_id = ?',
            (record_id,),
        )
        conn.execute(
            'INSERT INTO projection_outbox('
            'record_id, op, enqueued_at, attempts, last_error'
            ') VALUES (?, ?, ?, 0, NULL)',
            (record_id, op, format_time(utc_now())),
        )

    @_requires_store_effect(Effect.MUTATE)
    def enqueue_projection(self, record_id: str, op: str = 'upsert') -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._enqueue_projection_core(conn, record_id, op)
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
        sql = (
            'SELECT seq, record_id, op, enqueued_at, attempts, last_error '
            'FROM projection_outbox'
        )
        params: list[Any] = []
        if max_attempts is not None:
            # The drainer's retry budget: rows at or past the cap stop being
            # re-attempted but stay visible to uncapped diagnostic readers.
            sql += ' WHERE attempts < ?'
            params.append(int(max_attempts))
        # `newest_first` exists so a bounded reader can take the NEWEST rows.
        # The natural order is oldest-first, so a plain LIMIT would return the
        # stalest obligations — the opposite of what a read-your-write
        # reservation wants — which is why the recall path previously had to
        # read the entire outbox to avoid starving the newest write.
        sql += ' ORDER BY seq DESC' if newest_first else ' ORDER BY seq ASC'
        if limit is not None:
            sql += ' LIMIT ?'
            params.append(max(0, int(limit)))
        rows = self._connection().execute(sql, tuple(params)).fetchall()
        return [
            ProjectionObligation(
                seq=int(row['seq']),
                record_id=str(row['record_id']),
                op=str(row['op']),
                enqueued_at=str(row['enqueued_at']),
                attempts=int(row['attempts']),
                last_error=row['last_error'],
            )
            for row in rows
        ]

    @_requires_store_effect(Effect.MUTATE)
    def complete_projection(self, seq: int) -> None:
        conn = self._connection()
        conn.execute('DELETE FROM projection_outbox WHERE seq = ?', (seq,))
        conn.commit()

    @_requires_store_effect(Effect.MUTATE)
    def record_projection_failure(
        self,
        seq: int,
        error: str,
        *,
        spend_attempt: bool = True,
    ) -> None:
        conn = self._connection()
        message = str(error)[:2000]
        if spend_attempt:
            conn.execute(
                'UPDATE projection_outbox SET attempts = attempts + 1, '
                'last_error = ? WHERE seq = ?',
                (message, seq),
            )
        else:
            # Environmental failures must stay visible without consuming the
            # record's retry budget. Avoid rewriting the row every time the
            # throttled worker sees the same unchanged index error.
            conn.execute(
                'UPDATE projection_outbox SET last_error = ? '
                'WHERE seq = ? AND (last_error IS NULL OR last_error != ?)',
                (message, seq, message),
            )
        conn.commit()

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
        from daecore.memory.projection_outbox import MAX_PROJECTION_ATTEMPTS

        items = self.pending_projection(
            limit=limit,
            max_attempts=MAX_PROJECTION_ATTEMPTS,
            newest_first=limit is not None,
        )
        if limit is not None:
            items = list(reversed(items))
        out: list[MemoryRecord] = []
        for item in items:
            if item.op != 'upsert':
                continue
            record = self.get_record(item.record_id)
            if record is not None:
                out.append(record)
        return out

    def _append_stamp_core(self, conn: Any, entry: dict[str, Any]) -> None:
        conn.execute(
            'INSERT INTO stamp_ledger(ts, record_id, payload) VALUES (?, ?, ?)',
            (
                str(entry.get('ts') or format_time(utc_now())),
                str(entry.get('record_id') or ''),
                json.dumps(entry, sort_keys=True),
            ),
        )

    def read_stamp_ledger(self) -> list[dict[str, Any]]:
        return [
            json.loads(row['payload'])
            for row in self._connection().execute(
                'SELECT payload FROM stamp_ledger ORDER BY seq ASC'
            ).fetchall()
        ]

    def last_observed_at(self):
        """Return the latest observation without rehydrating record payloads.

        Stored records may contain any valid ISO-8601 offset
        or fractional precision, so comparison happens on parsed datetimes
        rather than SQLite string order. Remember performs this column-only
        scan before taking the canonical writer lock.
        """
        conn = self._connection()
        latest = None
        for row in conn.execute('SELECT id, observed_at FROM records').fetchall():
            try:
                observed = parse_time(str(row['observed_at'])).astimezone(UTC)
            except (TypeError, ValueError) as exc:
                raise MemoryStoreIntegrityError(
                    f"record {str(row['id'])!r} has an invalid observed_at"
                ) from exc
            if latest is None or observed > latest:
                latest = observed
        return latest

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

    def edges_for_record(self, record_id: str) -> list[MemoryEdge]:
        """Coactivation edges touching ``record_id`` — fully index-served."""
        conn = self._connection()
        return [
            MemoryEdge.from_dict(json.loads(row['payload']))
            for row in conn.execute(
                'SELECT payload FROM coactivation_edges '
                'WHERE source_id = ? OR target_id = ?',
                (record_id, record_id),
            ).fetchall()
        ]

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

    def created_event_count_between(
        self,
        start: datetime,
        end: datetime,
    ) -> int:
        """Count created events in one indexed closed time window.

        Stored UTC strings legitimately use either second or microsecond ISO
        precision. Those encodings are not lexically ordered within one
        second (``.`` sorts before ``Z``), so the two boundary seconds are
        compared as datetimes while the interior remains an indexed range
        count. Ordinary remember work never scans unrelated event history.
        """
        for label, value in (('start', start), ('end', end)):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f'{label} must be timezone-aware')
        start_utc = start.astimezone(UTC)
        end_utc = end.astimezone(UTC)
        if end_utc < start_utc:
            raise ValueError('event count window end precedes start')

        def _second_prefix(value: datetime) -> str:
            return value.replace(microsecond=0).isoformat(timespec='seconds').replace(
                '+00:00', ''
            )

        conn = self._connection()
        event_type = MemoryEventType.CREATED.value
        start_prefix = _second_prefix(start_utc)
        end_prefix = _second_prefix(end_utc)

        def _boundary(prefix: str) -> list[datetime]:
            rows = conn.execute(
                'SELECT created_at FROM events '
                'WHERE created_at > ? AND created_at < ? AND event_type = ?',
                (prefix, prefix + '[', event_type),
            ).fetchall()
            parsed: list[datetime] = []
            for row in rows:
                try:
                    parsed.append(parse_time(str(row['created_at'])).astimezone(UTC))
                except (TypeError, ValueError):
                    continue
            return parsed

        if start_prefix == end_prefix:
            return sum(
                1 for observed in _boundary(start_prefix)
                if start_utc <= observed <= end_utc
            )

        boundary_count = sum(
            1 for observed in _boundary(start_prefix) if observed >= start_utc
        ) + sum(
            1 for observed in _boundary(end_prefix) if observed <= end_utc
        )
        interior = conn.execute(
            'SELECT COUNT(*) FROM events '
            'WHERE created_at > ? AND created_at < ? AND event_type = ?',
            (start_prefix + '[', end_prefix, event_type),
        ).fetchone()
        return boundary_count + (int(interior[0]) if interior is not None else 0)

    # ------------------------------------------------------------------
    # Public API — edges
    # ------------------------------------------------------------------

    def read_edges(self) -> dict[str, MemoryEdge]:
        return self._read_edges()

    def _read_edges(self) -> dict[str, MemoryEdge]:
        conn = self._connection()
        out: dict[str, MemoryEdge] = {}
        for row in conn.execute(
            'SELECT payload FROM coactivation_edges'
        ).fetchall():
            edge = MemoryEdge.from_dict(json.loads(row['payload']))
            out[edge.id] = edge
        return out

    def _write_edges_core(self, conn: Any, edges: dict[str, MemoryEdge]) -> None:
        """Replace retained historical topology inside a larger transaction."""
        ordered = sorted(edges.values(), key=lambda e: (e.created_at, e.id))
        conn.execute('DELETE FROM coactivation_edges')
        conn.executemany(
            'INSERT INTO coactivation_edges ('
            'edge_id, source_id, target_id, edge_type, weight, '
            'activation_count, created_at, updated_at, last_activated_at, '
            'schema_version, payload'
            ') VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            [_edge_row(edge) for edge in ordered],
        )

    def list_edges(self) -> list[MemoryEdge]:
        return list(self._read_edges().values())

    # ------------------------------------------------------------------
    # Continuity transfer: one coherent read-only snapshot, one empty-store publication.
    # ------------------------------------------------------------------

    # The families a transfer publishes plus the state that only exists for
    # them (holds, obligations, references, classifier stamps, and mirror
    # reconciliation). Query occurrences and delivery receipts are retrieval
    # history that a registered corpus workspace can produce without a memory
    # record, so they do not make the destination non-empty. Result links are
    # allowed only when they name corpus evidence.
    _TRANSFER_EMPTY_TABLES = (
        'records', 'events', 'coactivation_edges', 'record_holds',
        'projection_outbox', 'durable_reference_index',
        'conversations', 'memory_source_bindings',
        'stamp_ledger', 'mirror_reconcile_state',
    )

    def transfer_population_is_empty(self) -> bool:
        """Whether every canonical family that a transfer publishes is empty."""
        conn = self._connection()
        tables_empty = all(
            int(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]) == 0
            for table in self._TRANSFER_EMPTY_TABLES
        )
        if not tables_empty:
            return False
        memory_links = int(conn.execute(
            "SELECT COUNT(*) FROM query_result_links WHERE "
            "substr(memory_id, 1, 4) IN ('mem_', 'imp_')"
        ).fetchone()[0])
        return memory_links == 0

    def iter_transfer_snapshot(self) -> Iterable[tuple[str, Any]]:
        """Yield one coherent snapshot of the transferable families.

        Every row is read inside a single read transaction, so a concurrent
        writer cannot make the members disagree with each other. A held row
        refuses the whole read, and a malformed row raises rather than being
        quarantined: transfer opens the source read-only and never mutates it.
        Yields ``('meta', dict)`` first, then ``('record', MemoryRecord)`` in
        ``(created_at, id)`` order, ``('event', MemoryEvent)`` in stored order,
        and ``('edge', MemoryEdge)`` in ``(created_at, id)`` order.
        """
        conn = self._connection()
        conn.execute('BEGIN')
        try:
            held_count = int(
                conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0]
            )
            if held_count:
                raise MemoryStoreIntegrityError(
                    f'complete memory read refused: {held_count} held record(s); '
                    'run `daecore doctor --verbose`'
                )
            counts = {
                table: int(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0])
                for table in ('records', 'events', 'coactivation_edges')
            }
            yield ('meta', {
                'record_count': counts['records'],
                'event_count': counts['events'],
                'edge_count': counts['coactivation_edges'],
            })
            for row in conn.execute(
                'SELECT id, payload FROM records ORDER BY created_at, id'
            ):
                payload = _decode_transfer_member('record', row['id'], row['payload'], dict)
                if payload.get('id') != row['id']:
                    raise MemoryStoreIntegrityError(
                        f'record {row["id"]!r} payload names another identity'
                    )
                yield ('record', _decode_transfer_member('record', row['id'], payload, MemoryRecord.from_dict))
            for row in conn.execute(
                'SELECT rowid, event_id, record_id, event_type, payload '
                'FROM events ORDER BY rowid ASC'
            ):
                event = _decode_transfer_member(
                    'event', row['rowid'], row['payload'], MemoryEvent.from_dict,
                )
                if (
                    event.event_id != row['event_id']
                    or event.record_id != row['record_id']
                    or event.event_type.value != row['event_type']
                ):
                    raise MemoryStoreIntegrityError(
                        f'event {row["event_id"]!r} payload disagrees with its indexed identity'
                    )
                yield ('event', event)
            for row in conn.execute(
                'SELECT edge_id, source_id, target_id, edge_type, payload '
                'FROM coactivation_edges ORDER BY created_at, edge_id'
            ):
                edge = _decode_transfer_member(
                    'edge', row['edge_id'], row['payload'], MemoryEdge.from_dict,
                )
                if (
                    edge.id != row['edge_id']
                    or edge.source_id != row['source_id']
                    or edge.target_id != row['target_id']
                    or edge.edge_type.value != row['edge_type']
                ):
                    raise MemoryStoreIntegrityError(
                        f'edge {row["edge_id"]!r} payload disagrees with its indexed identity'
                    )
                yield ('edge', edge)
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
        from daecore.memory.validation import validate_record

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for table in self._TRANSFER_EMPTY_TABLES:
                populated = int(
                    conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                )
                if populated:
                    raise MemoryStoreIntegrityError(
                        f'destination store is not empty: {table} holds {populated} row(s)'
                    )
            memory_links = int(conn.execute(
                "SELECT COUNT(*) FROM query_result_links WHERE "
                "substr(memory_id, 1, 4) IN ('mem_', 'imp_')"
            ).fetchone()[0])
            if memory_links:
                raise MemoryStoreIntegrityError(
                    'destination store is not empty: query_result_links holds '
                    f'{memory_links} memory-valued row(s)'
                )
            counts = {'records': 0, 'events': 0, 'edges': 0}
            for kind, item in members:
                if kind == 'record':
                    validate_record(item)
                    payload = item.to_dict()
                    _write_record(conn, item, payload)
                    self._replace_reference_index_core(
                        conn,
                        owner_kind='record',
                        owner_id=item.id,
                        references=owned_record_references(payload),
                    )
                    self._enqueue_projection_core(
                        conn, item.id, 'upsert' if item.is_current else 'delete',
                    )
                    self._invalidate_classifier_anchor_for_incomplete_records(
                        conn, (item,),
                    )
                    counts['records'] += 1
                elif kind == 'event':
                    self._insert_event_core(conn, item)
                    counts['events'] += 1
                elif kind == 'edge':
                    conn.execute(
                        'INSERT INTO coactivation_edges ('
                        'edge_id, source_id, target_id, edge_type, weight, '
                        'activation_count, created_at, updated_at, last_activated_at, '
                        'schema_version, payload'
                        ') VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                        _edge_row(item),
                    )
                    counts['edges'] += 1
                else:
                    raise ValueError(f'unknown transfer member kind {kind!r}')
            self._advance_record_revision_core(conn)
            conn.execute(
                'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
                'WHERE CAST(excluded.value AS INTEGER) > '
                'CAST(daecore_meta.value AS INTEGER)',
                (_ERASURE_FLOOR_KEY, str(max(0, int(erasure_generation)))),
            )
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



def _decode_transfer_member(kind: str, identity: Any, payload: Any, factory: Any) -> Any:
    """Decode one stored row for transfer, naming a malformed row as integrity damage.

    ``payload`` is the stored JSON text or an already-decoded object;
    ``factory`` is ``dict`` for the JSON step alone or a ``from_dict`` for the
    typed step. Transfer opens the source read-only, so a row that cannot be
    decoded is reported for repair rather than quarantined in place.
    """
    try:
        decoded = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(decoded, dict):
            raise TypeError('payload is not an object')
        return decoded if factory is dict else factory(decoded)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise MemoryStoreIntegrityError(
            f'{kind} {identity!r} payload is malformed ({type(exc).__name__}); '
            'run `daecore doctor --verbose`'
        ) from exc

def _write_record(conn, record, payload):
    rowid = conn.execute(_RECORD_INSERT_SQL, _record_row(record, payload=payload)).fetchone()[0]
    write_record_query(conn, rowid, record.id, payload)


def _record_row(
    record: MemoryRecord,
    *,
    payload: dict[str, Any] | None = None,
) -> tuple:
    """Build the explicit-column tuple for the records INSERT.

    The payload column stores the full to_dict() JSON; explicit columns
    are a subset used for SQL filtering. read_records() always rehydrates
    from payload so any future field added to MemoryRecord without a
    column update still survives round-trip.
    """
    d = record.to_dict() if payload is None else payload
    return (
        d['id'],
        d['incarnation_id'],
        d['content'],
        d['origin'],
        d.get('origin_subtype'),
        d['created_at'],
        d['updated_at'],
        d.get('superseded_by'),
        d['correction_revision_identity'],
        d.get('content_type'),
        json.dumps(d['content_types'], sort_keys=True),
        (
            float(d['facet_confidence'])
            if d.get('facet_confidence') is not None else None
        ),
        d.get('zone'),
        d.get('valid_at'),
        d.get('invalid_at'),
        d.get('observed_at'),
        d.get('superseded_at'),
        d.get('tier_mode'),
        d.get('dormant_at'),
        d.get('auto_long_until'),
        int(d['schema_version']),
        json.dumps(d, sort_keys=True),
    )


def _event_row(
    event: MemoryEvent,
    *,
    payload: dict[str, Any] | None = None,
) -> tuple:
    d = event.to_dict() if payload is None else payload
    return (
        d['event_id'],
        d['record_id'],
        d['event_type'],
        d['created_at'],
        d.get('reason'),
        int(d['schema_version']),
        json.dumps(d, sort_keys=True),
    )


def _edge_row(edge: MemoryEdge) -> tuple:
    d = edge.to_dict()
    return (
        d['id'],
        d['source_id'],
        d['target_id'],
        d['edge_type'],
        float(d['weight']),
        int(d['activation_count']),
        d['created_at'],
        d['updated_at'],
        d.get('last_activated_at'),
        int(d['schema_version']),
        json.dumps(d, sort_keys=True),
    )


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
