"""Encrypted canonical generated-memory backend.

Public API matches the public surface used by :class:`MemoryStore` and
the forget protocol:

  - ``read_records()`` / ``read_events()`` / ``read_edges()``
  - ``read_bindings()`` / ``write_bindings(bindings)``  (Memory Anchors)
  - ``read_conversations()`` / ``write_conversations(conversations)``
  - ``commit_record_events(records, events, edges=None)`` — the one ordinary
    lifecycle mutation: records, their typed events, optional topology, and
    projection obligations in a single transaction
  - ``commit_lifecycle_state(record, event=None)`` — an event-free repair or
    audited tier change whose fields do not enter the retrieval projection
  - the specialized atomic transactions (remember, correction, delivery
    settlement, mirror reconciliation, import detach, forget state, portable
    import, snapshot replacement/restore), each of which touches additional
    tables or carries its own idempotency and recovery contract
  - ``list_events()`` / ``list_edges()`` / ``last_observed_at()``
  - ``_append_event_unlocked(event)`` (forget protocol calls this inside
    its own ``MemoryStore._locked`` context)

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
mutex callers acquire around multi-write transactions (forget snapshots,
multi-record activation). The backend does not duplicate that lock; it
delegates to the store-level lock and lets SQLite WAL handle low-level
serialization.
"""
from __future__ import annotations

import hmac
import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

from daecore.memory.backend_errors import (
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.lifecycle import OUTCOME_COMMITTED, OUTCOME_DUPLICATE
from daecore.memory.schema import (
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

_RECORD_INSERT_SQL = (
    "INSERT OR REPLACE INTO records ("
    + ", ".join(RECORD_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in RECORD_COLUMNS)
    + ")"
)

_EVENT_INSERT_SQL = (
    'INSERT INTO events ('
    'event_id, record_id, event_type, created_at, reason, '
    'schema_version, payload'
    ') VALUES (?,?,?,?,?,?,?)'
)

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]
_RECORD_REVISION_KEY = 'record_revision'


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
            if getattr(self, '_recovery_artifact_peer', False):
                # A snapshot peer writes a recovery artifact beside the
                # canonical store; its writes are artifact mutations, never
                # canonical-store effects, so operations that may take
                # recovery snapshots (forget, its background sweep) need
                # only the recovery-artifact claim.
                require_operation_authority(
                    Authority.RECOVERY_ARTIFACT, Effect.MUTATE,
                )
            else:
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
            elif self._mode == 'recovery-ro':
                validate_encrypted_schema(conn)
            else:
                validate_encrypted_schema(conn)
            if store_existed and self._mode != 'recovery-ro':
                self._revalidate_stale_holds(conn)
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
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read stable store identity and projection watermarks."""
        from daecore.sqlite_identity import (
            require_database_integrity,
            semantic_database_digest,
        )

        conn = self._connection()
        conn.execute("BEGIN")
        try:
            require_database_integrity(conn)
            schema_row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key = ?",
                ("encrypted_schema_version",),
            ).fetchone()
            if schema_row is None or not str(schema_row[0]).strip():
                raise RuntimeError("encrypted store schema identity is missing")
            record_count = int(
                conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            )
            outbox_row = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM projection_outbox"
            ).fetchone()
            return {
                "semantic_sha256": semantic_database_digest(conn),
                "schema_version": str(schema_row[0]),
                "record_count": record_count,
                "projection_outbox_count": int(outbox_row[0]),
                "projection_outbox_max_seq": int(outbox_row[1]),
            }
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

    def snapshot_backend(
        self, memory_dir: Path | str, *, recovery_ro: bool = False,
    ) -> SqlcipherBackend:
        """Create a same-key peer for forget recovery snapshots.

        Key bytes remain encapsulated by the encrypted backend; callers only
        choose the snapshot directory and read-only posture. The peer is
        marked as a recovery-artifact writer so its guarded methods demand
        the recovery-artifact claim instead of canonical-store effects.
        """
        peer = type(self)(
            memory_dir,
            self._key,
            mode='recovery-ro' if recovery_ro else 'active',
        )
        peer._recovery_artifact_peer = True
        return peer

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

    def _write_records_core(
        self, conn: Any, records: dict[str, MemoryRecord]
    ) -> None:
        """DELETE+INSERT all records on an ALREADY-OPEN transaction.

        Multi-table atomic operations own the surrounding ``BEGIN IMMEDIATE``;
        this helper deliberately does not open or commit a nested transaction.
        """
        from daecore.memory.validation import validate_record

        ordered = sorted(records.values(), key=lambda r: (r.created_at, r.id))
        for record in ordered:
            validate_record(record)
        conn.execute(
            'DELETE FROM records '
            'WHERE id NOT IN (SELECT record_id FROM record_holds)'
        )
        conn.executemany(
            _RECORD_INSERT_SQL,
            [_record_row(record) for record in ordered],
        )
        self._invalidate_classifier_anchor_for_incomplete_records(conn, ordered)
        self._advance_record_revision_core(conn)

    def _upsert_record_core(self, conn: Any, record: MemoryRecord) -> None:
        from daecore.memory.validation import validate_record

        validate_record(record)
        held = conn.execute(
            'SELECT 1 FROM record_holds WHERE record_id = ?', (record.id,)
        ).fetchone()
        if held is not None:
            raise ValueError(f'record {record.id!r} is held and cannot be mutated')
        conn.execute(_RECORD_INSERT_SQL, _record_row(record))
        self._invalidate_classifier_anchor_for_incomplete_records(conn, (record,))
        self._advance_record_revision_core(conn)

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
    def _advance_record_revision_core(conn: Any) -> None:
        """Advance the O(1) token for a transaction that changed records."""
        conn.execute(
            'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET '
            'value = CAST(runtime_state.value AS INTEGER) + 1',
            (_RECORD_REVISION_KEY, '1'),
        )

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
            self._upsert_record_core(conn, record)
            conn.execute(_EVENT_INSERT_SQL, _event_row(event))
            self._enqueue_projection_core(conn, record.id, 'upsert')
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
                self._upsert_record_core(conn, record)
            conn.executemany(
                _EVENT_INSERT_SQL,
                [_event_row(event) for event in events],
            )
            if edges is not None:
                self._write_edges_core(conn, edges)
            for record in records:
                self._enqueue_projection_core(conn, record.id, 'upsert')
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
        """Persist lifecycle-only state without queuing an index projection.

        Tier recovery either repairs materialized fields from unchanged event
        history or appends one ``TIER_MODE_CHANGED`` event. Tier and attention
        are absent from ``memory.index_projection``, so queuing an embedding
        and index write would produce byte-identical retrieval state. The
        caller holds the canonical writer lock while this transaction commits.
        """
        if event is not None and event.record_id != record.id:
            raise ValueError('lifecycle event must name the changed record')
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._upsert_record_core(conn, record)
            if event is not None:
                conn.execute(_EVENT_INSERT_SQL, _event_row(event))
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
        projection work. Every correction that changes retrieval-visible
        record state keeps the default projection obligation.
        """

        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for record in records:
                self._upsert_record_core(conn, record)
            conn.executemany(
                _EVENT_INSERT_SQL,
                [_event_row(event) for event in events],
            )
            if enqueue_projection:
                for record in records:
                    self._enqueue_projection_core(conn, record.id, 'upsert')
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
                self._upsert_record_core(conn, record)
            if events:
                conn.executemany(
                    _EVENT_INSERT_SQL,
                    [_event_row(event) for event in events],
                )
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
            for record in records:
                self._enqueue_projection_core(conn, record.id, 'upsert')
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_import_detach(self, record_ids: set[str]) -> int:
        """Atomically remove one detached native-import family."""

        if not record_ids:
            return 0
        conn = self._connection()
        ordered = sorted(record_ids)
        placeholders = ','.join('?' for _ in ordered)
        try:
            conn.execute('BEGIN IMMEDIATE')
            existing = {
                str(row['id'])
                for row in conn.execute(
                    f'SELECT id FROM records WHERE id IN ({placeholders})',
                    ordered,
                ).fetchall()
            }
            if existing != record_ids:
                raise ValueError(
                    'native import family changed after detach planning; re-run the plan'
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
    def commit_forget_state(
        self,
        *,
        records: dict[str, MemoryRecord],
        edges: dict[str, MemoryEdge],
    ) -> None:
        """Persist a forget's record and topology state as one transaction.

        Forgetting removes the record's lifecycle events and every delivered-
        query link naming it; an occurrence those deletions orphaned is
        deleted too. The receipt-settlement ledger survives so a replayed
        acknowledgement can never recreate the erased evidence.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._write_records_core(conn, records)
            self._write_edges_core(conn, edges)
            remaining_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            removed = sorted(old_ids - remaining_ids)
            for record_id in removed:
                self._enqueue_projection_core(conn, record_id, 'delete')
            if removed:
                placeholders = ','.join('?' for _ in removed)
                conn.execute(
                    f'DELETE FROM events WHERE record_id IN ({placeholders})',
                    removed,
                )
                self._delete_query_result_links_core(
                    conn,
                    memory_ids=removed,
                )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Trusted-delivery settlement and encrypted query history
    # ------------------------------------------------------------------

    @staticmethod
    def _delete_query_result_links_core(
        conn: Any,
        *,
        memory_ids: list[str] | tuple[str, ...] | set[str] | None = None,
        all_links: bool = False,
    ) -> None:
        """Delete result links and only the occurrences those deletes orphan.

        The caller owns the surrounding transaction.  Targeted removals first
        capture the affected occurrence ids through the indexed memory-id
        lookup, delete the requested links, and then delete an occurrence only
        when an indexed existence probe finds no surviving link.  Work scales
        with links being removed; ordinary mutation never scans the full
        occurrence table.
        """
        if all_links:
            if memory_ids is not None:
                raise ValueError(
                    'query-link deletion cannot combine all_links with memory ids'
                )
            conn.execute('DELETE FROM query_result_links')
            conn.execute('DELETE FROM query_occurrences')
            return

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
                conn.executemany(
                    _EVENT_INSERT_SQL,
                    [_event_row(event) for event in events],
                )
            # Deliberately NO projection obligation. Settlement mutates only
            # lifecycle fields and `updated_at`, and the current projection
            # carries neither — `record_to_chunk` projects `observed_at`, not
            # `updated_at`, and no tier/attention state at all. The re-projected
            # row would be byte-identical, so the obligation bought nothing and
            # cost a full embed, an index write, and a searcher cache
            # invalidation per credited record; worse, until the drainer
            # cleared it the record counted as an unindexed write and was
            # reserved ahead of ranked evidence in the next recall. If a
            # projected field ever derives from lifecycle, enqueue only after
            # proving that the projected bytes actually changed.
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

    def _rebuild_projection_outbox_core(
        self,
        conn: Any,
        *,
        old_ids: set[str],
        remaining_ids: set[str],
    ) -> None:
        """Rebuild obligations from the exact post-replacement store state.

        Held rows remain in ``records`` for recovery but are not readable or
        projectable. They therefore need a delete obligation after a full
        outbox reset; omitting them can leave pre-hold content served forever.
        """
        held_ids = {
            str(row['record_id'])
            for row in conn.execute(
                'SELECT h.record_id FROM record_holds AS h '
                'JOIN records AS r ON r.id = h.record_id'
            ).fetchall()
        }
        conn.execute('DELETE FROM projection_outbox')
        for record_id in sorted(old_ids - remaining_ids):
            self._enqueue_projection_core(conn, record_id, 'delete')
        for record_id in sorted(remaining_ids):
            self._enqueue_projection_core(
                conn,
                record_id,
                'delete' if record_id in held_ids else 'upsert',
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

    def subject_events_for_record(self, record_id: str) -> list[MemoryEvent]:
        """Events whose SUBJECT is ``record_id`` — fully index-served.

        The record-id index serves this directly. Lifecycle, correction, and
        inspection all use this one bounded path; no payload scan is needed.
        """
        conn = self._connection()
        return [
            MemoryEvent.from_dict(json.loads(row['payload']))
            for row in conn.execute(
                'SELECT payload FROM events '
                'WHERE record_id = ? ORDER BY rowid ASC',
                (record_id,),
            ).fetchall()
        ]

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

    def _write_events_core(self, conn: Any, events: list[MemoryEvent]) -> None:
        """Replace exact current event state inside a larger transaction.

        Portable import, recovery, and fixture snapshot replacement preserve
        every current event supplied by their already-validated payloads.
        Non-current vocabulary cannot construct ``MemoryEvent`` and therefore
        never reaches this writer.
        """
        conn.execute('DELETE FROM events')
        conn.executemany(
            _EVENT_INSERT_SQL,
            [_event_row(event) for event in events],
        )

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

    @_requires_store_effect(Effect.MUTATE)
    def _append_event_unlocked(self, event: MemoryEvent) -> None:
        """Append a single event without acquiring the store-level lock.

        The forget protocol and engine call this inside a
        ``MemoryStore._locked`` context.
        """
        conn = self._connection()
        conn.execute(_EVENT_INSERT_SQL, _event_row(event))
        conn.commit()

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
    # Public API — bindings (Memory Anchors; raw-payload round-trip)
    # ------------------------------------------------------------------

    def read_bindings(self) -> list[dict[str, Any]]:
        conn = self._connection()
        return [
            json.loads(row['payload'])
            for row in conn.execute(
                'SELECT payload FROM memory_source_bindings'
            ).fetchall()
        ]

    @_requires_store_effect(Effect.MUTATE)
    def write_bindings(self, bindings: list[dict[str, Any]]) -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._write_bindings_core(conn, bindings)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def _write_bindings_core(
        self, conn: Any, bindings: list[dict[str, Any]]
    ) -> None:
        """DELETE+INSERT all bindings on an ALREADY-OPEN transaction (see
        :meth:`_write_records_core` for the spanning-transaction rationale)."""
        conn.execute('DELETE FROM memory_source_bindings')
        for binding in bindings:
            payload_json = json.dumps(binding, sort_keys=True)
            conn.execute(
                'INSERT INTO memory_source_bindings ('
                'binding_id, record_id, source_path, provider, '
                'created_at, updated_at, schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?)',
                (
                    str(binding.get('binding_id', '')),
                    str(binding.get('record_id', '')),
                    str(binding.get('source_path', '')),
                    binding.get('provider'),
                    str(binding.get('created_at', '')),
                    str(binding.get('updated_at', '')),
                    int(binding.get('schema_version', 1)),
                    payload_json,
                ),
            )

    # ------------------------------------------------------------------
    # Public API — conversations
    # ------------------------------------------------------------------

    def read_conversations(self) -> list[dict[str, Any]]:
        conn = self._connection()
        return [
            json.loads(row['payload'])
            for row in conn.execute(
                'SELECT payload FROM conversations'
            ).fetchall()
        ]

    @_requires_store_effect(Effect.MUTATE)
    def write_conversations(self, conversations: list[dict[str, Any]]) -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._write_conversations_core(conn, conversations)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def _write_conversations_core(
        self, conn: Any, conversations: list[dict[str, Any]],
    ) -> None:
        """Replace conversations on an already-open spanning transaction."""
        conn.execute('DELETE FROM conversations')
        for convo in conversations:
            payload_json = json.dumps(convo, sort_keys=True)
            conn.execute(
                'INSERT INTO conversations ('
                'conversation_id, created_at, updated_at, schema_version, payload'
                ') VALUES (?,?,?,?,?)',
                (
                    str(convo.get('conversation_id', convo.get('id', ''))),
                    str(convo.get('created_at', '')),
                    str(convo.get('updated_at', '')),
                    int(convo.get('schema_version', 1)),
                    payload_json,
                ),
            )

    @_requires_store_effect(Effect.REPLACE)
    def commit_portable_import(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent],
        edges: dict[str, MemoryEdge],
        bindings: list[dict[str, Any]],
        conversations: list[dict[str, Any]],
    ) -> None:
        """Replace every portable memory table as one crash-atomic unit.

        The audit table is deliberately retained: importing memory must not
        erase local security history. Classifier stamps and non-schema store
        metadata describe the replaced dataset, so they are cleared. The
        projection outbox is rebuilt to delete vanished or held ids and upsert
        every readable resulting record.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._write_records_core(conn, records)
            self._write_events_core(conn, events)
            self._write_edges_core(conn, edges)
            self._write_bindings_core(conn, bindings)
            self._write_conversations_core(conn, conversations)
            remaining_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._rebuild_projection_outbox_core(
                conn,
                old_ids=old_ids,
                remaining_ids=remaining_ids,
            )
            conn.execute('DELETE FROM stamp_ledger')
            # The replaced dataset's delivered-query evidence describes records
            # that no longer exist here; the settlement ledger is cleared with
            # it because a pre-import receipt can never be validly re-acked
            # against the imported dataset.
            self._delete_query_result_links_core(conn, all_links=True)
            conn.execute('DELETE FROM delivery_receipts')
            conn.execute(
                "DELETE FROM daecore_meta WHERE key != 'encrypted_schema_version'"
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Internal whole-store operations used by the lifecycle engine.
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Atomic snapshot seeding and recovery
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.REPLACE)
    def replace_snapshot_contents(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent],
        edges: dict[str, MemoryEdge],
        bindings: list[dict[str, Any]] | None,
    ) -> None:
        """Replace snapshot-owned tables as one crash-atomic transaction.

        ``bindings=None`` leaves the existing binding table untouched.
        Projection obligations are rebuilt from the resulting record set.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._write_records_core(conn, records)
            self._write_events_core(conn, events)
            self._write_edges_core(conn, edges)
            if bindings is not None:
                self._write_bindings_core(conn, bindings)
            remaining_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            removed_ids = old_ids - remaining_ids
            self._rebuild_projection_outbox_core(
                conn,
                old_ids=old_ids,
                remaining_ids=remaining_ids,
            )
            self._delete_query_result_links_core(
                conn,
                memory_ids=sorted(removed_ids),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.REPLACE)
    def commit_snapshot_restore(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent] | None,
        edges: dict[str, MemoryEdge],
        restored_ids: set[str],
    ) -> None:
        """Persist a snapshot restore's records+events+edges ATOMICALLY.

        Uses one ``BEGIN IMMEDIATE`` (a crash rolls the whole restore back) but
        does not reset the projection outbox. A restore is additive, and
        clearing the outbox would discard
        pending obligations for records this restore never touched — a
        `delete` queued by an earlier forget would be silently dropped and
        the forgotten content would keep being served from the index. Only
        the restored ids get an obligation, so an unrelated restore cannot
        re-project the whole store either.

        ``events=None`` leaves the event history exactly as it is; the
        caller appends instead. It exists for a caller that could not read
        the current history and therefore must not rewrite it.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._write_records_core(conn, records)
            if events is not None:
                self._write_events_core(conn, events)
            self._write_edges_core(conn, edges)
            for record_id in sorted(restored_ids):
                self._enqueue_projection_core(conn, record_id, 'upsert')
            remaining_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            self._delete_query_result_links_core(
                conn,
                memory_ids=sorted(old_ids - remaining_ids),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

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


def _record_row(record: MemoryRecord) -> tuple:
    """Build the explicit-column tuple for the records INSERT.

    The payload column stores the full to_dict() JSON; explicit columns
    are a subset used for SQL filtering. read_records() always rehydrates
    from payload so any future field added to MemoryRecord without a
    column update still survives round-trip.
    """
    d = record.to_dict()
    return (
        d['id'],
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


def _event_row(event: MemoryEvent) -> tuple:
    d = event.to_dict()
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
    'STORE_FILENAME',
    'EncryptedDbUnavailable',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'SqlcipherBackend',
]
