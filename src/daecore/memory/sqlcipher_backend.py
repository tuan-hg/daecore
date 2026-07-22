"""SQLCipher peer to JsonlBackend.

Public API matches the public surface used by :class:`MemoryStore` and
the forget protocol:

  - ``read_records()``  / ``write_records(records)``
  - ``read_events()``   / ``write_events(events)``  (replaces full chain)
  - ``read_edges()``    / ``write_edges(edges)``
  - ``read_bindings()`` / ``write_bindings(bindings)``  (Memory Anchors)
  - ``read_conversations()`` / ``write_conversations(conversations)``
  - ``append_event(event)``  (chain-append used by the engine)
  - ``list_events()`` / ``list_edges()`` / ``last_observed_at()``
  - ``_append_event_unlocked(event)`` (forget protocol calls this inside
    its own ``MemoryStore._locked`` context)

The backend serializes every record / event / edge as the same
``to_dict()`` JSON form the JSONL backend emits, with explicit columns
mirroring the multi-axis schema-v2 fields so SQL queries can filter
without parsing the payload. ``from_dict`` rehydrates the dataclass from
the ``payload`` column on read, guaranteeing round-trip equivalence with
the JSONL backend even for fields the explicit columns do not capture.

Lock semantics: the SQLCipher database has its own SQLite WAL coordinator,
but the operator-facing ``MemoryStoreLockTimeout`` / ``MemoryStoreWriteError``
exceptions remain authoritative — :class:`MemoryStore._locked` is the
mutex callers acquire around multi-write transactions (forget snapshots,
multi-record activation). The backend does not duplicate that lock; it
delegates to the store-level lock and lets SQLite WAL handle low-level
serialization.
"""
from __future__ import annotations

import json
import threading
from functools import wraps
from pathlib import Path
from typing import Any

from daecore.memory.jsonl_backend import (
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.schema import (
    MemoryEdge,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    ProjectionObligation,
    format_time,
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
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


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
    """Encrypted peer to :class:`JsonlBackend`.

    Constructor mirrors the JSONL signature loosely — the high-level
    :class:`MemoryStore` knows whether to pass a ``config_or_root`` or a
    ``(memory_dir, key)`` pair and routes accordingly. Both code paths
    end up with a populated ``self.memory_dir``; the SQLCipher connection
    opens lazily on first use after the active-filesystem guard runs.

    The ``archon_per_project`` table reserves a per-project audit surface;
    v1 exposes only explicit append/read helpers for tests and diagnostics.
    """

    def __init__(self, memory_dir: Path | str, key: bytes, *, mode: str = 'active'):
        self.memory_dir = Path(memory_dir)
        self.store_path = self.memory_dir / STORE_FILENAME
        # Path stubs to keep tests + diagnostics legible — none of these
        # are written for the sqlcipher backend; the forget protocol uses
        # them only to populate forensic manifest metadata.
        self.records_path = self.memory_dir / 'records.jsonl'
        self.events_path = self.memory_dir / 'events.jsonl'
        self.edges_path = self.memory_dir / 'edges.jsonl'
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
                try:
                    validate_encrypted_schema(conn)
                except EncryptedSchemaMismatchError:
                    # Interrupted first provisioning or an older additive
                    # schema: the DDL is idempotent (contract in
                    # encrypted_schema.py), so heal in place and fail closed
                    # only on divergence the DDL cannot reconcile.
                    from daecore.operations.runtime import domain_authority_scope

                    with domain_authority_scope(
                        internal_operation_type=_DIRECT_STORE_MUTATION,
                        authority=Authority.CANONICAL_STORE,
                        effect=Effect.MUTATE,
                    ):
                        init_encrypted_schema(conn)
                    validate_encrypted_schema(conn)
        except Exception:
            conn.close()
            raise
        return conn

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
        encapsulated inside this backend boundary.
        """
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

    # ------------------------------------------------------------------
    # Public API — records
    # ------------------------------------------------------------------

    def read_records(self) -> dict[str, MemoryRecord]:
        """Return ``{id: MemoryRecord}`` for every stored record."""
        conn = self._connection()
        out: dict[str, MemoryRecord] = {}
        for row in conn.execute(
            'SELECT id, payload FROM records'
        ).fetchall():
            payload = json.loads(row['payload'])
            record = MemoryRecord.from_dict(payload)
            out[record.id] = record
        return out

    def iter_record_batches(self, *, batch_size: int = 256):
        """Read bounded keyset pages without pinning a cursor during inference."""
        if batch_size < 1:
            raise ValueError("record batch size must be positive")
        last_id: str | None = None
        while True:
            if last_id is None:
                rows = self._connection().execute(
                    "SELECT id, payload FROM records ORDER BY id LIMIT ?",
                    (batch_size,),
                ).fetchall()
            else:
                rows = self._connection().execute(
                    "SELECT id, payload FROM records WHERE id > ? "
                    "ORDER BY id LIMIT ?",
                    (last_id, batch_size),
                ).fetchall()
            if not rows:
                break
            last_id = str(rows[-1]["id"])
            yield [
                MemoryRecord.from_dict(json.loads(row["payload"])) for row in rows
            ]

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
            'SELECT payload FROM records WHERE id = ?', (record_id,)
        ).fetchone()
        if row is None:
            return None
        return MemoryRecord.from_dict(json.loads(row['payload']))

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
            'SELECT payload FROM records WHERE superseded_by = ?', (record_id,)
        ).fetchall()
        return [MemoryRecord.from_dict(json.loads(r['payload'])) for r in rows]

    @_requires_store_effect(Effect.MUTATE)
    def write_records(self, records: dict[str, MemoryRecord]) -> None:
        """Replace the stored records with the supplied mapping.

        Full-replace semantics match :meth:`JsonlBackend._write_records`
        — the JSONL backend atomically rewrites the file; the SQLCipher
        backend uses DELETE+INSERT inside a single transaction so the
        end state is identical from the caller's point of view.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_payloads = {
                str(row['id']): str(row['payload'])
                for row in conn.execute(
                    'SELECT id, payload FROM records'
                ).fetchall()
            }
            self._write_records_core(conn, records)
            new_payloads = {
                record_id: json.dumps(record.to_dict(), sort_keys=True)
                for record_id, record in records.items()
            }
            for record_id in sorted(old_payloads.keys() - new_payloads.keys()):
                self._enqueue_projection_core(conn, record_id, 'delete')
            for record_id in sorted(new_payloads):
                if old_payloads.get(record_id) != new_payloads[record_id]:
                    self._enqueue_projection_core(conn, record_id, 'upsert')
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _write_records_core(
        self, conn: Any, records: dict[str, MemoryRecord]
    ) -> None:
        """DELETE+INSERT all records on an ALREADY-OPEN transaction.

        Transaction-less core so a multi-table migration (``commit_rekey``)
        can span records+events+edges+bindings in ONE ``BEGIN IMMEDIATE`` --
        SQLCipher errors on a nested ``BEGIN`` (the connection runs in legacy
        implicit-transaction mode), so the spanning caller owns the BEGIN/commit
        and calls the core directly.
        """
        ordered = sorted(records.values(), key=lambda r: (r.created_at, r.id))
        conn.execute('DELETE FROM records')
        conn.executemany(
            'INSERT INTO records ('
            'id, content, tier, state, source, source_origin, '
            'confidence, strength, base_half_life_hours, created_at, '
            'updated_at, last_activated_at, recall_count, '
            'successful_use_count, validated_use_count, conflict_count, '
            'activation_count, superseded_by, content_type, '
            'epistemic_class, lifecycle_state, validation_status, '
            'action_vector, memory_kind, zone, valid_at, invalid_at, '
            'observed_at, superseded_at, schema_version, payload'
            ') VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            [_record_row(record) for record in ordered],
        )

    def _upsert_record_core(self, conn: Any, record: MemoryRecord) -> None:
        conn.execute(
            'INSERT OR REPLACE INTO records ('
            'id, content, tier, state, source, source_origin, '
            'confidence, strength, base_half_life_hours, created_at, '
            'updated_at, last_activated_at, recall_count, '
            'successful_use_count, validated_use_count, conflict_count, '
            'activation_count, superseded_by, content_type, '
            'epistemic_class, lifecycle_state, validation_status, '
            'action_vector, memory_kind, zone, valid_at, invalid_at, '
            'observed_at, superseded_at, schema_version, payload'
            ') VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            _record_row(record),
        )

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
            conn.execute(
                'INSERT INTO events ('
                'record_id, event_type, created_at, reason, delta_strength, '
                'half_life_multiplier, schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?)',
                _event_row(event),
            )
            self._enqueue_projection_core(conn, record.id, 'upsert')
            if stamp_entry is not None:
                self._append_stamp_core(conn, stamp_entry)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.MUTATE)
    def commit_activation(
        self,
        record: MemoryRecord,
        event: MemoryEvent,
        *,
        edges: dict[str, MemoryEdge] | None = None,
    ) -> None:
        """Atomically persist activation state, event, edges, and projection."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._upsert_record_core(conn, record)
            conn.execute(
                'INSERT INTO events ('
                'record_id, event_type, created_at, reason, delta_strength, '
                'half_life_multiplier, schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?)',
                _event_row(event),
            )
            if edges is not None:
                self._write_edges_core(conn, edges)
            self._enqueue_projection_core(conn, record.id, 'upsert')
            conn.commit()
        except Exception:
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
        except Exception:
            conn.rollback()
            raise

    def pending_projection(
        self, *, limit: int | None = None, max_attempts: int | None = None,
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
        sql += ' ORDER BY seq ASC'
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
    def clear_projection_outbox(self) -> int:
        """Clear obligations after a verified full-store projection rebuild."""
        conn = self._connection()
        row = conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()
        count = int(row[0]) if row else 0
        conn.execute('DELETE FROM projection_outbox')
        conn.commit()
        return count

    @_requires_store_effect(Effect.MUTATE)
    def record_projection_failure(self, seq: int, error: str) -> None:
        conn = self._connection()
        conn.execute(
            'UPDATE projection_outbox SET attempts = attempts + 1, '
            'last_error = ? WHERE seq = ?',
            (str(error)[:2000], seq),
        )
        conn.commit()

    def pending_projection_records(self, *, limit: int | None = None) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        for item in self.pending_projection(limit=limit):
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

    @_requires_store_effect(Effect.MUTATE)
    def append_stamp_ledger(self, entry: dict[str, Any]) -> None:
        conn = self._connection()
        self._append_stamp_core(conn, entry)
        conn.commit()

    def read_stamp_ledger(self) -> list[dict[str, Any]]:
        return [
            json.loads(row['payload'])
            for row in self._connection().execute(
                'SELECT payload FROM stamp_ledger ORDER BY seq ASC'
            ).fetchall()
        ]

    def last_observed_at(self):
        """Return max observed_at across stored records (engine monotonic gate).

        Matches JsonlBackend.last_observed_at()'s contract — returns None
        when the store is empty or no record carries an observed_at value.
        """
        records = self.read_records()
        candidates = [r.observed_at for r in records.values() if r.observed_at is not None]
        if not candidates:
            return None
        return max(candidates)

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

    @_requires_store_effect(Effect.MUTATE)
    def write_events(self, events: list[MemoryEvent]) -> None:
        """Replace stored events with the supplied list.

        The events table is append-only in normal operation; this method
        is intended for migration helpers + forget-protocol recovery.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._write_events_core(conn, events)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _write_events_core(self, conn: Any, events: list[MemoryEvent]) -> None:
        """DELETE+INSERT all events on an ALREADY-OPEN transaction (see
        :meth:`_write_records_core` for the spanning-transaction rationale)."""
        conn.execute('DELETE FROM events')
        conn.executemany(
            'INSERT INTO events ('
            'record_id, event_type, created_at, reason, delta_strength, '
            'half_life_multiplier, schema_version, payload'
            ') VALUES (?,?,?,?,?,?,?,?)',
            [_event_row(event) for event in events],
        )

    def _recent_events(self, *, max_bytes: int | None = None) -> list[MemoryEvent]:
        """Return recent events for the engine's intake-pressure check.

        Mirrors :meth:`JsonlBackend._recent_events` semantics — the JSONL
        peer reads only the tail of events.jsonl by seeking to ``-max_bytes``
        from end-of-file. The SQLCipher peer approximates the same intake-
        pressure heuristic by walking rows newest-first and accumulating
        ``LENGTH(payload)`` bytes, stopping once the threshold is crossed
        (the row that crosses the threshold is included, matching JSONL's
        partial-line-after-seek behaviour).  When ``max_bytes`` is None the
        implementation falls back to the previous row-count cap.
        """
        conn = self._connection()
        if max_bytes is None:
            # No byte budget — use the row-count cap that approximates the
            # JSONL default ~2 MB tail (roughly 5 000 events).
            rows = conn.execute(
                'SELECT payload FROM events ORDER BY rowid DESC LIMIT 5000'
            ).fetchall()
        else:
            # Walk newest-first; accumulate payload byte sizes; stop once
            # the byte budget is exhausted.  Include the row that first
            # crosses the threshold so the behaviour mirrors JSONL's seek
            # which may include a partially-scanned first line.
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
        # Restore chronological order for parity with JsonlBackend
        # (which returns them in append order).
        out.reverse()
        return out

    @_requires_store_effect(Effect.MUTATE)
    def _append_event_unlocked(self, event: MemoryEvent) -> None:
        """Append a single event without acquiring the store-level lock.

        Matches the JsonlBackend method name so forget.py and the engine
        can call it inside a ``MemoryStore._locked`` context.
        """
        conn = self._connection()
        conn.execute(
            'INSERT INTO events ('
            'record_id, event_type, created_at, reason, delta_strength, '
            'half_life_multiplier, schema_version, payload'
            ') VALUES (?,?,?,?,?,?,?,?)',
            _event_row(event),
        )
        conn.commit()

    def append_event(self, event: MemoryEvent) -> None:
        """Public single-event append; caller MUST hold the store lock."""
        self._append_event_unlocked(event)

    def append_event_type(
        self,
        record_id: str,
        event_type: MemoryEventType,
        *,
        created_at=None,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.append_event(
            MemoryEvent(
                record_id=record_id,
                event_type=event_type,
                created_at=created_at or utc_now(),
                reason=reason,
                metadata=dict(metadata or {}),
            )
        )

    # ------------------------------------------------------------------
    # Public API — edges
    # ------------------------------------------------------------------

    def read_edges(self) -> dict[str, MemoryEdge]:
        return self._read_edges()

    def _read_edges(self) -> dict[str, MemoryEdge]:
        conn = self._connection()
        out: dict[str, MemoryEdge] = {}
        for row in conn.execute(
            'SELECT payload FROM edges'
        ).fetchall():
            edge = MemoryEdge.from_dict(json.loads(row['payload']))
            out[edge.id] = edge
        return out

    @_requires_store_effect(Effect.MUTATE)
    def write_edges(self, edges: dict[str, MemoryEdge]) -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            self._write_edges_core(conn, edges)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _write_edges_core(self, conn: Any, edges: dict[str, MemoryEdge]) -> None:
        """DELETE+INSERT all edges on an ALREADY-OPEN transaction (see
        :meth:`_write_records_core` for the spanning-transaction rationale)."""
        ordered = sorted(edges.values(), key=lambda e: (e.created_at, e.id))
        conn.execute('DELETE FROM edges')
        conn.executemany(
            'INSERT INTO edges ('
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
        except Exception:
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
        except Exception:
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
        projection outbox is rebuilt to delete vanished ids and upsert every
        imported record.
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
            conn.execute('DELETE FROM projection_outbox')
            for record_id in sorted(old_ids - records.keys()):
                self._enqueue_projection_core(conn, record_id, 'delete')
            for record_id in sorted(records):
                self._enqueue_projection_core(conn, record_id, 'upsert')
            conn.execute('DELETE FROM stamp_ledger')
            conn.execute(
                "DELETE FROM daecore_meta WHERE key != 'encrypted_schema_version'"
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Public API — archon_per_project audit surface
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.MUTATE)
    def append_archon_per_project(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        timestamp: str | None = None,
        decision_id: str | None = None,
        severity: str | None = None,
        correlation_id: str | None = None,
        causality_parent_event_id: str | None = None,
        trigger_event_ids: list[str] | None = None,
        prev_hash: str | None = None,
        row_hash: str | None = None,
    ) -> None:
        """Append an entry to the per-project archon log.

        Per-project supplement to the cross-project ``meta.enc.archon_global``:
        records that span one project (project-scoped layer events,
        project-key rotation, project-local breach acknowledgment) land
        here so a project's audit trail travels with the project store.

        Chain-and-correlation fields (``decision_id``, ``severity``,
        ``correlation_id``, ``causality_parent_event_id``,
        ``trigger_event_ids``, ``prev_hash``, ``row_hash``) are stamped
        inside the payload under the ``_archon_meta`` namespace so they
        round-trip through :meth:`read_archon_per_project` without a
        schema migration. The chain walker in ``archon/chain.py`` reads
        them off the payload spread.

        Parameters
        ----------
        kind:
            Event kind discriminator. SemConv vocabulary; current
            valid names live in :mod:`daecore.observability.semconv`.
        payload:
            JSON-serializable event payload. The caller's payload is
            preserved verbatim; ``_archon_meta`` is added alongside.
        timestamp:
            ISO-8601 UTC. Defaults to current UTC.
        """
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        meta: dict[str, Any] = {}
        if decision_id is not None:
            meta['decision_id'] = decision_id
        if severity is not None:
            meta['severity'] = severity
        if correlation_id is not None:
            meta['correlation_id'] = correlation_id
        if causality_parent_event_id is not None:
            meta['causality_parent_event_id'] = causality_parent_event_id
        if trigger_event_ids is not None:
            meta['trigger_event_ids'] = list(trigger_event_ids)
        if prev_hash is not None:
            meta['prev_hash'] = prev_hash
        if row_hash is not None:
            meta['row_hash'] = row_hash
        stored_payload = dict(payload)
        if meta:
            stored_payload['_archon_meta'] = meta
        payload_json = json.dumps(stored_payload, sort_keys=True)
        try:
            conn.execute(
                'INSERT INTO archon_per_project (timestamp, kind, payload)'
                ' VALUES (?, ?, ?)',
                (ts, kind, payload_json),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def read_archon_per_project(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read archon-per-project entries in chronological order.

        Parameters
        ----------
        since:
            ISO-8601 UTC; only entries with timestamp >= since.
        limit:
            Cap on rows returned.
        """
        conn = self._connection()
        if since is not None:
            sql = 'SELECT timestamp, kind, payload FROM archon_per_project WHERE timestamp >= ? ORDER BY id ASC'
            params: tuple = (since,)
        else:
            sql = 'SELECT timestamp, kind, payload FROM archon_per_project ORDER BY id ASC'
            params = ()
        if limit is not None:
            sql += ' LIMIT ?'
            params = (*params, limit)
        rows = conn.execute(sql, params).fetchall()
        return [
            {
                'timestamp': row['timestamp'],
                'kind': row['kind'],
                **json.loads(row['payload']),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Compatibility shims — match JsonlBackend's underscore API so
    # forget.py / engine code that hits ``_read_records`` /
    # ``_write_records`` continues to work without rewrite.
    # ------------------------------------------------------------------

    def _read_records(self) -> dict[str, MemoryRecord]:
        return self.read_records()

    def _write_records(self, records: dict[str, MemoryRecord]) -> None:
        self.write_records(records)

    def _write_edges(self, edges: dict[str, MemoryEdge]) -> None:
        self.write_edges(edges)

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Atomic multi-table migration commit (content-rekey crash-safety)
    # ------------------------------------------------------------------

    @_requires_store_effect(Effect.REPLACE)
    def commit_rekey(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent],
        edges: dict[str, MemoryEdge],
        bindings: list[dict[str, Any]] | None,
    ) -> None:
        """Persist a content-rekey's records+events+edges(+bindings) ATOMICALLY.

        The whole remap lands in ONE ``BEGIN IMMEDIATE`` transaction so a crash
        mid-migration rolls the store back to its pre-rekey state -- records keep
        their OLD ids, so a rerun re-censuses from scratch and reapplies. There
        is no half-migrated window where records are content-keyed but the
        events/edges/bindings still point at vanished old ids. ``bindings=None``
        means the caller has no binding plan to write (leave the table as-is).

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
            conn.execute('DELETE FROM projection_outbox')
            for record_id in sorted(old_ids - records.keys()):
                self._enqueue_projection_core(conn, record_id, 'delete')
            for record_id in sorted(records):
                self._enqueue_projection_core(conn, record_id, 'upsert')
            conn.commit()
        except Exception:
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

        Shares ``commit_rekey``'s single ``BEGIN IMMEDIATE`` (a crash rolls
        the whole restore back) but NOT its projection-outbox reset. A rekey
        rewrites every id, so rebuilding the outbox from scratch is correct
        there; a restore is additive, and clearing the outbox would discard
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
            self._write_records_core(conn, records)
            if events is not None:
                self._write_events_core(conn, events)
            self._write_edges_core(conn, edges)
            for record_id in sorted(restored_ids):
                self._enqueue_projection_core(conn, record_id, 'upsert')
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @_requires_store_effect(Effect.REPLACE)
    def recover_pending_rekey(self, *, clear_journal: bool = True) -> bool:
        """No-op on the encrypted backend: the atomic transaction in
        :meth:`commit_rekey` is self-healing (a crash rolls back), so there is
        never a leftover partial state to replay. Returns False (nothing
        recovered) to match :meth:`JsonlBackend.recover_pending_rekey`'s
        signature, which DOES replay a staged journal."""
        return False

    def pending_rekey_journal_bytes(self) -> None:
        """Interface parity with the JSONL backend: the encrypted backend
        never stages a journal, so there is never pending evidence."""
        return None

    def discard_pending_rekey(self) -> bool:
        """Interface parity with the JSONL backend: nothing to discard."""
        return False

    # ------------------------------------------------------------------
    # Store-wide meta k/v (inside store.enc)
    # ------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        """Read one row from the encrypted ``daecore_meta`` k/v table, or
        ``None`` when absent. The table is created by ``init_encrypted_schema``
        on every connection open, so this is safe on a fresh store. Backend
        peer to the JSONL backend's plaintext ``meta.json`` sidecar — here the
        value lives inside ``store.enc`` (no plaintext residue)."""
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
        drop every write). ``daecore_meta`` is a table apart from the rekey set
        (records/events/edges/bindings), so this write neither participates in
        nor is clobbered by :meth:`commit_rekey`; BEGIN IMMEDIATE serializes it
        against any concurrent writer exactly as the record writers do."""
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute(
                'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                (key, value),
            )
            conn.commit()
        except Exception:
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
        d['tier'],
        d['state'],
        d.get('source'),
        d.get('source_origin'),
        # The physical column keeps its pre-cutover name until the coordinated
        # store-schema migration.  The canonical payload/model already carries
        # only classifier-derived facet_confidence; no legacy value is read.
        (
            float(d['facet_confidence'])
            if d.get('facet_confidence') is not None else None
        ),
        float(d.get('strength', 0.0)),
        float(d.get('base_half_life_hours', 1.0)),
        d['created_at'],
        d['updated_at'],
        d.get('last_activated_at'),
        int(d.get('recall_count', 0)),
        int(d.get('successful_use_count', 0)),
        int(d.get('validated_use_count', 0)),
        int(d.get('conflict_count', 0)),
        int(d.get('activation_count', 0)),
        d.get('superseded_by'),
        d.get('content_type'),
        d.get('epistemic_class'),
        d.get('lifecycle_state'),
        d.get('validation_status'),
        d.get('action_vector'),
        d.get('memory_kind'),
        d.get('zone'),
        d.get('valid_at'),
        d.get('invalid_at'),
        d.get('observed_at'),
        d.get('superseded_at'),
        int(d.get('schema_version', 2)),
        json.dumps(d, sort_keys=True),
    )


def _event_row(event: MemoryEvent) -> tuple:
    d = event.to_dict()
    return (
        d['record_id'],
        d['event_type'],
        d['created_at'],
        d.get('reason'),
        float(d.get('delta_strength', 0.0)),
        float(d.get('half_life_multiplier', 1.0)),
        int(d.get('schema_version', 2)),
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
        int(d.get('schema_version', 2)),
        json.dumps(d, sort_keys=True),
    )


__all__ = [
    'STORE_FILENAME',
    'EncryptedDbUnavailable',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'ProjectionObligation',
    'SqlcipherBackend',
]
