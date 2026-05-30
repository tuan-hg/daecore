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
    format_time,
    utc_now,
)
from daecore.storage.encrypted import (
    EncryptedDbUnavailable,
    open_encrypted_db,
)
from daecore.storage.encrypted_schema import init_encrypted_schema

STORE_FILENAME = 'store.enc'
"""Per-project encrypted store filename under <memory_dir>/."""


class SqlcipherBackend:
    """Encrypted peer to :class:`JsonlBackend`.

    Constructor mirrors the JSONL signature loosely — the high-level
    :class:`MemoryStore` knows whether to pass a ``config_or_root`` or a
    ``(memory_dir, key)`` pair and routes accordingly. Both code paths
    end up with a populated ``self.memory_dir`` and an open SQLCipher
    connection.

    The ``archon_per_project`` table reserves a per-project audit surface;
    v1 exposes only explicit append/read helpers for tests and diagnostics.
    """

    def __init__(self, memory_dir: Path | str, key: bytes):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.memory_dir / STORE_FILENAME
        # Path stubs to keep tests + diagnostics legible — none of these
        # are written for the sqlcipher backend; the forget protocol uses
        # them only to populate forensic manifest metadata.
        self.records_path = self.memory_dir / 'records.jsonl'
        self.events_path = self.memory_dir / 'events.jsonl'
        self.edges_path = self.memory_dir / 'edges.jsonl'
        self.lock_path = self.memory_dir / '.store.lock'
        self._key = bytes(key)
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
            conn = open_encrypted_db(self.store_path, self._key)
            try:
                init_encrypted_schema(conn)
            except Exception:
                conn.close()
                raise
            self._conn = conn
        return self._conn

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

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

    def write_records(self, records: dict[str, MemoryRecord]) -> None:
        """Replace the stored records with the supplied mapping.

        Full-replace semantics match :meth:`JsonlBackend._write_records`
        — the JSONL backend atomically rewrites the file; the SQLCipher
        backend uses DELETE+INSERT inside a single transaction so the
        end state is identical from the caller's point of view.
        """
        conn = self._connection()
        ordered = sorted(records.values(), key=lambda r: (r.created_at, r.id))
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('DELETE FROM records')
            conn.executemany(
                'INSERT INTO records ('
                'id, content, tier, state, source, source_origin, scope, '
                'confidence, strength, base_half_life_hours, created_at, '
                'updated_at, last_activated_at, recall_count, '
                'successful_use_count, validated_use_count, conflict_count, '
                'activation_count, superseded_by, content_type, '
                'epistemic_class, lifecycle_state, validation_status, '
                'action_vector, memory_kind, zone, valid_at, invalid_at, '
                'observed_at, superseded_at, schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                [_record_row(record) for record in ordered],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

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

    def write_events(self, events: list[MemoryEvent]) -> None:
        """Replace stored events with the supplied list.

        The events table is append-only in normal operation; this method
        is intended for migration helpers + forget-protocol recovery.
        """
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('DELETE FROM events')
            conn.executemany(
                'INSERT INTO events ('
                'record_id, event_type, created_at, reason, delta_strength, '
                'half_life_multiplier, schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?)',
                [_event_row(event) for event in events],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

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
            # the byte budget is exhausted.  We include the row that first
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

    def write_edges(self, edges: dict[str, MemoryEdge]) -> None:
        conn = self._connection()
        ordered = sorted(edges.values(), key=lambda e: (e.created_at, e.id))
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('DELETE FROM edges')
            conn.executemany(
                'INSERT INTO edges ('
                'edge_id, source_id, target_id, edge_type, weight, '
                'activation_count, created_at, updated_at, last_activated_at, '
                'schema_version, payload'
                ') VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                [_edge_row(edge) for edge in ordered],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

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

    def write_bindings(self, bindings: list[dict[str, Any]]) -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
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
            conn.commit()
        except Exception:
            conn.rollback()
            raise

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

    def write_conversations(self, conversations: list[dict[str, Any]]) -> None:
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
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
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Public API — archon_per_project audit surface
    # ------------------------------------------------------------------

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
    # Daemon-only exempt-append: procedural rule firing stats.
    #
    # These three methods are the ONLY write path for procedural_rule_stats.
    # They are intentionally NOT exposed on MemoryStore and NOT referenced
    # from any server/tools module. The structural fence (absence of any
    # pass-through on MemoryStore and any import in server/tools) is the
    # sole enforcement mechanism in v1; tests in
    # tests/storage/test_procedural_rule_stats.py assert the fence holds.
    #
    # Writer identity is always "daemon" by construction: only daemon-internal
    # code (e.g., salience/stats.py) calls these methods; the MCP tool path
    # cannot reach them. No writer column is stored — the structural isolation
    # is the record of identity, consistent with how append_archon_per_project
    # handles daemon-internal writes.
    #
    # Reads are scoped by rule_id (and optionally project_id through
    # read_all_rule_stats filtering by the caller) so a future store cutover
    # can partition by project_id without cross-project drift.
    # ------------------------------------------------------------------

    def increment_rule_fire_stats(self, rule_id: str, project_id: str) -> None:
        """Atomically increment the cross-session lifetime fire counter.

        On the first call for a given rule_id the row is created; subsequent
        calls increment fire_count_lifetime and update last_fired_at. This is
        an UPSERT — safe to call concurrently from within the daemon; SQLite WAL
        handles serialization. Per-session fire counts are NOT tracked here (the
        daemon is a singleton serving concurrent sessions); the engine holds
        session-scoped counts in-memory keyed by session_id.
        """
        conn = self._connection()
        ts = format_time(utc_now())
        try:
            conn.execute(
                """
                INSERT INTO procedural_rule_stats
                    (rule_id, project_id, fire_count_lifetime,
                     grounded_count, ignored_count, corrected_count,
                     last_fired_at, last_grounded_at)
                VALUES (?, ?, 1, 0, 0, 0, ?, NULL)
                ON CONFLICT(rule_id) DO UPDATE SET
                    fire_count_lifetime = fire_count_lifetime + 1,
                    last_fired_at       = excluded.last_fired_at
                """,
                (rule_id, project_id, ts),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def read_rule_stats(self, rule_id: str) -> dict[str, Any] | None:
        """Return the stats row for a single rule, or None if not found.

        Returns a plain dict with keys matching the procedural_rule_stats
        columns. The caller should not assume stable ordering of columns
        beyond what is documented in the DDL.
        """
        conn = self._connection()
        row = conn.execute(
            'SELECT rule_id, project_id, fire_count_lifetime, '
            'grounded_count, ignored_count, corrected_count, '
            'last_fired_at, last_grounded_at '
            'FROM procedural_rule_stats WHERE rule_id = ?',
            (rule_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def read_all_rule_stats(self) -> list[dict[str, Any]]:
        """Return all rows from procedural_rule_stats ordered by rule_id.

        Returns a list of plain dicts. An empty store returns an empty list.
        Callers that need project-scoped reads should filter the returned
        list by project_id to avoid cross-project drift on future cutovers.
        """
        conn = self._connection()
        rows = conn.execute(
            'SELECT rule_id, project_id, fire_count_lifetime, '
            'grounded_count, ignored_count, corrected_count, '
            'last_fired_at, last_grounded_at '
            'FROM procedural_rule_stats ORDER BY rule_id ASC',
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_rule_stats(self, rule_ids) -> int:
        """Delete firing-stats rows for the given rule ids (forget cascade).

        Daemon-internal — the same exempt channel as the increment path, not
        MCP-reachable. Returns the number of rows removed. Used by the forget
        protocol so a deleted procedural rule leaves no durable firing metadata
        (counts, last-fired time, project association) behind.
        """
        ids = [rid for rid in rule_ids if rid]
        if not ids:
            return 0
        conn = self._connection()
        placeholders = ','.join('?' for _ in ids)
        try:
            cur = conn.execute(
                f'DELETE FROM procedural_rule_stats WHERE rule_id IN ({placeholders})',
                ids,
            )
            conn.commit()
            return cur.rowcount
        except Exception:
            conn.rollback()
            raise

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
        d.get('scope'),
        float(d.get('confidence', 0.0)),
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
    'SqlcipherBackend',
]
# NOTE: increment_rule_fire_stats, read_rule_stats, read_all_rule_stats are
# intentionally NOT in __all__ — they are daemon-internal only and must not
# appear in wildcard imports or be discoverable through the public surface.
