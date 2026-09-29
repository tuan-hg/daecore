"""Encrypted hash-chained assurance ledger and rebuildable projections."""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from daecore.assurance.events import (
    EVENT_SCHEMA_VERSION,
    AssuranceEventFamily,
    AssuranceEventType,
    AssuranceLedgerEvent,
    event_family,
    observation_facts,
    validate_event_payload,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import read_snapshot
from daecore.time_utils import format_time, parse_time, utc_now

GENESIS_HASH = "0" * 64
_HEAD_SEQUENCE_KEY = "assurance_ledger_head_sequence"
_HEAD_HASH_KEY = "assurance_ledger_head_hash"
_HEARTBEAT_HEAD_SEQUENCE_KEY = "assurance_heartbeat_head_sequence"
_HEARTBEAT_HEAD_HASH_KEY = "assurance_heartbeat_head_hash"
HEARTBEAT_ANCHOR_INTERVAL = timedelta(hours=6)
MAX_HEARTBEAT_JOURNAL_ROWS = 512


class LedgerIntegrityError(RuntimeError):
    """The ledger, its durable head, or a chain checkpoint diverged."""


class DuplicateEventConflictError(RuntimeError):
    """An event id was reused for different immutable event facts."""


@dataclass(frozen=True, slots=True)
class LedgerHead:
    sequence: int
    event_hash: str


@dataclass(frozen=True, slots=True)
class HeartbeatReceipt:
    heartbeat_hash: str
    anchor_event: AssuranceLedgerEvent | None


@dataclass(frozen=True, slots=True)
class CheckpointStatus:
    applicable: bool
    verified_count: int = 0
    failed_count: int = 0
    latest_verified: AssuranceLedgerEvent | None = None
    latest_failed: AssuranceLedgerEvent | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _event_hash(
    *,
    sequence: int,
    event_id: str,
    schema_version: int,
    event_type: AssuranceEventType,
    timestamp: str,
    correlation_id: str,
    scope_ref: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    envelope = {
        "sequence": sequence,
        "event_id": event_id,
        "schema_version": schema_version,
        "event_type": event_type.value,
        "timestamp": timestamp,
        "correlation_id": correlation_id,
        "scope_ref": scope_ref,
        "payload": payload,
    }
    digest = hashlib.sha256()
    digest.update(prev_hash.encode("ascii"))
    digest.update(b"|")
    digest.update(_canonical_json(envelope).encode("utf-8"))
    return digest.hexdigest()


def _heartbeat_hash(
    *,
    sequence: int,
    health_id: str,
    scope_ref: str,
    provider_id: str,
    evaluated_at: str,
    base_ledger_sequence: int,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    material = {
        "sequence": sequence,
        "health_id": health_id,
        "scope_ref": scope_ref,
        "provider_id": provider_id,
        "evaluated_at": evaluated_at,
        "base_ledger_sequence": base_ledger_sequence,
        "payload": payload,
    }
    digest = hashlib.sha256()
    digest.update(prev_hash.encode("ascii"))
    digest.update(b"|")
    digest.update(_canonical_json(material).encode("utf-8"))
    return digest.hexdigest()


def _event_from_row(row) -> AssuranceLedgerEvent:
    try:
        sequence = int(row["sequence"])
        schema_version = int(row["schema_version"])
        kind = AssuranceEventType(str(row["event_type"]))
        event_id = validate_opaque_ref(str(row["event_id"]), field="event_id")
        correlation_id = validate_opaque_ref(
            str(row["correlation_id"]),
            field="correlation_id",
        )
        scope_ref = validate_scope_ref(str(row["scope_ref"]))
        timestamp = str(row["timestamp"])
        parsed_time = parse_time(timestamp)
        raw_payload = json.loads(row["payload"])
        if not isinstance(raw_payload, dict):
            raise ValueError("event payload is not an object")
        prev_hash = row["prev_hash"]
        event_hash = row["event_hash"]
        if (
            sequence <= 0
            or parsed_time is None
            or format_time(parsed_time) != timestamp
            or not _is_sha256(prev_hash)
            or not _is_sha256(event_hash)
        ):
            raise ValueError("invalid event envelope")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError(
            "assurance ledger event row is malformed"
        ) from exc
    expected_hash = _event_hash(
        sequence=sequence,
        event_id=event_id,
        schema_version=schema_version,
        event_type=kind,
        timestamp=timestamp,
        correlation_id=correlation_id,
        scope_ref=scope_ref,
        payload=raw_payload,
        prev_hash=prev_hash,
    )
    if event_hash != expected_hash:
        raise LedgerIntegrityError("assurance ledger event hash is invalid")
    try:
        payload = validate_event_payload(kind, raw_payload)
    except (TypeError, ValueError) as exc:
        raise LedgerIntegrityError(
            "assurance ledger event payload is malformed"
        ) from exc
    return AssuranceLedgerEvent(
        sequence=sequence,
        event_id=event_id,
        schema_version=schema_version,
        event_type=kind,
        timestamp=timestamp,
        correlation_id=correlation_id,
        scope_ref=scope_ref,
        payload=payload,
        prev_hash=prev_hash,
        event_hash=event_hash,
    )


def _row_dict(row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


class AssuranceLedger:
    """One logical sequence over the encrypted global metadata store."""

    _PROJECTION_TABLES = (
        "assurance_monitor_state",
        "assurance_schedule_state",
        "assurance_findings",
        "assurance_repairs",
        "assurance_breach_state",
        "assurance_scans",
        "assurance_recovery_state",
        "assurance_recovery_policy",
    )

    def __init__(
        self,
        connection_factory: Callable[[], Any],
        lock: threading.RLock | None = None,
    ) -> None:
        self._connection_factory = connection_factory
        self._lock = lock or threading.RLock()

    def _connection(self):
        conn = self._connection_factory()
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @staticmethod
    def _head_from_meta(conn) -> LedgerHead:
        rows = {
            str(row[0]): str(row[1])
            for row in conn.execute(
                "SELECT key, value FROM daecore_meta WHERE key IN (?, ?)",
                (_HEAD_SEQUENCE_KEY, _HEAD_HASH_KEY),
            ).fetchall()
        }
        if set(rows) != {_HEAD_SEQUENCE_KEY, _HEAD_HASH_KEY}:
            raise LedgerIntegrityError("assurance ledger durable head is missing")
        try:
            sequence = int(rows[_HEAD_SEQUENCE_KEY])
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError("assurance ledger head sequence is malformed") from exc
        event_hash = rows[_HEAD_HASH_KEY]
        if sequence < 0 or not _is_sha256(event_hash):
            raise LedgerIntegrityError("assurance ledger head is malformed")
        return LedgerHead(sequence, event_hash)

    @staticmethod
    def _tip_from_rows(conn) -> LedgerHead:
        row = conn.execute(
            "SELECT sequence, event_hash FROM assurance_ledger "
            "ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return LedgerHead(0, GENESIS_HASH)
        try:
            sequence = int(row["sequence"])
            event_hash = row["event_hash"]
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError("assurance ledger tip is malformed") from exc
        if sequence <= 0 or not _is_sha256(event_hash):
            raise LedgerIntegrityError("assurance ledger tip is malformed")
        return LedgerHead(sequence, event_hash)

    def _require_current_tip(self, conn) -> LedgerHead:
        durable = self._head_from_meta(conn)
        actual = self._tip_from_rows(conn)
        if durable != actual:
            raise LedgerIntegrityError(
                "assurance ledger head does not match the final encrypted row"
            )
        if actual.sequence:
            row = conn.execute(
                "SELECT * FROM assurance_ledger WHERE sequence = ?",
                (actual.sequence,),
            ).fetchone()
            _event_from_row(row)
        return actual

    def _append_event_conn(
        self,
        conn,
        *,
        kind: AssuranceEventType,
        clean_payload: dict[str, Any],
        scope: str,
        correlation: str,
        identity: str,
        event_time: str,
        timestamp_was_supplied: bool,
    ) -> AssuranceLedgerEvent:
        head = self._require_current_tip(conn)
        existing_row = conn.execute(
            "SELECT * FROM assurance_ledger WHERE event_id = ?",
            (identity,),
        ).fetchone()
        if existing_row is not None:
            existing = _event_from_row(existing_row)
            if (
                existing.event_type is kind
                and existing.correlation_id == correlation
                and existing.scope_ref == scope
                and existing.payload == clean_payload
                and (
                    not timestamp_was_supplied
                    or existing.timestamp == event_time
                )
            ):
                return existing
            raise DuplicateEventConflictError(
                f"assurance event id {identity!r} already names different facts"
            )

        sequence = head.sequence + 1
        digest = _event_hash(
            sequence=sequence,
            event_id=identity,
            schema_version=EVENT_SCHEMA_VERSION,
            event_type=kind,
            timestamp=event_time,
            correlation_id=correlation,
            scope_ref=scope,
            payload=clean_payload,
            prev_hash=head.event_hash,
        )
        event = AssuranceLedgerEvent(
            sequence=sequence,
            event_id=identity,
            schema_version=EVENT_SCHEMA_VERSION,
            event_type=kind,
            timestamp=event_time,
            correlation_id=correlation,
            scope_ref=scope,
            payload=clean_payload,
            prev_hash=head.event_hash,
            event_hash=digest,
        )
        conn.execute(
            "INSERT INTO assurance_ledger "
            "(sequence,event_id,schema_version,event_type,timestamp,"
            "correlation_id,scope_ref,payload,prev_hash,event_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                event.sequence,
                event.event_id,
                event.schema_version,
                event.event_type.value,
                event.timestamp,
                event.correlation_id,
                event.scope_ref,
                _canonical_json(event.payload),
                event.prev_hash,
                event.event_hash,
            ),
        )
        self._apply_projection(conn, event)
        conn.execute(
            "UPDATE daecore_meta SET value = ? WHERE key = ?",
            (str(event.sequence), _HEAD_SEQUENCE_KEY),
        )
        conn.execute(
            "UPDATE daecore_meta SET value = ? WHERE key = ?",
            (event.event_hash, _HEAD_HASH_KEY),
        )
        return event

    def append(
        self,
        event_type: AssuranceEventType | str,
        payload: dict[str, Any],
        *,
        correlation_id: str,
        scope_ref: str = "global",
        event_id: str | None = None,
        timestamp: str | None = None,
    ) -> AssuranceLedgerEvent:
        # Function-scoped so the drill-only package stays off this module's
        # import graph, matching the generation-publication boundaries.
        from daecore.testing.crashpoints import crashpoint

        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        kind = AssuranceEventType(event_type)
        if kind is AssuranceEventType.OBSERVATION_HEARTBEAT:
            raise ValueError(
                "observation heartbeat anchors are ledger-owned; "
                "use record_heartbeat()"
            )
        clean_payload = validate_event_payload(kind, payload)
        scope = validate_scope_ref(scope_ref)
        correlation = validate_opaque_ref(correlation_id, field="correlation_id")
        identity = (
            f"AE-{uuid.uuid4()}"
            if event_id is None
            else validate_opaque_ref(event_id, field="event_id")
        )
        supplied_time = None if timestamp is None else parse_time(timestamp)
        if timestamp is not None and supplied_time is None:
            raise ValueError("assurance event timestamp must include a valid timezone")
        event_time = format_time(supplied_time or utc_now())

        with self._lock:
            conn = self._connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                heartbeat_head = self._verify_heartbeat_journal_conn(conn)
                if (
                    heartbeat_head.sequence
                    and kind
                    in {
                        AssuranceEventType.OBSERVATION_RECORDED,
                        AssuranceEventType.MONITOR_TRANSITION,
                    }
                ):
                    self._anchor_heartbeat_journal_conn(conn)
                event = self._append_event_conn(
                    conn,
                    kind=kind,
                    clean_payload=clean_payload,
                    scope=scope,
                    correlation=correlation,
                    identity=identity,
                    event_time=event_time,
                    timestamp_was_supplied=timestamp is not None,
                )
                # The row, its projection, and both head pointers are written
                # but uncommitted. Dying here must leave the chain exactly as
                # it was, never one event ahead of the head that names it.
                crashpoint('assurance-append-pre-commit')
                conn.commit()
                # Past the commit the event is durable. Dying here must leave
                # a chain whose head, last row, and projection all agree.
                crashpoint('assurance-append-committed')
                return event
            except Exception:
                conn.rollback()
                raise

    def events(self) -> tuple[AssuranceLedgerEvent, ...]:
        with self._lock:
            rows = self._connection().execute(
                "SELECT * FROM assurance_ledger ORDER BY sequence"
            ).fetchall()
        return tuple(_event_from_row(row) for row in rows)

    def recent_events(
        self,
        *,
        limit: int | None = 100,
    ) -> tuple[AssuranceLedgerEvent, ...]:
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
        ):
            raise ValueError("audit event limit must be a positive integer or None")
        with self._lock, read_snapshot(self._connection()) as conn:
            head = self._verify_integrity_conn(conn)
            self._verify_heartbeat_journal_conn(conn, ledger_head=head)
            if limit is None:
                rows = conn.execute(
                    "SELECT * FROM assurance_ledger ORDER BY sequence"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM assurance_ledger ORDER BY sequence DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                rows.reverse()
        return tuple(_event_from_row(row) for row in rows)

    def recent_events_at_boundary(
        self,
        *,
        sequence: int,
        event_hash: str,
        limit: int | None = 100,
    ) -> tuple[AssuranceLedgerEvent, ...]:
        """Read recent rows from the exact already-verified ledger boundary."""
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
        ):
            raise ValueError("audit event limit must be a positive integer or None")
        expected = LedgerHead(sequence, event_hash)
        with self._lock, read_snapshot(self._connection()) as conn:
            if self._require_current_tip(conn) != expected:
                raise LedgerIntegrityError(
                    "assurance ledger advanced beyond the verified report boundary"
                )
            if limit is None:
                rows = conn.execute(
                    "SELECT * FROM assurance_ledger ORDER BY sequence"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM assurance_ledger ORDER BY sequence DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                rows.reverse()
        return tuple(_event_from_row(row) for row in rows)

    def head(self) -> LedgerHead:
        with self._lock:
            return self._head_from_meta(self._connection())

    def _verify_integrity_conn(self, conn) -> LedgerHead:
        durable = self._head_from_meta(conn)
        rows = conn.execute(
            "SELECT * FROM assurance_ledger ORDER BY sequence"
        ).fetchall()
        previous = GENESIS_HASH
        for expected_sequence, row in enumerate(rows, start=1):
            event = _event_from_row(row)
            if event.sequence != expected_sequence:
                raise LedgerIntegrityError(
                    "assurance ledger sequence is truncated or non-contiguous"
                )
            if event.schema_version != EVENT_SCHEMA_VERSION:
                raise LedgerIntegrityError("assurance ledger event schema is unsupported")
            if event.prev_hash != previous:
                raise LedgerIntegrityError("assurance ledger previous hash is invalid")
            previous = event.event_hash
        actual = LedgerHead(len(rows), previous)
        if actual != durable:
            raise LedgerIntegrityError("assurance ledger head is truncated or stale")
        return actual

    def verify_integrity(self) -> LedgerHead:
        with self._lock, read_snapshot(self._connection()) as conn:
            head = self._verify_integrity_conn(conn)
            self._verify_heartbeat_journal_conn(conn, ledger_head=head)
            return head

    @staticmethod
    def _heartbeat_head_from_meta(conn) -> LedgerHead:
        rows = {
            str(row[0]): str(row[1])
            for row in conn.execute(
                "SELECT key, value FROM daecore_meta WHERE key IN (?, ?)",
                (_HEARTBEAT_HEAD_SEQUENCE_KEY, _HEARTBEAT_HEAD_HASH_KEY),
            ).fetchall()
        }
        if set(rows) != {
            _HEARTBEAT_HEAD_SEQUENCE_KEY,
            _HEARTBEAT_HEAD_HASH_KEY,
        }:
            raise LedgerIntegrityError("assurance heartbeat durable head is missing")
        try:
            sequence = int(rows[_HEARTBEAT_HEAD_SEQUENCE_KEY])
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError(
                "assurance heartbeat head sequence is malformed"
            ) from exc
        heartbeat_hash = rows[_HEARTBEAT_HEAD_HASH_KEY]
        if sequence < 0 or not _is_sha256(heartbeat_hash):
            raise LedgerIntegrityError("assurance heartbeat head is malformed")
        return LedgerHead(sequence, heartbeat_hash)

    def _verify_heartbeat_journal_conn(
        self,
        conn,
        *,
        ledger_head: LedgerHead | None = None,
    ) -> LedgerHead:
        durable = self._heartbeat_head_from_meta(conn)
        rows = conn.execute(
            "SELECT * FROM assurance_heartbeat_journal ORDER BY sequence"
        ).fetchall()
        if len(rows) > MAX_HEARTBEAT_JOURNAL_ROWS:
            raise LedgerIntegrityError("assurance heartbeat journal exceeds its bound")
        main_head = ledger_head or self._head_from_meta(conn)
        previous = GENESIS_HASH
        for expected_sequence, row in enumerate(rows, start=1):
            try:
                sequence = int(row["sequence"])
                payload = json.loads(row["payload"])
                clean_payload = validate_event_payload(
                    AssuranceEventType.OBSERVATION_RECORDED,
                    payload,
                )
                scope_ref = validate_scope_ref(str(row["scope_ref"]))
                evaluated_at = str(row["evaluated_at"])
                evaluated = parse_time(evaluated_at)
                provider_id = validate_opaque_ref(
                    str(row["provider_id"]),
                    field="provider_id",
                )
                health_id = validate_opaque_ref(
                    str(row["health_id"]),
                    field="health_id",
                )
                base_sequence = int(row["base_ledger_sequence"])
                prev_hash = row["prev_hash"]
                heartbeat_hash = row["heartbeat_hash"]
                if (
                    evaluated is None
                    or format_time(evaluated) != evaluated_at
                    or not _is_sha256(prev_hash)
                    or not _is_sha256(heartbeat_hash)
                ):
                    raise ValueError("invalid heartbeat envelope")
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise LedgerIntegrityError(
                    "assurance heartbeat row is malformed"
                ) from exc
            if sequence != expected_sequence:
                raise LedgerIntegrityError(
                    "assurance heartbeat sequence is truncated or non-contiguous"
                )
            if (
                health_id != clean_payload["health_id"]
                or provider_id != clean_payload["provider_id"]
                or base_sequence < 0
                or base_sequence > main_head.sequence
                or prev_hash != previous
            ):
                raise LedgerIntegrityError(
                    "assurance heartbeat lineage is invalid"
                )
            expected_hash = _heartbeat_hash(
                sequence=sequence,
                health_id=health_id,
                scope_ref=scope_ref,
                provider_id=provider_id,
                evaluated_at=evaluated_at,
                base_ledger_sequence=base_sequence,
                payload=clean_payload,
                prev_hash=previous,
            )
            if heartbeat_hash != expected_hash:
                raise LedgerIntegrityError("assurance heartbeat hash is invalid")
            previous = expected_hash
        actual = LedgerHead(len(rows), previous)
        if actual != durable:
            raise LedgerIntegrityError("assurance heartbeat head is truncated or stale")
        return actual

    def verify_hot_integrity(self) -> LedgerHead:
        """Verify constant-cost ledger state used by routine monitoring."""
        with self._lock, read_snapshot(self._connection()) as conn:
            head = self._require_current_tip(conn)
            self._verify_heartbeat_journal_conn(conn, ledger_head=head)
            return head

    def checkpoint_status(self) -> CheckpointStatus:
        """Read recovery counts and latest evidence without decoding all history.

        Routine status verifies the current chain tip and the two selected
        events. Full chain and projection verification remain separate checks.
        Counts use the event-type index; only the latest rows are hydrated.
        """
        with self._lock, read_snapshot(self._connection()) as conn:
            head = self._require_current_tip(conn)
            self._verify_heartbeat_journal_conn(conn, ledger_head=head)
            if self.recovery_policy() is None:
                return CheckpointStatus(False)
            counts, latest = [], []
            for kind in (AssuranceEventType.CHECKPOINT_VERIFIED, AssuranceEventType.CHECKPOINT_FAILED):
                counts.append(int(conn.execute(
                    'SELECT COUNT(*) FROM assurance_ledger WHERE event_type=?', (kind.value,),
                ).fetchone()[0]))
                row = conn.execute(
                    'SELECT * FROM assurance_ledger WHERE event_type=? ORDER BY sequence DESC LIMIT 1',
                    (kind.value,),
                ).fetchone()
                latest.append(None if row is None else _event_from_row(row))
            return CheckpointStatus(True, *counts, *latest)

    def heartbeat_journal_size(self) -> int:
        with self._lock:
            row = self._connection().execute(
                "SELECT COUNT(*) FROM assurance_heartbeat_journal"
            ).fetchone()
        return int(row[0])

    def _anchor_heartbeat_journal_conn(
        self,
        conn,
    ) -> AssuranceLedgerEvent | None:
        rows = conn.execute(
            "SELECT * FROM assurance_heartbeat_journal ORDER BY sequence"
        ).fetchall()
        if not rows:
            return None
        latest: dict[tuple[str, str], Any] = {}
        for row in rows:
            latest[(str(row["health_id"]), str(row["scope_ref"]))] = row
        observations = []
        for identity in sorted(latest):
            row = latest[identity]
            observations.append(
                {
                    "scope_ref": str(row["scope_ref"]),
                    "evaluated_at": str(row["evaluated_at"]),
                    "observation": json.loads(row["payload"]),
                }
            )
        root = str(rows[-1]["heartbeat_hash"])
        event_time = str(rows[-1]["evaluated_at"])
        payload = validate_event_payload(
            AssuranceEventType.OBSERVATION_HEARTBEAT,
            {
                "heartbeat_root": root,
                "evaluation_count": len(rows),
                "window_started_at": str(rows[0]["evaluated_at"]),
                "window_ended_at": event_time,
                "observations": observations,
            },
        )
        identity = f"AH-{root[:40]}"
        event = self._append_event_conn(
            conn,
            kind=AssuranceEventType.OBSERVATION_HEARTBEAT,
            clean_payload=payload,
            scope="global",
            correlation=identity,
            identity=identity,
            event_time=event_time,
            timestamp_was_supplied=True,
        )
        conn.execute("DELETE FROM assurance_heartbeat_journal")
        conn.execute(
            "UPDATE daecore_meta SET value='0' WHERE key=?",
            (_HEARTBEAT_HEAD_SEQUENCE_KEY,),
        )
        conn.execute(
            "UPDATE daecore_meta SET value=? WHERE key=?",
            (GENESIS_HASH, _HEARTBEAT_HEAD_HASH_KEY),
        )
        return event

    def record_heartbeat(
        self,
        payload: dict[str, Any],
        *,
        scope_ref: str = "global",
        timestamp: str | None = None,
    ) -> HeartbeatReceipt:
        """Append one unchanged evaluation to the bounded rolling journal."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        clean_payload = validate_event_payload(
            AssuranceEventType.OBSERVATION_RECORDED,
            payload,
        )
        scope = validate_scope_ref(scope_ref)
        supplied_time = None if timestamp is None else parse_time(timestamp)
        if timestamp is not None and supplied_time is None:
            raise ValueError("assurance heartbeat timestamp must include a valid timezone")
        evaluated_at = format_time(supplied_time or utc_now())

        with self._lock:
            conn = self._connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                ledger_head = self._require_current_tip(conn)
                heartbeat_head = self._verify_heartbeat_journal_conn(
                    conn,
                    ledger_head=ledger_head,
                )
                current_row = conn.execute(
                    "SELECT payload FROM assurance_monitor_state "
                    "WHERE health_id=? AND scope_ref=?",
                    (clean_payload["health_id"], scope),
                ).fetchone()
                if current_row is None:
                    raise ValueError(
                        "assurance heartbeat requires a current observation"
                    )
                try:
                    current_payload = validate_event_payload(
                        AssuranceEventType.OBSERVATION_RECORDED,
                        json.loads(current_row["payload"]),
                    )
                except (TypeError, ValueError) as exc:
                    raise LedgerIntegrityError(
                        "assurance heartbeat projection is malformed"
                    ) from exc
                if observation_facts(current_payload) != observation_facts(
                    clean_payload
                ):
                    raise ValueError(
                        "assurance heartbeat may only repeat an unchanged observation"
                    )
                if heartbeat_head.sequence:
                    previous_row = conn.execute(
                        "SELECT evaluated_at FROM assurance_heartbeat_journal "
                        "WHERE sequence=?",
                        (heartbeat_head.sequence,),
                    ).fetchone()
                    previous_time = parse_time(str(previous_row[0]))
                    current_time = parse_time(evaluated_at)
                    if previous_time is None or current_time is None or current_time < previous_time:
                        raise LedgerIntegrityError(
                            "assurance heartbeat time moved backwards"
                        )
                sequence = heartbeat_head.sequence + 1
                digest = _heartbeat_hash(
                    sequence=sequence,
                    health_id=str(clean_payload["health_id"]),
                    scope_ref=scope,
                    provider_id=str(clean_payload["provider_id"]),
                    evaluated_at=evaluated_at,
                    base_ledger_sequence=ledger_head.sequence,
                    payload=clean_payload,
                    prev_hash=heartbeat_head.event_hash,
                )
                conn.execute(
                    "INSERT INTO assurance_heartbeat_journal "
                    "(sequence,health_id,scope_ref,provider_id,evaluated_at,"
                    "base_ledger_sequence,payload,prev_hash,heartbeat_hash) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        sequence,
                        clean_payload["health_id"],
                        scope,
                        clean_payload["provider_id"],
                        evaluated_at,
                        ledger_head.sequence,
                        _canonical_json(clean_payload),
                        heartbeat_head.event_hash,
                        digest,
                    ),
                )
                self._project_observation_payload(
                    conn,
                    payload=clean_payload,
                    scope_ref=scope,
                    evaluated_at=evaluated_at,
                    source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
                    last_event_sequence=ledger_head.sequence,
                )
                conn.execute(
                    "UPDATE daecore_meta SET value=? WHERE key=?",
                    (str(sequence), _HEARTBEAT_HEAD_SEQUENCE_KEY),
                )
                conn.execute(
                    "UPDATE daecore_meta SET value=? WHERE key=?",
                    (digest, _HEARTBEAT_HEAD_HASH_KEY),
                )
                first_row = conn.execute(
                    "SELECT evaluated_at FROM assurance_heartbeat_journal "
                    "ORDER BY sequence LIMIT 1"
                ).fetchone()
                started_at = parse_time(str(first_row[0]))
                ended_at = parse_time(evaluated_at)
                if started_at is None or ended_at is None:
                    raise LedgerIntegrityError(
                        "assurance heartbeat window is malformed"
                    )
                anchor = None
                if (
                    sequence >= MAX_HEARTBEAT_JOURNAL_ROWS
                    or ended_at - started_at >= HEARTBEAT_ANCHOR_INTERVAL
                ):
                    anchor = self._anchor_heartbeat_journal_conn(conn)
                conn.commit()
                return HeartbeatReceipt(digest, anchor)
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def _project_observation_payload(
        conn,
        *,
        payload: dict[str, Any],
        scope_ref: str,
        evaluated_at: str,
        source_event_type: str,
        last_event_sequence: int,
    ) -> None:
        payload_json = _canonical_json(payload)
        conn.execute(
            "INSERT INTO assurance_monitor_state "
            "(health_id,scope_ref,provider_id,verdict,evidence_digest,"
            "observed_at,evaluated_at,source_event_type,last_event_sequence,payload) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(health_id,scope_ref) DO UPDATE SET "
            "provider_id=excluded.provider_id, verdict=excluded.verdict, "
            "evidence_digest=excluded.evidence_digest, "
            "observed_at=excluded.observed_at, "
            "evaluated_at=excluded.evaluated_at, "
            "source_event_type=excluded.source_event_type, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                payload["health_id"],
                scope_ref,
                payload["provider_id"],
                payload["verdict"],
                payload["evidence_digest"],
                payload.get("observed_at", evaluated_at),
                evaluated_at,
                source_event_type,
                last_event_sequence,
                payload_json,
            ),
        )

    @classmethod
    def _project_observation(cls, conn, event: AssuranceLedgerEvent) -> None:
        if event.event_type is AssuranceEventType.OBSERVATION_HEARTBEAT:
            for item in event.payload["observations"]:
                cls._project_observation_payload(
                    conn,
                    payload=item["observation"],
                    scope_ref=item["scope_ref"],
                    evaluated_at=item["evaluated_at"],
                    source_event_type=event.event_type.value,
                    last_event_sequence=event.sequence,
                )
            return
        cls._project_observation_payload(
            conn,
            payload=event.payload,
            scope_ref=event.scope_ref,
            evaluated_at=event.timestamp,
            source_event_type=event.event_type.value,
            last_event_sequence=event.sequence,
        )

    @staticmethod
    def _project_schedule(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT triggered_at FROM assurance_schedule_state "
            "WHERE health_id=? AND scope_ref=?",
            (payload["health_id"], event.scope_ref),
        ).fetchone()
        triggered_at = (
            event.timestamp
            if event.event_type is AssuranceEventType.MONITOR_TRIGGERED or existing is None
            else str(existing["triggered_at"])
        )
        conn.execute(
            "INSERT INTO assurance_schedule_state "
            "(health_id,scope_ref,provider_id,state,trigger_name,triggered_at,updated_at,"
            "last_event_sequence,payload) VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(health_id,scope_ref) DO UPDATE SET "
            "provider_id=excluded.provider_id, state=excluded.state, "
            "trigger_name=excluded.trigger_name, triggered_at=excluded.triggered_at, "
            "updated_at=excluded.updated_at, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                payload["health_id"],
                event.scope_ref,
                payload["provider_id"],
                payload["state"],
                payload["trigger_name"],
                triggered_at,
                event.timestamp,
                event.sequence,
                _canonical_json(payload),
            ),
        )

    @staticmethod
    def _project_finding(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT opened_at, occurrence_id FROM assurance_findings "
            "WHERE issue_key=? AND scope_ref=? AND occurrence_id=?",
            (payload["issue_key"], event.scope_ref, payload["occurrence_id"]),
        ).fetchone()
        opened_at = event.timestamp if existing is None else str(existing["opened_at"])
        resolved_at = (
            event.timestamp
            if event.event_type is AssuranceEventType.FINDING_RESOLVED
            else None
        )
        conn.execute(
            "INSERT INTO assurance_findings "
            "(issue_key,scope_ref,occurrence_id,health_id,state,opened_at,updated_at,"
            "resolved_at,evidence_digest,last_event_sequence,payload) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(issue_key,scope_ref,occurrence_id) DO UPDATE SET "
            "health_id=excluded.health_id, "
            "state=excluded.state, updated_at=excluded.updated_at, "
            "resolved_at=excluded.resolved_at, evidence_digest=excluded.evidence_digest, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                payload["issue_key"],
                event.scope_ref,
                payload["occurrence_id"],
                payload["health_id"],
                payload["state"],
                opened_at,
                event.timestamp,
                resolved_at,
                payload.get("evidence_digest"),
                event.sequence,
                _canonical_json(payload),
            ),
        )

    @staticmethod
    def _project_repair(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT scope_ref,recipe_id,issue_key,occurrence_id,precondition_digest "
            "FROM assurance_repairs WHERE work_id=?",
            (payload["work_id"],),
        ).fetchone()
        if existing is None:
            if event.event_type is not AssuranceEventType.REPAIR_ADMITTED:
                raise LedgerIntegrityError("repair history must begin with admission")
            precondition_digest = payload["evidence_digest"]
        else:
            immutable = (
                ("scope_ref", event.scope_ref),
                ("recipe_id", payload["recipe_id"]),
                ("issue_key", payload["issue_key"]),
                ("occurrence_id", payload["occurrence_id"]),
            )
            if any(str(existing[field]) != value for field, value in immutable):
                raise LedgerIntegrityError("repair event changes immutable work identity")
            precondition_digest = str(existing["precondition_digest"])
            if (
                event.event_type is AssuranceEventType.REPAIR_ADMITTED
                and payload["evidence_digest"] != precondition_digest
            ):
                raise LedgerIntegrityError("repair admission changes its precondition")
        conn.execute(
            "INSERT INTO assurance_repairs "
            "(work_id,scope_ref,recipe_id,issue_key,occurrence_id,precondition_digest,state,"
            "attempt,last_step,updated_at,last_event_sequence,payload) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(work_id) DO UPDATE SET state=excluded.state, "
            "attempt=excluded.attempt, last_step=excluded.last_step, "
            "updated_at=excluded.updated_at, last_event_sequence=excluded.last_event_sequence, "
            "payload=excluded.payload",
            (
                payload["work_id"],
                event.scope_ref,
                payload["recipe_id"],
                payload["issue_key"],
                payload["occurrence_id"],
                precondition_digest,
                payload["state"],
                int(payload.get("attempt", 0)),
                payload.get("step"),
                event.timestamp,
                event.sequence,
                _canonical_json(payload),
            ),
        )

    @staticmethod
    def _project_deep(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT started_at FROM assurance_scans WHERE scan_id=?",
            (payload["scan_id"],),
        ).fetchone()
        started_at = event.timestamp if existing is None else str(existing["started_at"])
        ended_at = (
            None
            if event.event_type is AssuranceEventType.DEEP_STARTED
            else event.timestamp
        )
        conn.execute(
            "INSERT INTO assurance_scans "
            "(scan_id,scope_ref,completeness,started_at,ended_at,last_event_sequence,payload) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(scan_id) DO UPDATE SET "
            "completeness=excluded.completeness, ended_at=excluded.ended_at, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                payload["scan_id"],
                event.scope_ref,
                payload["completeness"],
                started_at,
                ended_at,
                event.sequence,
                _canonical_json(payload),
            ),
        )

    @staticmethod
    def _project_checkpoint(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT created_at FROM assurance_recovery_state WHERE checkpoint_id=?",
            (payload["checkpoint_id"],),
        ).fetchone()
        created_at = event.timestamp if existing is None else str(existing["created_at"])
        verified_at = (
            event.timestamp
            if event.event_type is AssuranceEventType.CHECKPOINT_VERIFIED
            else None
        )
        conn.execute(
            "INSERT INTO assurance_recovery_state "
            "(checkpoint_id,scope_ref,state,created_at,verified_at,manifest_digest,"
            "last_event_sequence,payload) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(checkpoint_id) DO UPDATE SET state=excluded.state, "
            "verified_at=excluded.verified_at, manifest_digest=excluded.manifest_digest, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                payload["checkpoint_id"],
                event.scope_ref,
                payload["state"],
                created_at,
                verified_at,
                payload.get("manifest_digest"),
                event.sequence,
                _canonical_json(payload),
            ),
        )

    @staticmethod
    def _project_recovery_policy(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT latched_at FROM assurance_recovery_policy WHERE singleton=1"
        ).fetchone()
        latched_at = event.timestamp if existing is None else str(existing["latched_at"])
        conn.execute(
            "INSERT INTO assurance_recovery_policy "
            "(singleton,state,latched_at,last_event_sequence,payload) "
            "VALUES (1,?,?,?,?) ON CONFLICT(singleton) DO UPDATE SET "
            "state=excluded.state, last_event_sequence=excluded.last_event_sequence, "
            "payload=excluded.payload",
            (
                payload["state"],
                latched_at,
                event.sequence,
                _canonical_json(payload),
            ),
        )
    @staticmethod
    def _project_breach(conn, event: AssuranceLedgerEvent) -> None:
        payload = event.payload
        existing = conn.execute(
            "SELECT opened_at FROM assurance_breach_state WHERE scope_ref=?",
            (event.scope_ref,),
        ).fetchone()
        opened_at = event.timestamp if existing is None else str(existing["opened_at"])
        conn.execute(
            "INSERT INTO assurance_breach_state "
            "(scope_ref,issue_key,state,opened_at,updated_at,"
            "last_event_sequence,payload) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(scope_ref) DO UPDATE SET issue_key=excluded.issue_key, "
            "state=excluded.state, updated_at=excluded.updated_at, "
            "last_event_sequence=excluded.last_event_sequence, payload=excluded.payload",
            (
                event.scope_ref,
                payload["issue_key"],
                payload["state"],
                opened_at,
                event.timestamp,
                event.sequence,
                _canonical_json(payload),
            ),
        )

    def _apply_projection(self, conn, event: AssuranceLedgerEvent) -> None:
        family = event_family(event.event_type)
        if family is AssuranceEventFamily.OBSERVATION:
            self._project_observation(conn, event)
        elif family is AssuranceEventFamily.SCHEDULE:
            self._project_schedule(conn, event)
        elif family is AssuranceEventFamily.FINDING:
            self._project_finding(conn, event)
        elif family is AssuranceEventFamily.REPAIR:
            self._project_repair(conn, event)
        elif family is AssuranceEventFamily.DEEP:
            self._project_deep(conn, event)
        elif family is AssuranceEventFamily.CHECKPOINT:
            self._project_checkpoint(conn, event)
        elif family is AssuranceEventFamily.RECOVERY_POLICY:
            self._project_recovery_policy(conn, event)
        elif family is AssuranceEventFamily.BREACH:
            self._project_breach(conn, event)
        elif family not in {
            AssuranceEventFamily.DECISION,
            AssuranceEventFamily.MIGRATION,
        }:
            raise ValueError(f"assurance event family lacks a projection: {family.value}")

    def _projection_rows(self, conn, table: str) -> list[dict[str, Any]]:
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
        return [_row_dict(row) for row in rows]

    def _projection_digest_conn(self, conn) -> str:
        payload = {
            table: self._projection_rows(conn, table)
            for table in self._PROJECTION_TABLES
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def _replay_heartbeat_journal_conn(self, conn) -> None:
        for row in conn.execute(
            "SELECT * FROM assurance_heartbeat_journal ORDER BY sequence"
        ).fetchall():
            self._project_observation_payload(
                conn,
                payload=json.loads(row["payload"]),
                scope_ref=str(row["scope_ref"]),
                evaluated_at=str(row["evaluated_at"]),
                source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
                last_event_sequence=int(row["base_ledger_sequence"]),
            )

    def projection_digest(self) -> str:
        with self._lock, read_snapshot(self._connection()) as conn:
            return self._projection_digest_conn(conn)

    def rebuild_projections(self) -> str:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        with self._lock:
            conn = self._connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                head = self._verify_integrity_conn(conn)
                self._verify_heartbeat_journal_conn(conn, ledger_head=head)
                events = tuple(
                    _event_from_row(row)
                    for row in conn.execute(
                        "SELECT * FROM assurance_ledger ORDER BY sequence"
                    ).fetchall()
                )
                for table in self._PROJECTION_TABLES:
                    conn.execute(f"DELETE FROM {table}")
                for event in events:
                    self._apply_projection(conn, event)
                self._replay_heartbeat_journal_conn(conn)
                digest = self._projection_digest_conn(conn)
                conn.commit()
                return digest
            except Exception:
                conn.rollback()
                raise

    def verify_projection_consistency(self) -> str:
        """Compare live projections with an in-memory replay."""
        _head, digest, _events = self.verify_projection_consistency_boundary()
        return digest

    def verify_projection_consistency_boundary(
        self,
    ) -> tuple[LedgerHead, str, tuple[AssuranceLedgerEvent, ...]]:
        """Return one chain-verified projection boundary and its event rows.

        The source connection may be the strict recovery/read-only opener used
        by reports and standard Doctor. Replaying through a savepoint on that
        connection still requires database write permission, even though the
        savepoint is rolled back. Copy only the projection schemas and
        heartbeat rows into an in-memory SQLite database so this proof cannot
        mutate the encrypted authority or its WAL.
        """
        with self._lock:
            with read_snapshot(self._connection()) as conn:
                head = self._verify_integrity_conn(conn)
                self._verify_heartbeat_journal_conn(conn, ledger_head=head)
                current = self._projection_digest_conn(conn)
                events = tuple(
                    _event_from_row(row)
                    for row in conn.execute(
                        "SELECT * FROM assurance_ledger ORDER BY sequence"
                    ).fetchall()
                )
                heartbeat_rows = tuple(
                    conn.execute(
                        "SELECT * FROM assurance_heartbeat_journal ORDER BY sequence"
                    ).fetchall()
                )
            expected = self._replayed_projection_digest(events, heartbeat_rows)
        if current != expected:
            raise LedgerIntegrityError(
                "assurance projection does not match verified ledger replay"
            )
        return head, current, events

    def _replayed_projection_digest(self, events, heartbeat_rows) -> str:
        import sqlite3

        from daecore.storage.encrypted_meta_schema import ASSURANCE_DDL

        replay = sqlite3.connect(":memory:")
        replay.row_factory = sqlite3.Row
        try:
            for ddl in ASSURANCE_DDL:
                replay.execute(ddl)
            if heartbeat_rows:
                columns = tuple(heartbeat_rows[0].keys())
                names = ",".join(f'"{name}"' for name in columns)
                placeholders = ",".join("?" for _name in columns)
                replay.executemany(
                    f"INSERT INTO assurance_heartbeat_journal ({names}) "
                    f"VALUES ({placeholders})",
                    tuple(
                        tuple(row[name] for name in columns)
                        for row in heartbeat_rows
                    ),
                )
            for event in events:
                self._apply_projection(replay, event)
            self._replay_heartbeat_journal_conn(replay)
            return self._projection_digest_conn(replay)
        finally:
            replay.close()

    def _read_projection(self, table: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._projection_rows(self._connection(), table))

    def projection_snapshot_at_boundary(
        self,
        *,
        sequence: int,
        event_hash: str,
        tables: tuple[str, ...],
    ) -> dict[str, tuple[dict[str, Any], ...]]:
        """Read projection tables from one exact consistency-proof boundary."""
        if not tables or any(table not in self._PROJECTION_TABLES for table in tables):
            raise ValueError("projection snapshot names an unsupported table")
        expected = LedgerHead(sequence, event_hash)
        with self._lock, read_snapshot(self._connection()) as conn:
            if self._require_current_tip(conn) != expected:
                raise LedgerIntegrityError(
                    "assurance projections exceed the verified report boundary"
                )
            snapshot = {
                table: tuple(self._projection_rows(conn, table))
                for table in tables
            }
        return snapshot

    @staticmethod
    def _expected_monitor_projection(conn, row: dict[str, Any]) -> dict[str, Any]:
        health_id = str(row["health_id"])
        scope_ref = str(row["scope_ref"])
        source = str(row["source_event_type"])
        sequence = int(row["last_event_sequence"])
        payload: dict[str, Any]
        evaluated_at: str
        if source == AssuranceEventType.OBSERVATION_RECORDED.value:
            source_row = conn.execute(
                "SELECT * FROM assurance_ledger WHERE sequence=?",
                (sequence,),
            ).fetchone()
            if source_row is None:
                raise LedgerIntegrityError("assurance observation source is missing")
            event = _event_from_row(source_row)
            if (
                event.event_type is not AssuranceEventType.OBSERVATION_RECORDED
                or event.scope_ref != scope_ref
            ):
                raise LedgerIntegrityError("assurance observation source is invalid")
            payload = event.payload
            evaluated_at = event.timestamp
        elif source == AssuranceEventType.OBSERVATION_HEARTBEAT.value:
            heartbeat = conn.execute(
                "SELECT * FROM assurance_heartbeat_journal "
                "WHERE health_id=? AND scope_ref=? ORDER BY sequence DESC LIMIT 1",
                (health_id, scope_ref),
            ).fetchone()
            if heartbeat is not None and int(heartbeat["base_ledger_sequence"]) == sequence:
                raw = json.loads(heartbeat["payload"])
                payload = validate_event_payload(
                    AssuranceEventType.OBSERVATION_RECORDED,
                    raw,
                )
                evaluated_at = str(heartbeat["evaluated_at"])
            else:
                source_row = conn.execute(
                    "SELECT * FROM assurance_ledger WHERE sequence=?",
                    (sequence,),
                ).fetchone()
                if source_row is None:
                    raise LedgerIntegrityError("assurance heartbeat source is missing")
                event = _event_from_row(source_row)
                if event.event_type is not AssuranceEventType.OBSERVATION_HEARTBEAT:
                    raise LedgerIntegrityError("assurance heartbeat source is invalid")
                matches = [
                    item
                    for item in event.payload["observations"]
                    if item["scope_ref"] == scope_ref
                    and item["observation"]["health_id"] == health_id
                ]
                if len(matches) != 1:
                    raise LedgerIntegrityError(
                        "assurance heartbeat observation identity is invalid"
                    )
                payload = matches[0]["observation"]
                evaluated_at = matches[0]["evaluated_at"]
        else:
            raise LedgerIntegrityError("assurance observation source type is invalid")
        return {
            "health_id": payload["health_id"],
            "scope_ref": scope_ref,
            "provider_id": payload["provider_id"],
            "verdict": payload["verdict"],
            "evidence_digest": payload["evidence_digest"],
            "observed_at": payload.get("observed_at", evaluated_at),
            "evaluated_at": evaluated_at,
            "source_event_type": source,
            "last_event_sequence": sequence,
            "payload": _canonical_json(payload),
        }

    @contextmanager
    def standard_projection_snapshot(self):
        """Pin bounded Doctor rows and their sources across collection and verification."""
        with self._lock, read_snapshot(self._connection()):
            yield

    def verify_standard_projection_links(
        self,
        *,
        snapshots: tuple[Any, ...],
        findings: tuple[dict[str, Any], ...],
    ) -> None:
        """Verify the bounded projection rows Standard Doctor actually renders."""
        with self._lock, read_snapshot(self._connection()) as conn:
            head = self._require_current_tip(conn)
            self._verify_heartbeat_journal_conn(conn, ledger_head=head)
            for snapshot in snapshots:
                if int(snapshot.event_sequence) <= 0:
                    continue
                row_obj = conn.execute(
                    "SELECT * FROM assurance_monitor_state "
                    "WHERE health_id=? AND scope_ref=?",
                    (snapshot.health_id, snapshot.scope_ref),
                ).fetchone()
                if row_obj is None:
                    raise LedgerIntegrityError("assurance observation projection is missing")
                row = _row_dict(row_obj)
                expected = self._expected_monitor_projection(conn, row)
                if any(row[key] != value for key, value in expected.items()):
                    raise LedgerIntegrityError(
                        "assurance observation projection is not linked to its source"
                    )
                if (
                    int(row["last_event_sequence"]) != snapshot.event_sequence
                    or str(row["provider_id"]) != snapshot.provider_id
                    or str(row["verdict"]) != snapshot.verdict.value
                    or str(row["evidence_digest"]) != snapshot.evidence_digest
                    or str(row["observed_at"]) != format_time(snapshot.observed_at)
                    or str(row["evaluated_at"]) != format_time(snapshot.evaluated_at)
                ):
                    raise LedgerIntegrityError(
                        "assurance observation changed during Standard Doctor"
                    )
            for row in findings:
                source_row = conn.execute(
                    "SELECT * FROM assurance_ledger WHERE sequence=?",
                    (int(row["last_event_sequence"]),),
                ).fetchone()
                if source_row is None:
                    raise LedgerIntegrityError("assurance finding source is missing")
                event = _event_from_row(source_row)
                if event.event_type not in {
                    AssuranceEventType.FINDING_OPENED,
                    AssuranceEventType.FINDING_CHANGED,
                }:
                    raise LedgerIntegrityError("assurance finding source is invalid")
                payload = event.payload
                expected = {
                    "issue_key": payload["issue_key"],
                    "scope_ref": event.scope_ref,
                    "occurrence_id": payload["occurrence_id"],
                    "health_id": payload["health_id"],
                    "state": payload["state"],
                    "updated_at": event.timestamp,
                    "evidence_digest": payload.get("evidence_digest"),
                    "last_event_sequence": event.sequence,
                    "payload": _canonical_json(payload),
                }
                if any(row[key] != value for key, value in expected.items()):
                    raise LedgerIntegrityError(
                        "assurance finding projection is not linked to its source"
                    )

    def _read_one(self, query: str, parameters: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection().execute(query, parameters).fetchone()
        return None if row is None else _row_dict(row)

    def monitor_state(
        self,
        health_id: str,
        scope_ref: str = "global",
    ) -> dict[str, Any] | None:
        validate_opaque_ref(health_id, field="health_id")
        validate_scope_ref(scope_ref)
        return self._read_one(
            "SELECT * FROM assurance_monitor_state WHERE health_id=? AND scope_ref=?",
            (health_id, scope_ref),
        )

    def schedule_state(
        self,
        health_id: str,
        scope_ref: str = "global",
    ) -> dict[str, Any] | None:
        validate_opaque_ref(health_id, field="health_id")
        validate_scope_ref(scope_ref)
        return self._read_one(
            "SELECT * FROM assurance_schedule_state WHERE health_id=? AND scope_ref=?",
            (health_id, scope_ref),
        )

    def active_finding(
        self,
        issue_key: str,
        scope_ref: str = "global",
    ) -> dict[str, Any] | None:
        validate_opaque_ref(issue_key, field="issue_key")
        validate_scope_ref(scope_ref)
        with self._lock:
            rows = self._connection().execute(
                "SELECT * FROM assurance_findings "
                "WHERE issue_key=? AND scope_ref=? AND state<>'resolved' "
                "ORDER BY last_event_sequence DESC LIMIT 2",
                (issue_key, scope_ref),
            ).fetchall()
        if len(rows) > 1:
            raise LedgerIntegrityError("assurance issue has multiple active occurrences")
        return None if not rows else _row_dict(rows[0])

    def active_findings(self, *, limit: int = 256) -> tuple[dict[str, Any], ...]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("active finding limit must be a positive integer")
        with self._lock:
            rows = self._connection().execute(
                "SELECT * FROM assurance_findings WHERE state<>'resolved' "
                "ORDER BY last_event_sequence, issue_key, scope_ref LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(_row_dict(row) for row in rows)

    def finding(
        self,
        issue_key: str,
        occurrence_id: str,
        scope_ref: str = "global",
    ) -> dict[str, Any] | None:
        validate_opaque_ref(issue_key, field="issue_key")
        validate_opaque_ref(occurrence_id, field="occurrence_id")
        validate_scope_ref(scope_ref)
        return self._read_one(
            "SELECT * FROM assurance_findings "
            "WHERE issue_key=? AND scope_ref=? AND occurrence_id=?",
            (issue_key, scope_ref, occurrence_id),
        )

    def repair(self, work_id: str) -> dict[str, Any] | None:
        validate_opaque_ref(work_id, field="work_id")
        return self._read_one(
            "SELECT * FROM assurance_repairs WHERE work_id=?",
            (work_id,),
        )

    def repairs_for_occurrence(
        self,
        occurrence_id: str,
        scope_ref: str = "global",
    ) -> tuple[dict[str, Any], ...]:
        validate_opaque_ref(occurrence_id, field="occurrence_id")
        validate_scope_ref(scope_ref)
        with self._lock:
            rows = self._connection().execute(
                "SELECT * FROM assurance_repairs "
                "WHERE occurrence_id=? AND scope_ref=? ORDER BY work_id",
                (occurrence_id, scope_ref),
            ).fetchall()
        return tuple(_row_dict(row) for row in rows)

    def active_repairs(self, *, limit: int = 256) -> tuple[dict[str, Any], ...]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("active repair limit must be a positive integer")
        terminal = ("verified", "blocked", "failed")
        with self._lock:
            rows = self._connection().execute(
                "SELECT * FROM assurance_repairs WHERE state NOT IN (?, ?, ?) "
                "ORDER BY last_event_sequence, work_id LIMIT ?",
                (*terminal, limit),
            ).fetchall()
        return tuple(_row_dict(row) for row in rows)

    def has_active_breach(self, scope_ref: str = "global") -> bool:
        validate_scope_ref(scope_ref)
        with self._lock:
            row = self._connection().execute(
                "SELECT 1 FROM assurance_breach_state "
                "WHERE scope_ref IN ('global', ?) LIMIT 1",
                (scope_ref,),
            ).fetchone()
        return row is not None

    def active_breach(self, scope_ref: str = "global") -> dict[str, Any] | None:
        validate_scope_ref(scope_ref)
        return self._read_one(
            "SELECT * FROM assurance_breach_state "
            "WHERE scope_ref IN ('global', ?) "
            "ORDER BY CASE WHEN scope_ref=? THEN 0 ELSE 1 END LIMIT 1",
            (scope_ref, scope_ref),
        )

    def monitor_states(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_monitor_state")

    def schedule_states(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_schedule_state")

    def findings(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_findings")

    def repairs(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_repairs")

    def breach_states(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_breach_state")

    def scans(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_scans")

    def recovery_states(self) -> tuple[dict[str, Any], ...]:
        return self._read_projection("assurance_recovery_state")

    def recovery_policy(self) -> dict[str, Any] | None:
        rows = self._read_projection("assurance_recovery_policy")
        if len(rows) > 1:
            raise LedgerIntegrityError("recovery applicability projection is not singular")
        return rows[0] if rows else None

__all__ = [
    "AssuranceLedger",
    "DuplicateEventConflictError",
    "GENESIS_HASH",
    "HEARTBEAT_ANCHOR_INTERVAL",
    "HeartbeatReceipt",
    "LedgerHead",
    "LedgerIntegrityError",
    "MAX_HEARTBEAT_JOURNAL_ROWS",
]
