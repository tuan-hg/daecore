"""Transactional assurance ledger over event, journal and projection owners."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from daecore.assurance import events as event_schema
from daecore.assurance.events import (
    AssuranceEventType,
    AssuranceLedgerEvent,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import read_snapshot
from daecore.time_utils import format_time, parse_time, utc_now

from . import _chain, _checkpoints, _heartbeats, _projections
from ._records import (
    GENESIS_HASH,
    HEARTBEAT_ANCHOR_INTERVAL,
    MAX_HEARTBEAT_JOURNAL_ROWS,
    CheckpointStatus,
    DuplicateEventConflictError,
    HeartbeatReceipt,
    LedgerHead,
    LedgerIntegrityError,
    event_from_row,
    row_dict,
)


class AssuranceLedger:
    """One logical sequence over the encrypted global metadata store."""

    def __init__(
        self,
        connection_factory: Callable[[], Any],
        lock: threading.RLock | None = None,
    ) -> None:
        self._connection_factory = connection_factory
        self._lock = lock or threading.RLock()
        self._proved: _chain.ProvedRows | None = None

    def _connection(self):
        conn = self._connection_factory()
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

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
        if kind in {AssuranceEventType.OBSERVATION_HEARTBEAT, AssuranceEventType.OBSERVATION_SEALED}:
            raise ValueError("heartbeat seals are ledger-owned; use record_heartbeat()")
        clean_payload = event_schema.validate_event_payload(kind, payload)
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
                journal = self._verify_journal(conn)
                if kind is AssuranceEventType.MONITOR_RESUMED or (
                    journal.sequence and kind in {
                        AssuranceEventType.OBSERVATION_RECORDED, AssuranceEventType.MONITOR_TRANSITION,
                    }
                ):
                    _chain.require_current_reader(conn)
                event = _chain.append_event(
                    conn,
                    _chain.EventDraft(
                        kind=kind,
                        clean_payload=clean_payload,
                        scope=scope,
                        correlation=correlation,
                        identity=identity,
                        event_time=event_time,
                        timestamp_was_supplied=timestamp is not None,
                    ),
                )
                # Dying before the commit must leave the chain exactly as it
                # was, never one event ahead of the head that names it.
                crashpoint("assurance-append-pre-commit")
                conn.commit()
                # Dying after it must leave head, last row and projection agreeing.
                crashpoint("assurance-append-committed")
                return event
            except Exception:
                conn.rollback()
                raise

    def events(self) -> tuple[AssuranceLedgerEvent, ...]:
        with self._lock:
            rows = (
                self._connection()
                .execute("SELECT * FROM assurance_ledger ORDER BY sequence")
                .fetchall()
            )
        return tuple(event_from_row(row) for row in rows)

    def head(self) -> LedgerHead:
        with self._lock:
            return _chain.head(self._connection())

    def verify_integrity(self) -> LedgerHead:
        """Verify every stored event, and remember the rows for :meth:`reverify_integrity`."""
        with self._lock, read_snapshot(self._connection()) as conn:
            proved = _chain.prove(conn)
            self._verify_journal(conn, ledger_head=proved.head)
            self._proved = proved
            return proved.head

    def reverify_integrity(self) -> LedgerHead:
        """Verify again, without decoding rows :meth:`verify_integrity` proved unless one has changed."""
        return self._reverify()[0]

    def verified_event_hashes(self) -> list[str]:
        """Every event hash to sign, in order, refused if the proved history was rewritten."""
        with self._lock:
            _head, event_hashes = self._reverify()
            if self._proved is not None and not self._proved.lead(event_hashes):
                raise LedgerIntegrityError("assurance ledger history was rewritten after its proof")
        return event_hashes

    def _reverify(self) -> tuple[LedgerHead, list[str]]:
        with self._lock, read_snapshot(self._connection()) as conn:
            head, event_hashes = _chain.reverify(conn, self._proved)
            self._verify_journal(conn, ledger_head=head)
        return head, event_hashes

    def verify_hot_integrity(self) -> LedgerHead:
        """Verify constant-cost ledger state used by routine monitoring."""
        with self._lock, read_snapshot(self._connection()) as conn:
            head = _chain.require_current_tip(conn)
            self._verify_journal(conn, ledger_head=head)
            return head

    def checkpoint_status(self, candidates: Mapping[str, str]) -> CheckpointStatus:
        """Match retained candidate manifests to their current recorded proof."""
        selection = _checkpoints.Selection(candidates)
        with self._lock, read_snapshot(self._connection()) as conn:
            head = _chain.require_current_tip(conn)
            self._verify_journal(conn, ledger_head=head)
            if self.recovery_policy() is None:
                return CheckpointStatus(False)
            return selection.read(conn)

    def heartbeat_journal_size(self) -> int:
        with self._lock:
            row = (
                self._connection()
                .execute("SELECT COUNT(*) FROM assurance_heartbeat_journal")
                .fetchone()
            )
        return int(row[0])

    def record_heartbeat(
        self,
        payload: dict[str, Any],
        *,
        scope_ref: str = "global",
        timestamp: str | None = None,
    ) -> HeartbeatReceipt:
        """Append one unchanged evaluation to the bounded rolling journal."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        clean_payload = event_schema.validate_event_payload(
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
                receipt = _heartbeats.record(
                    conn,
                    clean_payload,
                    scope,
                    evaluated_at,
                    row_limit=MAX_HEARTBEAT_JOURNAL_ROWS,
                    anchor_interval=HEARTBEAT_ANCHOR_INTERVAL,
                )
                conn.commit()
                return receipt
            except Exception:
                conn.rollback()
                raise

    def projection_digest(self) -> str:
        with self._lock, read_snapshot(self._connection()) as conn:
            return _projections.digest(conn)

    def rebuild_projections(self) -> str:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        with self._lock:
            conn = self._connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                events: list[AssuranceLedgerEvent] = []
                head = _chain.verify(conn, collect=events)
                self._verify_journal(conn, ledger_head=head)
                for table in _projections.TABLES:
                    conn.execute(f"DELETE FROM {table}")
                _projections.replay(conn, events, _heartbeats.rows(conn))
                digest = _projections.digest(conn)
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

        It replays into memory, because the connection may be read-only and even a savepoint
        that is rolled back needs write permission.
        """
        with self._lock:
            with read_snapshot(self._connection()) as conn:
                collected: list[AssuranceLedgerEvent] = []
                head = _chain.verify(conn, collect=collected)
                events = tuple(collected)
                self._verify_journal(conn, ledger_head=head)
                current = _projections.digest(conn)
                heartbeat_rows = _heartbeats.rows(conn)
            expected = _projections.replayed_digest(events, heartbeat_rows)
        if current != expected:
            raise LedgerIntegrityError("assurance projection does not match verified ledger replay")
        return head, current, events

    def _read_projection(self, table: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(_projections.rows(self._connection(), table))

    def projection_snapshot_at_boundary(
        self,
        *,
        sequence: int,
        event_hash: str,
        tables: tuple[str, ...],
    ) -> dict[str, tuple[dict[str, Any], ...]]:
        """Read projection tables from one exact consistency-proof boundary."""
        if not tables or any(table not in _projections.TABLES for table in tables):
            raise ValueError("projection snapshot names an unsupported table")
        expected = LedgerHead(sequence, event_hash)
        with self._lock, read_snapshot(self._connection()) as conn:
            if _chain.require_current_tip(conn) != expected:
                raise LedgerIntegrityError(
                    "assurance projections exceed the verified report boundary"
                )
            snapshot = {table: tuple(_projections.rows(conn, table)) for table in tables}
        return snapshot

    def _read_one(self, query: str, parameters: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection().execute(query, parameters).fetchone()
        return None if row is None else row_dict(row)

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
            rows = (
                self._connection()
                .execute(
                    "SELECT * FROM assurance_findings "
                    "WHERE issue_key=? AND scope_ref=? AND state<>'resolved' "
                    "ORDER BY last_event_sequence DESC LIMIT 2",
                    (issue_key, scope_ref),
                )
                .fetchall()
            )
        if len(rows) > 1:
            raise LedgerIntegrityError("assurance issue has multiple active occurrences")
        return None if not rows else row_dict(rows[0])

    def active_findings(self, *, limit: int = 256) -> tuple[dict[str, Any], ...]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("active finding limit must be a positive integer")
        with self._lock:
            rows = (
                self._connection()
                .execute(
                    "SELECT * FROM assurance_findings WHERE state<>'resolved' "
                    "ORDER BY last_event_sequence, issue_key, scope_ref LIMIT ?",
                    (limit,),
                )
                .fetchall()
            )
        return tuple(row_dict(row) for row in rows)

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

    def has_active_breach(self, scope_ref: str = "global") -> bool:
        validate_scope_ref(scope_ref)
        with self._lock:
            row = (
                self._connection()
                .execute(
                    "SELECT 1 FROM assurance_breach_state WHERE scope_ref IN ('global', ?) LIMIT 1",
                    (scope_ref,),
                )
                .fetchone()
            )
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

    def _verify_journal(self, conn, *, ledger_head: LedgerHead | None = None) -> LedgerHead:
        return _heartbeats.verify(
            conn, ledger_head=ledger_head, row_limit=MAX_HEARTBEAT_JOURNAL_ROWS
        )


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
