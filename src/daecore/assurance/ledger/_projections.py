"""Derived assurance views and read-only consistency replay."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from daecore.assurance.events import (
    AssuranceEventFamily,
    AssuranceEventType,
    AssuranceLedgerEvent,
    event_family,
    sealed_observations_digest,
)
from daecore.assurance.schema import ASSURANCE_DDL

from ._records import (
    LedgerIntegrityError,
    canonical_json,
    row_dict,
)

TABLES = (
    "assurance_monitor_state",
    "assurance_schedule_state",
    "assurance_findings",
    "assurance_repairs",
    "assurance_breach_state",
    "assurance_scans",
    "assurance_recovery_state",
    "assurance_recovery_policy",
)


def observation(
    conn,
    *,
    payload: dict[str, Any],
    scope_ref: str,
    evaluated_at: str,
    source_event_type: str,
    last_event_sequence: int,
) -> None:
    payload_json = canonical_json(payload)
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


def _project_seal(conn, event: AssuranceLedgerEvent) -> None:
    """Advance each sealed check's times, once the state they advance is the one the seal vouches for."""
    repeated = []
    for health_id, scope_ref, evaluated_at, observed_at in event.payload["evaluations"]:
        row = conn.execute(
            "SELECT payload FROM assurance_monitor_state WHERE health_id=? AND scope_ref=?",
            (health_id, scope_ref),
        ).fetchone()
        if row is None:
            raise LedgerIntegrityError("assurance seal names a check that has no observation")
        payload = json.loads(row["payload"])
        payload.pop("observed_at", None)
        if observed_at is not None:
            payload["observed_at"] = observed_at
        repeated.append((scope_ref, evaluated_at, payload))
    if sealed_observations_digest(repeated) != event.payload["observations_digest"]:
        raise LedgerIntegrityError("assurance seal vouches for an observation that is not the current one")
    for scope_ref, evaluated_at, payload in repeated:
        observation(
            conn,
            payload=payload,
            scope_ref=scope_ref,
            evaluated_at=evaluated_at,
            source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
            last_event_sequence=event.sequence,
        )


def _project_observation(conn, event: AssuranceLedgerEvent) -> None:
    if event.event_type is AssuranceEventType.MONITOR_RESUMED:
        return  # The checks it names recorded their own evaluations.
    if event.event_type is AssuranceEventType.OBSERVATION_SEALED:
        _project_seal(conn, event)
        return
    if event.event_type is AssuranceEventType.OBSERVATION_HEARTBEAT:
        for item in event.payload["observations"]:
            observation(
                conn,
                payload=item["observation"],
                scope_ref=item["scope_ref"],
                evaluated_at=item["evaluated_at"],
                source_event_type=event.event_type.value,
                last_event_sequence=event.sequence,
            )
        return
    observation(
        conn,
        payload=event.payload,
        scope_ref=event.scope_ref,
        evaluated_at=event.timestamp,
        source_event_type=event.event_type.value,
        last_event_sequence=event.sequence,
    )


def _project_schedule(conn, event: AssuranceLedgerEvent) -> None:
    payload = event.payload
    existing = conn.execute(
        "SELECT triggered_at FROM assurance_schedule_state WHERE health_id=? AND scope_ref=?",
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
            canonical_json(payload),
        ),
    )


def _project_finding(conn, event: AssuranceLedgerEvent) -> None:
    payload = event.payload
    existing = conn.execute(
        "SELECT opened_at, occurrence_id FROM assurance_findings "
        "WHERE issue_key=? AND scope_ref=? AND occurrence_id=?",
        (payload["issue_key"], event.scope_ref, payload["occurrence_id"]),
    ).fetchone()
    opened_at = event.timestamp if existing is None else str(existing["opened_at"])
    resolved_at = (
        event.timestamp if event.event_type is AssuranceEventType.FINDING_RESOLVED else None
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
            canonical_json(payload),
        ),
    )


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
            canonical_json(payload),
        ),
    )


def _project_scan(conn, event: AssuranceLedgerEvent) -> None:
    payload = event.payload
    existing = conn.execute(
        "SELECT started_at FROM assurance_scans WHERE scan_id=?",
        (payload["scan_id"],),
    ).fetchone()
    started_at = event.timestamp if existing is None else str(existing["started_at"])
    ended_at = None if event.event_type is AssuranceEventType.SCAN_STARTED else event.timestamp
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
            canonical_json(payload),
        ),
    )


def _project_checkpoint(conn, event: AssuranceLedgerEvent) -> None:
    payload = event.payload
    existing = conn.execute(
        "SELECT created_at FROM assurance_recovery_state WHERE checkpoint_id=?",
        (payload["checkpoint_id"],),
    ).fetchone()
    created_at = event.timestamp if existing is None else str(existing["created_at"])
    verified_at = (
        event.timestamp if event.event_type is AssuranceEventType.CHECKPOINT_VERIFIED else None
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
            canonical_json(payload),
        ),
    )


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
            canonical_json(payload),
        ),
    )


def _project_breach(conn, event: AssuranceLedgerEvent) -> None:
    if event.event_type is AssuranceEventType.BREACH_CLOSED:
        conn.execute("DELETE FROM assurance_breach_state WHERE scope_ref=?", (event.scope_ref,))
        return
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
            canonical_json(payload),
        ),
    )


def apply(conn, event: AssuranceLedgerEvent) -> None:
    family = event_family(event.event_type)
    if family is AssuranceEventFamily.OBSERVATION:
        _project_observation(conn, event)
    elif family is AssuranceEventFamily.SCHEDULE:
        _project_schedule(conn, event)
    elif family is AssuranceEventFamily.FINDING:
        _project_finding(conn, event)
    elif family is AssuranceEventFamily.REPAIR:
        _project_repair(conn, event)
    elif family is AssuranceEventFamily.SCAN:
        _project_scan(conn, event)
    elif family is AssuranceEventFamily.CHECKPOINT:
        _project_checkpoint(conn, event)
    elif family is AssuranceEventFamily.RECOVERY_POLICY:
        _project_recovery_policy(conn, event)
    elif family is AssuranceEventFamily.BREACH:
        _project_breach(conn, event)
    elif family is not AssuranceEventFamily.DECISION:
        raise ValueError(f"assurance event family lacks a projection: {family.value}")


def rows(conn, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
    return [row_dict(row) for row in rows]


def digest(conn) -> str:
    payload = {table: rows(conn, table) for table in TABLES}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _journal_row(conn, row) -> None:
    observation(
        conn,
        payload=json.loads(row["payload"]),
        scope_ref=str(row["scope_ref"]),
        evaluated_at=str(row["evaluated_at"]),
        source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
        last_event_sequence=int(row["base_ledger_sequence"]),
    )


def replay(conn, events, heartbeat_rows) -> None:
    """Apply verified events and open journal rows in the order they were written.

    A journal row stores the ledger sequence it was recorded behind. A permanent record can follow
    it without closing the journal, so applying every row last would undo that record.
    """
    waiting = list(reversed(heartbeat_rows))
    for event in events:
        apply(conn, event)
        while waiting and int(waiting[-1]["base_ledger_sequence"]) <= event.sequence:
            _journal_row(conn, waiting.pop())
    while waiting:
        _journal_row(conn, waiting.pop())


def replayed_digest(events, heartbeat_rows) -> str:
    import sqlite3

    memory = sqlite3.connect(":memory:")
    memory.row_factory = sqlite3.Row
    try:
        for ddl in ASSURANCE_DDL:
            memory.execute(ddl)
        replay(memory, events, heartbeat_rows)
        return digest(memory)
    finally:
        memory.close()
