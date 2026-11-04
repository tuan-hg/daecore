"""Bounded heartbeat verification, recording and permanent anchors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from daecore.assurance import events as event_schema
from daecore.assurance.events import (
    AssuranceEventType,
    AssuranceLedgerEvent,
    observation_facts,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.digests import is_sha256
from daecore.time_utils import format_time, parse_time

from . import _chain, _projections
from ._records import (
    _HEARTBEAT_HEAD_HASH_KEY,
    _HEARTBEAT_HEAD_SEQUENCE_KEY,
    GENESIS_HASH,
    HeadFields,
    HeartbeatReceipt,
    LedgerHead,
    LedgerIntegrityError,
    canonical_json,
    hash_heartbeat,
)

_HEAD = HeadFields(_HEARTBEAT_HEAD_SEQUENCE_KEY, _HEARTBEAT_HEAD_HASH_KEY, "assurance heartbeat")


def head(conn) -> LedgerHead:
    return _HEAD.read(conn)


@dataclass(frozen=True, slots=True)
class _Entry:
    """One journal row, with its authenticated observation and predecessor."""

    sequence: int
    health_id: str
    scope_ref: str
    provider_id: str
    evaluated_at: str
    base_ledger_sequence: int
    payload: dict[str, Any]
    prev_hash: str
    heartbeat_hash: str

    def verified_hash(self, expected_sequence, previous, main_head):
        if self.sequence != expected_sequence:
            raise LedgerIntegrityError(
                "assurance heartbeat sequence is truncated or non-contiguous"
            )
        identity = (self.health_id, self.provider_id, self.prev_hash)
        expected = (self.payload["health_id"], self.payload["provider_id"], previous)
        if identity != expected or not 0 <= self.base_ledger_sequence <= main_head.sequence:
            raise LedgerIntegrityError("assurance heartbeat lineage is invalid")
        digest = hash_heartbeat(
            sequence=self.sequence,
            health_id=self.health_id,
            scope_ref=self.scope_ref,
            provider_id=self.provider_id,
            evaluated_at=self.evaluated_at,
            base_ledger_sequence=self.base_ledger_sequence,
            payload=self.payload,
            prev_hash=previous,
        )
        if self.heartbeat_hash != digest:
            raise LedgerIntegrityError("assurance heartbeat hash is invalid")
        return digest

    def store(self, conn):
        conn.execute(
            "INSERT INTO assurance_heartbeat_journal "
            "(sequence,health_id,scope_ref,provider_id,evaluated_at,"
            "base_ledger_sequence,payload,prev_hash,heartbeat_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                self.sequence,
                self.health_id,
                self.scope_ref,
                self.provider_id,
                self.evaluated_at,
                self.base_ledger_sequence,
                canonical_json(self.payload),
                self.prev_hash,
                self.heartbeat_hash,
            ),
        )
        _projections.observation(
            conn,
            payload=self.payload,
            scope_ref=self.scope_ref,
            evaluated_at=self.evaluated_at,
            source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
            last_event_sequence=self.base_ledger_sequence,
        )
        _HEAD.store(conn, LedgerHead(self.sequence, self.heartbeat_hash))


def _read_entry(row):
    try:
        sequence = int(row["sequence"])
        payload = json.loads(row["payload"])
        clean_payload = event_schema.validate_event_payload(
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
            or not is_sha256(prev_hash)
            or not is_sha256(heartbeat_hash)
        ):
            raise ValueError("invalid heartbeat envelope")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError("assurance heartbeat row is malformed") from exc
    return _Entry(
        sequence,
        health_id,
        scope_ref,
        provider_id,
        evaluated_at,
        base_sequence,
        clean_payload,
        prev_hash,
        heartbeat_hash,
    )


def verify(conn, *, ledger_head: LedgerHead | None = None, row_limit: int) -> LedgerHead:
    durable = head(conn)
    rows = conn.execute("SELECT * FROM assurance_heartbeat_journal ORDER BY sequence").fetchall()
    if len(rows) > row_limit:
        raise LedgerIntegrityError("assurance heartbeat journal exceeds its bound")
    main_head = ledger_head or _chain.head(conn)
    previous = GENESIS_HASH
    for expected_sequence, row in enumerate(rows, start=1):
        previous = _read_entry(row).verified_hash(expected_sequence, previous, main_head)
    actual = LedgerHead(len(rows), previous)
    if actual != durable:
        raise LedgerIntegrityError("assurance heartbeat head is truncated or stale")
    return actual


def anchor(
    conn,
) -> AssuranceLedgerEvent | None:
    rows = conn.execute("SELECT * FROM assurance_heartbeat_journal ORDER BY sequence").fetchall()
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
    payload = event_schema.validate_event_payload(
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
    event = _chain.append_event(
        conn,
        _chain.EventDraft(
            kind=AssuranceEventType.OBSERVATION_HEARTBEAT,
            clean_payload=payload,
            scope="global",
            correlation=identity,
            identity=identity,
            event_time=event_time,
            timestamp_was_supplied=True,
        ),
    )
    conn.execute("DELETE FROM assurance_heartbeat_journal")
    _HEAD.store(conn, LedgerHead(0, GENESIS_HASH))
    return event


@dataclass(frozen=True, slots=True)
class _Evaluation:
    """An already validated repeated observation, before its journal sequence."""

    payload: dict[str, Any]
    scope: str
    evaluated_at: str

    def require_unchanged(self, conn):
        current_row = conn.execute(
            "SELECT payload FROM assurance_monitor_state WHERE health_id=? AND scope_ref=?",
            (self.payload["health_id"], self.scope),
        ).fetchone()
        if current_row is None:
            raise ValueError("assurance heartbeat requires a current observation")
        try:
            current = event_schema.validate_event_payload(
                AssuranceEventType.OBSERVATION_RECORDED,
                json.loads(current_row["payload"]),
            )
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError("assurance heartbeat projection is malformed") from exc
        if observation_facts(current) != observation_facts(self.payload):
            raise ValueError("assurance heartbeat may only repeat an unchanged observation")

    def require_forward_time(self, conn, previous):
        if not previous.sequence:
            return
        row = conn.execute(
            "SELECT evaluated_at FROM assurance_heartbeat_journal WHERE sequence=?",
            (previous.sequence,),
        ).fetchone()
        previous_time = parse_time(str(row[0]))
        current_time = parse_time(self.evaluated_at)
        if previous_time is None or current_time is None or current_time < previous_time:
            raise LedgerIntegrityError("assurance heartbeat time moved backwards")

    def after(self, ledger_head, heartbeat_head):
        facts = dict(
            sequence=heartbeat_head.sequence + 1,
            health_id=str(self.payload["health_id"]),
            scope_ref=self.scope,
            provider_id=str(self.payload["provider_id"]),
            evaluated_at=self.evaluated_at,
            base_ledger_sequence=ledger_head.sequence,
            payload=self.payload,
            prev_hash=heartbeat_head.event_hash,
        )
        return _Entry(**facts, heartbeat_hash=hash_heartbeat(**facts))

    def seal_if_due(self, conn, sequence, *, row_limit, anchor_interval):
        row = conn.execute(
            "SELECT evaluated_at FROM assurance_heartbeat_journal ORDER BY sequence LIMIT 1"
        ).fetchone()
        started_at = parse_time(str(row[0]))
        ended_at = parse_time(self.evaluated_at)
        if started_at is None or ended_at is None:
            raise LedgerIntegrityError("assurance heartbeat window is malformed")
        if sequence >= row_limit or ended_at - started_at >= anchor_interval:
            return anchor(conn)
        return None


def record(
    conn, clean_payload, scope, evaluated_at, *, row_limit, anchor_interval
) -> HeartbeatReceipt:
    ledger_head = _chain.require_current_tip(conn)
    heartbeat_head = verify(conn, ledger_head=ledger_head, row_limit=row_limit)
    evaluation = _Evaluation(clean_payload, scope, evaluated_at)
    evaluation.require_unchanged(conn)
    evaluation.require_forward_time(conn, heartbeat_head)
    entry = evaluation.after(ledger_head, heartbeat_head)
    entry.store(conn)
    sealed = evaluation.seal_if_due(
        conn, entry.sequence, row_limit=row_limit, anchor_interval=anchor_interval
    )
    return HeartbeatReceipt(entry.heartbeat_hash, sealed)
