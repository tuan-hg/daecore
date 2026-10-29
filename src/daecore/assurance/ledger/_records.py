"""Assurance record identities, validation and public result types."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from daecore.assurance import events as event_schema
from daecore.assurance.events import (
    AssuranceEventType,
    AssuranceLedgerEvent,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.time_utils import format_time, parse_time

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
class HeadFields:
    """Read and publish the two metadata fields that name one durable head."""

    sequence_key: str
    hash_key: str
    label: str

    def read(self, conn) -> LedgerHead:
        rows = {
            str(row[0]): str(row[1])
            for row in conn.execute(
                "SELECT key, value FROM daecore_meta WHERE key IN (?, ?)",
                (self.sequence_key, self.hash_key),
            ).fetchall()
        }
        if set(rows) != {self.sequence_key, self.hash_key}:
            raise LedgerIntegrityError(f"{self.label} durable head is missing")
        try:
            sequence = int(rows[self.sequence_key])
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"{self.label} head sequence is malformed") from exc
        digest = rows[self.hash_key]
        if sequence < 0 or not is_sha256(digest):
            raise LedgerIntegrityError(f"{self.label} head is malformed")
        return LedgerHead(sequence, digest)

    def store(self, conn, head: LedgerHead) -> None:
        conn.execute(
            "UPDATE daecore_meta SET value = ? WHERE key = ?",
            (str(head.sequence), self.sequence_key),
        )
        conn.execute(
            "UPDATE daecore_meta SET value = ? WHERE key = ?", (head.event_hash, self.hash_key)
        )


@dataclass(frozen=True, slots=True)
class HeartbeatReceipt:
    heartbeat_hash: str
    anchor_event: AssuranceLedgerEvent | None


@dataclass(frozen=True, slots=True)
class CheckpointStatus:
    applicable: bool
    verified: tuple[AssuranceLedgerEvent, ...] = ()
    failed_count: int = 0
    latest_failed: AssuranceLedgerEvent | None = None

    @property
    def verified_count(self) -> int:
        return len(self.verified)

    @property
    def latest_verified(self) -> AssuranceLedgerEvent | None:
        return self.verified[0] if self.verified else None


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def hash_event(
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
    digest.update(canonical_json(envelope).encode("utf-8"))
    return digest.hexdigest()


def hash_heartbeat(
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
    digest.update(canonical_json(material).encode("utf-8"))
    return digest.hexdigest()


def event_from_row(row) -> AssuranceLedgerEvent:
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
            or not is_sha256(prev_hash)
            or not is_sha256(event_hash)
        ):
            raise ValueError("invalid event envelope")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError("assurance ledger event row is malformed") from exc
    expected_hash = hash_event(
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
        payload = event_schema.validate_event_payload(kind, raw_payload)
    except (TypeError, ValueError) as exc:
        raise LedgerIntegrityError("assurance ledger event payload is malformed") from exc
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


def row_dict(row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}
