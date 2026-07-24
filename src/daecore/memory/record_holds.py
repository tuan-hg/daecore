"""Hash-bound isolation for malformed rows in an otherwise healthy store."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

from daecore.memory.schema import (
    MEMORY_SCHEMA_VERSION,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
)
from daecore.time_utils import format_time, utc_now

VALIDATOR_IDENTITY = f"memory-record-v{MEMORY_SCHEMA_VERSION}"


@dataclass(frozen=True, slots=True)
class PayloadFailure:
    reason_code: str
    record_schema_version: int | None


def runtime_identity() -> str:
    """Return the code identity used to decide whether a hold needs revalidation."""

    from daecore.daemon.identity import runtime_fingerprint

    return runtime_fingerprint()


def payload_sha256(raw_payload: object) -> str:
    if isinstance(raw_payload, bytes):
        encoded = raw_payload
    else:
        encoded = str(raw_payload).encode("utf-8", errors="surrogateescape")
    return hashlib.sha256(encoded).hexdigest()


def decode_record(
    record_id: str,
    raw_payload: object,
) -> tuple[MemoryRecord | None, PayloadFailure | None]:
    """Decode one current row without coercing malformed application data."""

    try:
        payload = json.loads(raw_payload)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return None, PayloadFailure("payload_json_invalid", None)
    if not isinstance(payload, dict):
        return None, PayloadFailure("payload_not_object", None)
    raw_version = payload.get("schema_version")
    try:
        schema_version = int(raw_version) if raw_version is not None else None
    except (TypeError, ValueError, OverflowError):
        schema_version = None
    if str(payload.get("id") or "") != record_id:
        return None, PayloadFailure("payload_id_mismatch", schema_version)
    try:
        return MemoryRecord.from_dict(payload), None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, PayloadFailure("payload_schema_invalid", schema_version)


def _event_payload(event: MemoryEvent) -> str:
    return json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":"))


def _insert_event(conn: Any, event: MemoryEvent) -> None:
    conn.execute(
        "INSERT INTO events (record_id, event_type, created_at, reason, "
        "delta_strength, half_life_multiplier, schema_version, payload) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            event.record_id,
            event.event_type.value,
            format_time(event.created_at),
            event.reason,
            event.delta_strength,
            event.half_life_multiplier,
            event.schema_version,
            _event_payload(event),
        ),
    )


def _insert_attention_event(
    conn: Any,
    *,
    record_id: str,
    event_type: str,
    created_at,
    metadata: dict[str, Any],
    no_credit_reason: str | None,
) -> None:
    """Append one collision-resistant structural attention event."""

    conn.execute(
        "INSERT INTO attention_events (event_id, record_id, event_type, "
        "created_at, receipt_id, promotion_eligible, no_credit_reason, payload) "
        "VALUES (?, ?, ?, ?, NULL, 0, ?, ?)",
        (
            "tevt_" + uuid.uuid4().hex[:24],
            record_id,
            event_type,
            format_time(created_at),
            no_credit_reason,
            json.dumps(metadata, sort_keys=True),
        ),
    )


def create_hold(
    conn: Any,
    *,
    record_id: str,
    raw_payload: object,
    failure: PayloadFailure,
    current_runtime_identity: str,
) -> bool:
    """Create the normalized hold and audit rows inside the caller transaction."""

    if conn.execute(
        "SELECT 1 FROM record_holds WHERE record_id = ?", (record_id,)
    ).fetchone() is not None:
        return False
    now = utc_now()
    raw_hash = payload_sha256(raw_payload)
    conn.execute(
        "INSERT INTO record_holds (record_id, payload_sha256, hold_type, "
        "reason_code, validator_identity, runtime_identity, "
        "record_schema_version, created_at, last_checked_at) "
        "VALUES (?, ?, 'quarantined', ?, ?, ?, ?, ?, ?)",
        (
            record_id,
            raw_hash,
            failure.reason_code,
            VALIDATOR_IDENTITY,
            current_runtime_identity,
            failure.record_schema_version,
            format_time(now),
            format_time(now),
        ),
    )
    metadata = {
        "payload_sha256": raw_hash,
        "reason_code": failure.reason_code,
        "validator_identity": VALIDATOR_IDENTITY,
        "runtime_identity": current_runtime_identity,
    }
    _insert_event(
        conn,
        MemoryEvent(
            record_id=record_id,
            event_type=MemoryEventType.HOLD_CREATED,
            created_at=now,
            reason=failure.reason_code,
            metadata=metadata,
        ),
    )
    _insert_attention_event(
        conn,
        record_id=record_id,
        event_type="hold_created",
        created_at=now,
        metadata=metadata,
        no_credit_reason="record_held",
    )
    return True


def stale_holds(conn: Any, *, current_runtime_identity: str) -> list[Any]:
    """Return holds not yet checked by this validator/runtime/schema identity."""

    return conn.execute(
        "SELECT h.record_id, h.payload_sha256, h.reason_code, "
        "h.validator_identity, h.runtime_identity, h.record_schema_version, "
        "r.payload FROM record_holds AS h "
        "LEFT JOIN records AS r ON r.id = h.record_id "
        "WHERE h.validator_identity <> ? OR h.runtime_identity <> ? "
        "ORDER BY h.record_id",
        (VALIDATOR_IDENTITY, current_runtime_identity),
    ).fetchall()


def record_revalidation_failure(
    conn: Any,
    *,
    record_id: str,
    reason_code: str,
    current_runtime_identity: str,
    record_schema_version: int | None,
    retry_on_next_open: bool = False,
) -> None:
    """Audit a retained hold without exposing or rewriting its payload."""

    now = utc_now()
    if retry_on_next_open:
        conn.execute(
            "UPDATE record_holds SET last_checked_at = ? WHERE record_id = ?",
            (format_time(now), record_id),
        )
    else:
        conn.execute(
            "UPDATE record_holds SET validator_identity = ?, runtime_identity = ?, "
            "record_schema_version = ?, last_checked_at = ? WHERE record_id = ?",
            (
                VALIDATOR_IDENTITY,
                current_runtime_identity,
                record_schema_version,
                format_time(now),
                record_id,
            ),
        )
    _insert_event(
        conn,
        MemoryEvent(
            record_id=record_id,
            event_type=MemoryEventType.HOLD_REVALIDATION_FAILED,
            created_at=now,
            reason=reason_code,
            metadata={
                "outcome": "recovery_required",
                "reason_code": reason_code,
                "validator_identity": VALIDATOR_IDENTITY,
                "runtime_identity": current_runtime_identity,
            },
        ),
    )


def release_hold(
    conn: Any,
    *,
    record_id: str,
    raw_hash: str,
    current_runtime_identity: str,
    scanner_flagged: bool,
) -> None:
    """Audit and remove one exact-bytes hold inside the caller transaction."""

    now = utc_now()
    metadata = {
        "payload_sha256": raw_hash,
        "scanner_flagged": scanner_flagged,
        "validator_identity": VALIDATOR_IDENTITY,
        "runtime_identity": current_runtime_identity,
    }
    _insert_event(
        conn,
        MemoryEvent(
            record_id=record_id,
            event_type=MemoryEventType.HOLD_RELEASED,
            created_at=now,
            reason="exact_bytes_revalidated",
            metadata=metadata,
        ),
    )
    _insert_attention_event(
        conn,
        record_id=record_id,
        event_type="hold_released",
        created_at=now,
        metadata=metadata,
        no_credit_reason=None,
    )
    conn.execute("DELETE FROM record_holds WHERE record_id = ?", (record_id,))


__all__ = [
    "PayloadFailure",
    "VALIDATOR_IDENTITY",
    "create_hold",
    "decode_record",
    "payload_sha256",
    "record_revalidation_failure",
    "release_hold",
    "runtime_identity",
    "stale_holds",
]
