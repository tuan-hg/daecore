"""Hash-bound isolation for malformed rows in an otherwise healthy store."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from daecore.memory.canonical import _rows
from daecore.memory.canonical._revisions import advance_record
from daecore.memory.canonical.citation_index import write_record_citations
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.query_projection import write_record_query
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.time_utils import format_time, utc_now

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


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
    from daecore.memory.records.validation import RecordIdentityMismatchError

    try:
        return MemoryRecord.from_dict(payload), None
    except RecordIdentityMismatchError:
        return None, PayloadFailure("record_identity_mismatch", schema_version)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, PayloadFailure("payload_schema_invalid", schema_version)


def _insert_event(conn: Any, event: MemoryEvent) -> None:
    """Append one typed event through the store's single event writer.

    Hold auditing used to carry its own INSERT and its own payload
    serializer; two writers against one table drift in column list and in
    stored bytes (separators differed), so the ledger's own rows were not
    byte-comparable.
    """
    _rows.insert_event(conn, event)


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
        "reason_code, runtime_identity, "
        "record_schema_version, created_at, last_checked_at) "
        "VALUES (?, ?, 'quarantined', ?, ?, ?, ?, ?)",
        (
            record_id,
            raw_hash,
            failure.reason_code,
            current_runtime_identity,
            failure.record_schema_version,
            format_time(now),
            format_time(now),
        ),
    )
    metadata = {
        "payload_sha256": raw_hash,
        "reason_code": failure.reason_code,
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
    advance_record(conn, record_id)
    _rows.advance_record_revision(conn, withdrawn=True)
    return True


def stale_holds(conn: Any, *, current_runtime_identity: str) -> list[Any]:
    """Return holds not yet checked by this runtime's validator.

    Runtime identity covers the installed code and its payload validator, so a
    validator change is already a reason to reconsider the exact held bytes.
    """

    return conn.execute(
        "SELECT h.record_id, h.payload_sha256, h.reason_code, "
        "h.runtime_identity, h.record_schema_version, "
        "r.payload, r.document FROM record_holds AS h "
        "LEFT JOIN records AS r ON r.id = h.record_id "
        "WHERE h.runtime_identity <> ? "
        "ORDER BY h.record_id",
        (current_runtime_identity,),
    ).fetchall()


def record_revalidation_failure(
    conn: Any,
    *,
    record_id: str,
    reason_code: str,
    current_runtime_identity: str,
    record_schema_version: int | None,
) -> None:
    """Audit a retained hold without exposing or rewriting its payload."""

    now = utc_now()
    conn.execute(
        "UPDATE record_holds SET runtime_identity = ?, "
        "record_schema_version = ?, last_checked_at = ? WHERE record_id = ?",
        (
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
) -> None:
    """Audit and remove one exact-bytes hold inside the caller transaction."""

    now = utc_now()
    metadata = {
        "payload_sha256": raw_hash,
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
    conn.execute("DELETE FROM record_holds WHERE record_id = ?", (record_id,))
    advance_record(conn, record_id)
    _rows.advance_record_revision(conn)


def decode_or_hold(row: Any, *, connection: Callable[[], Any], read_only: bool) -> MemoryRecord | None:
    """Decode one row or atomically isolate its exact malformed payload."""

    from daecore.operations.runtime import domain_authority_scope

    record_id = str(row['id'])
    record, failure = decode_record(record_id, row['payload'])
    if failure is None:
        return record
    if read_only:
        raise MemoryStoreIntegrityError(
            f"record {record_id!r} fails the current memory contract "
            f"({failure.reason_code}); read-only recovery left it unchanged"
        )
    with domain_authority_scope(
        internal_operation_type=_DIRECT_STORE_MUTATION,
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        conn = connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            if create_hold(
                conn,
                record_id=record_id,
                raw_payload=row['raw_payload'],
                failure=failure,
                current_runtime_identity=runtime_identity(),
            ):
                # Canonical eligibility hides the held record immediately;
                # the index copy goes too.
                _rows.enqueue_projection(conn, record_id, 'delete')
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return None


def _recheck_held(held: Any) -> tuple[MemoryRecord | None, str | None, PayloadFailure | None]:
    """A held row's record and payload hash, or why its exact bytes must stay held."""
    version = held['record_schema_version']
    raw_payload = held['payload']
    if raw_payload is None:
        return None, None, PayloadFailure('held_record_missing', version)
    raw_hash = payload_sha256(raw_payload)
    if not hmac.compare_digest(raw_hash, str(held['payload_sha256'])):
        return None, raw_hash, PayloadFailure('held_payload_hash_changed', version)
    record, failure = decode_record(str(held['record_id']), held['document'])
    return record, raw_hash, failure


def _revalidate_held(conn: Any, held: Any, *, current_runtime: str) -> None:
    """Release one held row, or record why its exact bytes stay held."""
    record_id = str(held['record_id'])
    record, raw_hash, failure = _recheck_held(held)
    if failure is not None:
        record_revalidation_failure(conn, record_id=record_id, reason_code=failure.reason_code,
                                    current_runtime_identity=current_runtime,
                                    record_schema_version=failure.record_schema_version)
        return
    release_hold(conn, record_id=record_id, raw_hash=raw_hash, current_runtime_identity=current_runtime)
    payload = record.to_dict()
    rowid = conn.execute('SELECT rowid FROM records WHERE id=?', (record.id,)).fetchone()[0]
    write_record_query(conn, rowid, record.id, payload)
    write_record_citations(conn, payload)
    _rows.enqueue_projection(conn, record_id, 'upsert' if record.is_current else 'delete')


def revalidate_stale_holds(conn: Any) -> None:
    """Release only exact held bytes that pass the current validator."""

    from daecore.operations.runtime import domain_authority_scope

    current_runtime = runtime_identity()
    if not stale_holds(conn, current_runtime_identity=current_runtime):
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
            for held in stale_holds(conn, current_runtime_identity=current_runtime):
                _revalidate_held(conn, held, current_runtime=current_runtime)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


__all__ = [
    "decode_or_hold",
    "revalidate_stale_holds",
    "PayloadFailure",
    "create_hold",
    "decode_record",
    "payload_sha256",
    "record_revalidation_failure",
    "release_hold",
    "runtime_identity",
    "stale_holds",
]
