"""Privacy-bounded materialized adoption evidence.

The ledger stores one content-free row per logical host session.  Host adapters
may submit the same cumulative session evidence more than once; the recorder
merges advances under an OS lock and atomically replaces the materialized file.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.agent_use.policy import POLICY_VERSION

EVENT_SCHEMA_VERSION = "adoption-recorder.event.v1"
LEDGER_SCHEMA_VERSION = 2
FINGERPRINT_VERSION = "hmac-sha256.v1"
_FINGERPRINT_DOMAIN = b"daecore/adoption-ledger/session-id/v1\x00"
_RECOVERY_KEY_DOMAIN = b"daecore/adoption-ledger/v1-recovery-key/v1\x00"
_RECOVERY_AAD = b"daecore/adoption-ledger/v1-recovery/v1"
_RECOVERY_MAGIC = b"DAECORE-ADOPTION-V1-RECOVERY\x00"
_MAX_RETAINED_SESSIONS = 200
_MAX_COUNTER = 10_000_000
_MAX_FINDINGS = 32
_HOST_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_FINDING_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")

_COUNTER_FIELDS = (
    "brief_calls",
    "history_calls",
    "decision_calls",
    "constraint_calls",
    "mechanism_calls",
    "procedure_calls",
    "risk_calls",
    "timeline_calls",
    "memory_recall_calls",
    "remember_calls",
    "annotate_calls",
    "supersede_calls",
    "merge_calls",
    "revert_calls",
    "lifecycle_action_with_prior_daecore_context_call_count",
    "lifecycle_action_without_prior_daecore_context_call_count",
)


class AdoptionLedgerError(RuntimeError):
    """Base class for bounded adoption-ledger failures."""


class AdoptionLedgerIntegrityError(AdoptionLedgerError):
    """Raised when persisted ledger bytes cannot be safely interpreted."""


class AdoptionLedgerBusyError(AdoptionLedgerError):
    """Raised when another recorder owns the ledger beyond the bounded wait."""


def _parse_timestamp(value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value or len(value) > 40:
        raise AdoptionLedgerIntegrityError("adoption timestamp is invalid")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AdoptionLedgerIntegrityError("adoption timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise AdoptionLedgerIntegrityError("adoption timestamp must include a timezone")
    return (
        parsed.astimezone(dt.UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _counter(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_COUNTER:
        raise AdoptionLedgerIntegrityError(f"adoption counter {name!r} is invalid")
    return value


def _optional_bool(value: object, *, name: str) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    raise AdoptionLedgerIntegrityError(f"adoption field {name!r} is invalid")


def _findings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > _MAX_FINDINGS:
        raise AdoptionLedgerIntegrityError("adoption finding codes are invalid")
    if any(not isinstance(item, str) or not _FINDING_RE.fullmatch(item) for item in value):
        raise AdoptionLedgerIntegrityError("adoption finding codes are invalid")
    return tuple(sorted(set(value)))


def _validated_shared_fields(value: dict[str, object]) -> dict[str, Any]:
    host = value["host_adapter"]
    if not isinstance(host, str) or not _HOST_RE.fullmatch(host):
        raise AdoptionLedgerIntegrityError("adoption host adapter is invalid")
    substantive = value["substantive"]
    if not isinstance(substantive, bool):
        raise AdoptionLedgerIntegrityError("adoption substantive flag is invalid")
    fields: dict[str, Any] = {
        "host_adapter": host,
        "started_at": _parse_timestamp(value["started_at"], optional=True),
        "ended_at": _parse_timestamp(value["ended_at"]),
        "substantive": substantive,
        "first_daecore_context_call_before_first_material_action": _optional_bool(
            value["first_daecore_context_call_before_first_material_action"],
            name="first_daecore_context_call_before_first_material_action",
        ),
        "finding_codes": _findings(value["finding_codes"]),
    }
    for name in _COUNTER_FIELDS:
        fields[name] = _counter(value[name], name=name)
    return fields


@dataclasses.dataclass(frozen=True)
class AdoptionEvent:
    """Validated content-free event received from a host adapter."""

    schema_version: str
    policy_version: str
    host_adapter: str
    raw_session_id: str
    started_at: str | None
    ended_at: str
    substantive: bool
    brief_calls: int
    history_calls: int
    decision_calls: int
    constraint_calls: int
    mechanism_calls: int
    procedure_calls: int
    risk_calls: int
    timeline_calls: int
    memory_recall_calls: int
    remember_calls: int
    annotate_calls: int
    supersede_calls: int
    merge_calls: int
    revert_calls: int
    first_daecore_context_call_before_first_material_action: bool | None
    lifecycle_action_with_prior_daecore_context_call_count: int
    lifecycle_action_without_prior_daecore_context_call_count: int
    finding_codes: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: object) -> AdoptionEvent:
        if not isinstance(value, dict):
            raise AdoptionLedgerIntegrityError("adoption event must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected:
            raise AdoptionLedgerIntegrityError("adoption event fields do not match the schema")
        if value["schema_version"] != EVENT_SCHEMA_VERSION:
            raise AdoptionLedgerIntegrityError("adoption event schema version is unsupported")
        if value["policy_version"] != POLICY_VERSION:
            raise AdoptionLedgerIntegrityError("adoption policy version is unsupported")
        raw_id = value["raw_session_id"]
        if not isinstance(raw_id, str) or not raw_id or len(raw_id) > 512:
            raise AdoptionLedgerIntegrityError("adoption session identity is unavailable")
        try:
            raw_id.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise AdoptionLedgerIntegrityError(
                "adoption session identity is invalid"
            ) from exc
        kwargs: dict[str, Any] = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
            "raw_session_id": raw_id,
            **_validated_shared_fields(value),
        }
        return cls(**kwargs)


@dataclasses.dataclass(frozen=True)
class AdoptionRow:
    """One retained logical session in the materialized ledger."""

    schema_version: int
    fingerprint_version: str
    policy_version: str
    host_adapter: str
    session_id_hash: str
    started_at: str | None
    ended_at: str
    substantive: bool
    brief_calls: int
    history_calls: int
    decision_calls: int
    constraint_calls: int
    mechanism_calls: int
    procedure_calls: int
    risk_calls: int
    timeline_calls: int
    memory_recall_calls: int
    remember_calls: int
    annotate_calls: int
    supersede_calls: int
    merge_calls: int
    revert_calls: int
    first_daecore_context_call_before_first_material_action: bool | None
    lifecycle_action_with_prior_daecore_context_call_count: int
    lifecycle_action_without_prior_daecore_context_call_count: int
    finding_codes: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: object) -> AdoptionRow:
        if not isinstance(value, dict):
            raise AdoptionLedgerIntegrityError("adoption ledger row must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected:
            raise AdoptionLedgerIntegrityError("adoption ledger row fields do not match schema v2")
        if value["schema_version"] != LEDGER_SCHEMA_VERSION:
            raise AdoptionLedgerIntegrityError("adoption ledger schema version is unsupported")
        if value["fingerprint_version"] != FINGERPRINT_VERSION:
            raise AdoptionLedgerIntegrityError("adoption fingerprint version is unsupported")
        if value["policy_version"] != POLICY_VERSION:
            raise AdoptionLedgerIntegrityError("adoption policy version is unsupported")
        digest = value["session_id_hash"]
        if not isinstance(digest, str) or len(digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise AdoptionLedgerIntegrityError("adoption session fingerprint is invalid")
        kwargs: dict[str, Any] = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "fingerprint_version": FINGERPRINT_VERSION,
            "policy_version": POLICY_VERSION,
            "session_id_hash": digest,
            **_validated_shared_fields(value),
        }
        return cls(**kwargs)

    def as_mapping(self) -> dict[str, object]:
        payload = dataclasses.asdict(self)
        payload["finding_codes"] = list(self.finding_codes)
        return payload


@dataclasses.dataclass(frozen=True)
class AdoptionRecordResult:
    disposition: Literal["inserted", "updated", "unchanged"]
    retained_sessions: int


@dataclasses.dataclass(frozen=True)
class AdoptionSummary:
    distinct_sessions: int
    substantive_sessions: int
    sessions_with_context_before_material_action: int
    lifecycle_actions_with_context: int
    lifecycle_actions_without_context: int


def fingerprint_session_id(host_adapter: str, raw_session_id: str, fingerprint_key: bytes) -> str:
    """Return the versioned, domain-separated logical-session fingerprint."""
    if len(fingerprint_key) < 32:
        raise ValueError("adoption fingerprint key must contain at least 32 bytes")
    if not _HOST_RE.fullmatch(host_adapter) or not raw_session_id or len(raw_session_id) > 512:
        raise ValueError("adoption session identity is invalid")
    try:
        encoded_session_id = raw_session_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("adoption session identity is invalid") from exc
    message = _FINGERPRINT_DOMAIN + host_adapter.encode("ascii") + b"\x00" + encoded_session_id
    return hmac.new(fingerprint_key, message, hashlib.sha256).hexdigest()


def resolve_installation_adoption_key() -> bytes:
    """Resolve the existing installation key and derive the adoption domain.

    This path is get-only. Reading adoption evidence must not provision key
    material or mutate the content store.
    """
    from daecore.security.keys import derive_adoption_key
    from daecore.security.sqlcipher_keystore import resolve_key

    verdict = resolve_key(
        encryption_required=False,
        create=False,
        existing_store=True,
    )
    if verdict.key is None:
        raise AdoptionLedgerError("installation key is unavailable")
    return derive_adoption_key(verdict.key)


def _row_from_event(event: AdoptionEvent, fingerprint_key: bytes) -> AdoptionRow:
    values = {
        field.name: getattr(event, field.name)
        for field in dataclasses.fields(AdoptionEvent)
        if field.name not in {"schema_version", "raw_session_id"}
    }
    return AdoptionRow(
        schema_version=LEDGER_SCHEMA_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        session_id_hash=fingerprint_session_id(event.host_adapter, event.raw_session_id, fingerprint_key),
        **values,
    )


def _merge_optional_bool(left: bool | None, right: bool | None) -> bool | None:
    if left is False or right is False:
        return False
    if left is True or right is True:
        return True
    return None


def _merge_rows(current: AdoptionRow, incoming: AdoptionRow) -> AdoptionRow:
    if (current.host_adapter, current.session_id_hash) != (incoming.host_adapter, incoming.session_id_hash):
        raise ValueError("cannot merge different adoption sessions")
    updates: dict[str, object] = {
        "ended_at": max(current.ended_at, incoming.ended_at),
        "substantive": current.substantive or incoming.substantive,
        "first_daecore_context_call_before_first_material_action": _merge_optional_bool(
            current.first_daecore_context_call_before_first_material_action,
            incoming.first_daecore_context_call_before_first_material_action,
        ),
        "finding_codes": tuple(sorted(set(current.finding_codes) | set(incoming.finding_codes))),
    }
    starts = [value for value in (current.started_at, incoming.started_at) if value is not None]
    updates["started_at"] = min(starts) if starts else None
    for name in _COUNTER_FIELDS:
        updates[name] = max(getattr(current, name), getattr(incoming, name))
    return dataclasses.replace(current, **updates)


def _parse_json_lines(payload: bytes) -> list[object]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AdoptionLedgerIntegrityError("adoption ledger is not valid UTF-8") from exc
    rows: list[object] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, RecursionError) as exc:
            raise AdoptionLedgerIntegrityError("adoption ledger contains malformed JSON") from exc
    return rows


def _is_legacy(rows: list[object]) -> bool:
    return bool(rows) and all(isinstance(row, dict) and "session_id" in row for row in rows)


def _legacy_rows(rows: list[object], fingerprint_key: bytes) -> list[AdoptionRow]:
    reduced: dict[tuple[str, str], AdoptionRow] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            raise AdoptionLedgerIntegrityError("legacy adoption ledger row is invalid")
        session_id = raw.get("session_id")
        if not isinstance(session_id, str) or not session_id or len(session_id) > 512:
            raise AdoptionLedgerIntegrityError("legacy adoption session identity is invalid")
        timestamp = _parse_timestamp(raw.get("ts"))
        recall = _counter(raw.get("recall_calls", 0), name="recall_calls")
        event = AdoptionEvent.from_mapping(
            {
                "schema_version": EVENT_SCHEMA_VERSION,
                "policy_version": POLICY_VERSION,
                "host_adapter": "claude-code-legacy",
                "raw_session_id": session_id,
                "started_at": None,
                "ended_at": timestamp,
                "substantive": bool(raw.get("total_tool_calls", 0) or raw.get("edits", 0)),
                "brief_calls": _counter(raw.get("brief_calls", 0), name="brief_calls"),
                "history_calls": 0,
                "decision_calls": 0,
                "constraint_calls": 0,
                "mechanism_calls": 0,
                "procedure_calls": 0,
                "risk_calls": 0,
                "timeline_calls": 0,
                "memory_recall_calls": recall,
                "remember_calls": _counter(raw.get("remember_calls", 0), name="remember_calls"),
                "annotate_calls": 0,
                "supersede_calls": 0,
                "merge_calls": 0,
                "revert_calls": 0,
                "first_daecore_context_call_before_first_material_action": None,
                "lifecycle_action_with_prior_daecore_context_call_count": 0,
                "lifecycle_action_without_prior_daecore_context_call_count": 0,
                "finding_codes": [],
            }
        )
        candidate = _row_from_event(event, fingerprint_key)
        key = (candidate.host_adapter, candidate.session_id_hash)
        reduced[key] = _merge_rows(reduced[key], candidate) if key in reduced else candidate
    return list(reduced.values())


def _read_rows_and_legacy_payload(path: Path, fingerprint_key: bytes) -> tuple[list[AdoptionRow], bytes | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return [], None
    except OSError as exc:
        raise AdoptionLedgerIntegrityError("adoption ledger could not be read") from exc
    parsed = _parse_json_lines(payload)
    if not parsed:
        return [], None
    if _is_legacy(parsed):
        return _legacy_rows(parsed, fingerprint_key), payload
    try:
        rows = [AdoptionRow.from_mapping(row) for row in parsed]
    except AdoptionLedgerIntegrityError:
        raise
    keys = [(row.host_adapter, row.session_id_hash) for row in rows]
    if len(keys) != len(set(keys)):
        raise AdoptionLedgerIntegrityError("adoption ledger contains duplicate session rows")
    return rows, None


def read_adoption_rows(path: Path, *, fingerprint_key: bytes) -> list[AdoptionRow]:
    """Read validated v2 rows, reducing a legacy file in memory when needed."""
    rows, _legacy = _read_rows_and_legacy_payload(path, fingerprint_key)
    return sorted(rows, key=lambda row: (row.ended_at, row.session_id_hash))


def _serialize_rows(rows: list[AdoptionRow]) -> bytes:
    return b"".join(
        json.dumps(row.as_mapping(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8") + b"\n"
        for row in rows
    )


def _write_legacy_recovery(path: Path, payload: bytes, key: bytes) -> None:
    if path.exists():
        return
    recovery_key = hmac.new(key, _RECOVERY_KEY_DOMAIN, hashlib.sha256).digest()
    nonce = os.urandom(12)
    sealed = _RECOVERY_MAGIC + nonce + AESGCM(recovery_key).encrypt(nonce, payload, _RECOVERY_AAD)
    if not atomic_write_bytes(path, sealed):
        raise AdoptionLedgerError("legacy adoption recovery copy could not be published")


@contextlib.contextmanager
def _held_ledger_lock(path: Path, *, timeout_sec: float):
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while True:
        context = acquire_exclusive(path)
        try:
            context.__enter__()
        except LockHeldError:
            if time.monotonic() >= deadline:
                raise AdoptionLedgerBusyError("adoption ledger is busy") from None
            time.sleep(0.02)
            continue
        try:
            yield
        finally:
            context.__exit__(None, None, None)
        return


def record_adoption_event(
    event: AdoptionEvent,
    *,
    fingerprint_key: bytes,
    home_root: Path,
    lock_timeout_sec: float = 1.0,
) -> AdoptionRecordResult:
    """Materialize one validated session event under the ledger lock."""
    home_root.mkdir(parents=True, exist_ok=True)
    ledger = home_root / "adoption-ledger.jsonl"
    lock = home_root / "adoption-ledger.lock"
    incoming = _row_from_event(event, fingerprint_key)
    with _held_ledger_lock(lock, timeout_sec=lock_timeout_sec):
        rows, legacy_payload = _read_rows_and_legacy_payload(ledger, fingerprint_key)
        if legacy_payload is not None:
            _write_legacy_recovery(home_root / "adoption-ledger.v1-recovery.enc", legacy_payload, fingerprint_key)
        indexed = {(row.host_adapter, row.session_id_hash): row for row in rows}
        key = (incoming.host_adapter, incoming.session_id_hash)
        if key not in indexed:
            disposition: Literal["inserted", "updated", "unchanged"] = "inserted"
            indexed[key] = incoming
        else:
            merged = _merge_rows(indexed[key], incoming)
            disposition = "unchanged" if merged == indexed[key] else "updated"
            indexed[key] = merged
        retained = sorted(indexed.values(), key=lambda row: (row.ended_at, row.session_id_hash))[-_MAX_RETAINED_SESSIONS:]
        if disposition != "unchanged" or legacy_payload is not None:
            if not atomic_write_bytes(ledger, _serialize_rows(retained)):
                raise AdoptionLedgerError("adoption ledger could not be published")
        return AdoptionRecordResult(disposition=disposition, retained_sessions=len(retained))


def read_adoption_summary(path: Path, *, fingerprint_key: bytes) -> AdoptionSummary:
    rows = read_adoption_rows(path, fingerprint_key=fingerprint_key)
    return AdoptionSummary(
        distinct_sessions=len(rows),
        substantive_sessions=sum(row.substantive for row in rows),
        sessions_with_context_before_material_action=sum(
            row.first_daecore_context_call_before_first_material_action is True for row in rows
        ),
        lifecycle_actions_with_context=sum(
            row.lifecycle_action_with_prior_daecore_context_call_count for row in rows
        ),
        lifecycle_actions_without_context=sum(
            row.lifecycle_action_without_prior_daecore_context_call_count for row in rows
        ),
    )


__all__ = [
    "EVENT_SCHEMA_VERSION",
    "FINGERPRINT_VERSION",
    "LEDGER_SCHEMA_VERSION",
    "POLICY_VERSION",
    "AdoptionEvent",
    "AdoptionLedgerBusyError",
    "AdoptionLedgerError",
    "AdoptionLedgerIntegrityError",
    "AdoptionRecordResult",
    "AdoptionRow",
    "AdoptionSummary",
    "fingerprint_session_id",
    "read_adoption_rows",
    "read_adoption_summary",
    "record_adoption_event",
    "resolve_installation_adoption_key",
]
