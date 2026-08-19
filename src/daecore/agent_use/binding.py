"""Content-free conversation receipt state for AgentUse V3."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.agent_use.policy import POLICY_VERSION as AGENT_USE_POLICY_VERSION

BIND_REQUEST_SCHEMA_VERSION = "conversation-bind.request.v1"
RECEIPT_SCHEMA_VERSION = 1
# The policy module owns the identity; a second literal here is how the two
# drifted apart the last time the policy was revised. A receipt or bind
# request naming a different policy is refused, so a stale one re-establishes
# orientation rather than binding under instructions that no longer exist.
POLICY_ID = AGENT_USE_POLICY_VERSION
FINGERPRINT_VERSION = "hmac-sha256.v1"
MAX_RETAINED_RECEIPTS = 200

_SESSION_DOMAIN = b"daecore/conversation-receipt/session-id/v1\x00"
_RECEIPT_DOMAIN = b"daecore/conversation-receipt/id/v1\x00"
_HANDOFF_DOMAIN = b"daecore/conversation-receipt/handoff/v1\x00"
_HOST_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_OPAQUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,255}$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+-]{0,255}$")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_EVENT_KINDS = frozenset({"session_start", "resume", "compaction_reentry"})
_STATUSES = frozenset({"fresh", "reused", "refreshed", "degraded"})
_HANDOFF_STATUSES = frozenset({"handed_off", "failed"})


class ReceiptStateError(RuntimeError):
    """Base class for receipt-state failures."""


class ReceiptStateIntegrityError(ReceiptStateError):
    """Persisted or submitted receipt state is malformed."""


class ReceiptStateBusyError(ReceiptStateError):
    """Another process retained the receipt-state lock beyond the deadline."""


def _timestamp(value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value or len(value) > 40:
        raise ReceiptStateIntegrityError("conversation receipt timestamp is invalid")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReceiptStateIntegrityError("conversation receipt timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise ReceiptStateIntegrityError("conversation receipt timestamp needs a timezone")
    return parsed.astimezone(dt.UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _opaque(value: object, *, name: str, max_bytes: int = 256) -> str:
    if not isinstance(value, str) or not _OPAQUE_RE.fullmatch(value):
        raise ReceiptStateIntegrityError(f"conversation {name} is invalid")
    if len(value.encode("utf-8")) > max_bytes:
        raise ReceiptStateIntegrityError(f"conversation {name} is too long")
    return value


def _host(value: object) -> str:
    if not isinstance(value, str) or not _HOST_RE.fullmatch(value):
        raise ReceiptStateIntegrityError("conversation host adapter is invalid")
    return value


def _revision(value: object) -> str:
    if not isinstance(value, str) or not _REVISION_RE.fullmatch(value):
        raise ReceiptStateIntegrityError("conversation orientation revision is invalid")
    if len(value.encode("utf-8")) > 256:
        raise ReceiptStateIntegrityError("conversation orientation revision is too long")
    return value


@dataclasses.dataclass(frozen=True)
class ConversationBindRequest:
    schema_version: str
    policy_id: str
    host_adapter_id: str
    host_version: str
    adapter_contract_version: str
    raw_host_session_id: str | None
    event_kind: str
    request_cwd: str
    declared_delivery_capabilities: tuple[str, ...]
    created_at: str

    @classmethod
    def from_mapping(cls, value: object) -> ConversationBindRequest:
        if not isinstance(value, dict):
            raise ReceiptStateIntegrityError("conversation bind request must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected:
            raise ReceiptStateIntegrityError("conversation bind request fields do not match the schema")
        if value["schema_version"] != BIND_REQUEST_SCHEMA_VERSION:
            raise ReceiptStateIntegrityError("conversation bind request schema is unsupported")
        if value["policy_id"] != POLICY_ID:
            raise ReceiptStateIntegrityError("conversation bind policy is unsupported")
        raw_session = value["raw_host_session_id"]
        if raw_session in {None, ""}:
            raw_session = None
        elif not isinstance(raw_session, str) or len(raw_session.encode("utf-8")) > 512:
            raise ReceiptStateIntegrityError("conversation session identity is invalid")
        event_kind = value["event_kind"]
        if event_kind not in _EVENT_KINDS:
            raise ReceiptStateIntegrityError("conversation event kind is invalid")
        cwd = value["request_cwd"]
        if not isinstance(cwd, str) or not cwd or len(cwd.encode("utf-8")) > 4096:
            raise ReceiptStateIntegrityError("conversation request cwd is invalid")
        capabilities = value["declared_delivery_capabilities"]
        if not isinstance(capabilities, list | tuple) or len(capabilities) > 16:
            raise ReceiptStateIntegrityError("conversation delivery capabilities are invalid")
        normalized_capabilities = tuple(
            _opaque(capability, name="delivery capability", max_bytes=64)
            for capability in capabilities
        )
        if len(set(normalized_capabilities)) != len(normalized_capabilities):
            raise ReceiptStateIntegrityError("conversation delivery capabilities contain duplicates")
        return cls(
            schema_version=BIND_REQUEST_SCHEMA_VERSION,
            policy_id=POLICY_ID,
            host_adapter_id=_host(value["host_adapter_id"]),
            host_version=_opaque(value["host_version"], name="host version", max_bytes=64),
            adapter_contract_version=_opaque(
                value["adapter_contract_version"], name="adapter contract version", max_bytes=64
            ),
            raw_host_session_id=raw_session,
            event_kind=event_kind,
            request_cwd=cwd,
            declared_delivery_capabilities=normalized_capabilities,
            created_at=_timestamp(value["created_at"]),
        )


@dataclasses.dataclass(frozen=True)
class ReceiptOrientationRef:
    """One content-free, unambiguously encoded selected evidence revision."""

    evidence_ref: str
    revision: str

    def __post_init__(self) -> None:
        _opaque(self.evidence_ref, name="orientation evidence ref")
        _revision(self.revision)

    @classmethod
    def from_mapping(cls, value: object) -> ReceiptOrientationRef:
        if not isinstance(value, dict) or set(value) != {"evidence_ref", "revision"}:
            raise ReceiptStateIntegrityError(
                "conversation orientation ref fields are invalid"
            )
        return cls(
            evidence_ref=_opaque(
                value["evidence_ref"], name="orientation evidence ref"
            ),
            revision=_revision(value["revision"]),
        )

    def as_mapping(self) -> dict[str, str]:
        return {"evidence_ref": self.evidence_ref, "revision": self.revision}


@dataclasses.dataclass(frozen=True)
class BindSnapshot:
    workspace_ref: str
    served_generation: int | None
    generation_token: str | None
    orientation_refs: tuple[ReceiptOrientationRef, ...]
    orientation_digest: str
    delivery_mode: str
    degradation_codes: tuple[str, ...]
    captured_at: str

    def __post_init__(self) -> None:
        _opaque(self.workspace_ref, name="workspace ref", max_bytes=128)
        if self.served_generation is not None and (
            isinstance(self.served_generation, bool)
            or not isinstance(self.served_generation, int)
            or self.served_generation < 0
        ):
            raise ReceiptStateIntegrityError("served generation is invalid")
        if self.generation_token is not None:
            _opaque(self.generation_token, name="generation token")
        if len(self.orientation_refs) > 25:
            raise ReceiptStateIntegrityError("orientation refs exceed the limit")
        if any(not isinstance(ref, ReceiptOrientationRef) for ref in self.orientation_refs):
            raise ReceiptStateIntegrityError("orientation refs are invalid")
        if not _HEX_64_RE.fullmatch(self.orientation_digest):
            raise ReceiptStateIntegrityError("orientation digest is invalid")
        _opaque(self.delivery_mode, name="delivery mode", max_bytes=64)
        for code in self.degradation_codes:
            _opaque(code, name="degradation code", max_bytes=64)
        _timestamp(self.captured_at)


@dataclasses.dataclass(frozen=True)
class ConversationContextReceipt:
    receipt_schema_version: int
    policy_id: str
    receipt_id: str
    host_adapter_id: str
    host_version: str
    adapter_contract_version: str
    fingerprint_version: str
    session_fingerprint: str
    workspace_ref: str
    served_generation: int | None
    generation_token: str | None
    orientation_refs: tuple[ReceiptOrientationRef, ...]
    orientation_digest: str
    delivery_mode: str
    status: Literal["fresh", "reused", "refreshed", "degraded"]
    degradation_codes: tuple[str, ...]
    snapshot_captured_at: str
    handoff_attempt_count: int
    handed_off_count: int
    last_handoff_status: Literal["handed_off", "failed"] | None
    last_handoff_at: str | None
    created_at: str
    refreshed_at: str | None
    last_seen_at: str

    @classmethod
    def from_mapping(cls, value: object) -> ConversationContextReceipt:
        if not isinstance(value, dict):
            raise ReceiptStateIntegrityError("conversation receipt must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected:
            raise ReceiptStateIntegrityError("conversation receipt fields do not match schema v1")
        if value["receipt_schema_version"] != RECEIPT_SCHEMA_VERSION:
            raise ReceiptStateIntegrityError("conversation receipt schema is unsupported")
        if value["policy_id"] != POLICY_ID:
            raise ReceiptStateIntegrityError("conversation receipt policy is unsupported")
        if value["fingerprint_version"] != FINGERPRINT_VERSION:
            raise ReceiptStateIntegrityError("conversation receipt fingerprint is unsupported")
        fingerprint = value["session_fingerprint"]
        digest = value["orientation_digest"]
        if not isinstance(fingerprint, str) or not _HEX_64_RE.fullmatch(fingerprint):
            raise ReceiptStateIntegrityError("conversation session fingerprint is invalid")
        if not isinstance(digest, str) or not _HEX_64_RE.fullmatch(digest):
            raise ReceiptStateIntegrityError("conversation orientation digest is invalid")
        status = value["status"]
        if status not in _STATUSES:
            raise ReceiptStateIntegrityError("conversation receipt status is invalid")
        last_handoff_status = value["last_handoff_status"]
        if last_handoff_status is not None and last_handoff_status not in _HANDOFF_STATUSES:
            raise ReceiptStateIntegrityError("conversation handoff status is invalid")
        handoff_attempt_count = value["handoff_attempt_count"]
        handed_off_count = value["handed_off_count"]
        if (
            isinstance(handoff_attempt_count, bool)
            or not isinstance(handoff_attempt_count, int)
            or handoff_attempt_count < 0
            or isinstance(handed_off_count, bool)
            or not isinstance(handed_off_count, int)
            or handed_off_count < 0
            or handed_off_count > handoff_attempt_count
        ):
            raise ReceiptStateIntegrityError("conversation handoff counters are invalid")
        generation = value["served_generation"]
        if generation is not None and (
            isinstance(generation, bool) or not isinstance(generation, int) or generation < 0
        ):
            raise ReceiptStateIntegrityError("conversation served generation is invalid")
        refs = value["orientation_refs"]
        codes = value["degradation_codes"]
        if not isinstance(refs, list) or len(refs) > 25:
            raise ReceiptStateIntegrityError("conversation orientation refs are invalid")
        if not isinstance(codes, list) or len(codes) > 16:
            raise ReceiptStateIntegrityError("conversation degradation codes are invalid")
        return cls(
            receipt_schema_version=RECEIPT_SCHEMA_VERSION,
            policy_id=POLICY_ID,
            receipt_id=_opaque(value["receipt_id"], name="receipt id"),
            host_adapter_id=_host(value["host_adapter_id"]),
            host_version=_opaque(value["host_version"], name="host version", max_bytes=64),
            adapter_contract_version=_opaque(
                value["adapter_contract_version"], name="adapter contract version", max_bytes=64
            ),
            fingerprint_version=FINGERPRINT_VERSION,
            session_fingerprint=fingerprint,
            workspace_ref=_opaque(value["workspace_ref"], name="workspace ref", max_bytes=128),
            served_generation=generation,
            generation_token=(
                None
                if value["generation_token"] is None
                else _opaque(value["generation_token"], name="generation token")
            ),
            orientation_refs=tuple(ReceiptOrientationRef.from_mapping(ref) for ref in refs),
            orientation_digest=digest,
            delivery_mode=_opaque(value["delivery_mode"], name="delivery mode", max_bytes=64),
            status=status,
            degradation_codes=tuple(
                _opaque(code, name="degradation code", max_bytes=64) for code in codes
            ),
            snapshot_captured_at=_timestamp(value["snapshot_captured_at"]),
            handoff_attempt_count=handoff_attempt_count,
            handed_off_count=handed_off_count,
            last_handoff_status=last_handoff_status,
            last_handoff_at=_timestamp(value["last_handoff_at"], optional=True),
            created_at=_timestamp(value["created_at"]),
            refreshed_at=_timestamp(value["refreshed_at"], optional=True),
            last_seen_at=_timestamp(value["last_seen_at"]),
        )

    def as_mapping(self) -> dict[str, object]:
        payload = dataclasses.asdict(self)
        payload["orientation_refs"] = [ref.as_mapping() for ref in self.orientation_refs]
        payload["degradation_codes"] = list(self.degradation_codes)
        return payload


@dataclasses.dataclass(frozen=True)
class ConversationBindResult:
    status: Literal["fresh", "reused", "refreshed", "degraded"]
    receipt: ConversationContextReceipt
    retained_receipts: int
    snapshot_accepted: bool


@dataclasses.dataclass(frozen=True)
class PreparedReceiptIdentity:
    """Content-free identity available before capsule rendering."""

    receipt_id: str
    session_fingerprint: str


def fingerprint_host_session(host_adapter_id: str, raw_session_id: str, key: bytes) -> str:
    if len(key) < 32:
        raise ValueError("conversation fingerprint key must contain at least 32 bytes")
    host = _host(host_adapter_id)
    if not isinstance(raw_session_id, str) or not raw_session_id or len(raw_session_id.encode("utf-8")) > 512:
        raise ValueError("conversation session identity is invalid")
    message = _SESSION_DOMAIN + host.encode("ascii") + b"\x00" + raw_session_id.encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def _receipt_id(
    *, policy_id: str, host: str, fingerprint: str, workspace_ref: str, key: bytes
) -> str:
    message = "\x00".join((policy_id, host, fingerprint, workspace_ref)).encode("utf-8")
    digest = hmac.new(key, _RECEIPT_DOMAIN + message, hashlib.sha256).hexdigest()
    return f"ccr_{digest[:40]}"


def conversation_handoff_token(
    receipt_id: str,
    orientation_digest: str,
    host_adapter_id: str,
    key: bytes,
) -> str:
    """Mint a content-free adapter acknowledgement token for one capsule."""

    if len(key) < 32:
        raise ValueError("conversation handoff key must contain at least 32 bytes")
    receipt = _opaque(receipt_id, name="receipt id")
    host = _host(host_adapter_id)
    if not _HEX_64_RE.fullmatch(orientation_digest):
        raise ReceiptStateIntegrityError("conversation orientation digest is invalid")
    message = "\x00".join((receipt, orientation_digest, host)).encode("utf-8")
    return hmac.new(key, _HANDOFF_DOMAIN + message, hashlib.sha256).hexdigest()


def prepare_receipt_identity(
    request: ConversationBindRequest,
    *,
    workspace_ref: str,
    fingerprint_key: bytes,
) -> PreparedReceiptIdentity:
    """Prepare the deterministic receipt identity without touching state."""

    workspace = _opaque(workspace_ref, name="workspace ref", max_bytes=128)
    fingerprint = fingerprint_host_session(
        request.host_adapter_id, request.raw_host_session_id, fingerprint_key
    )
    return PreparedReceiptIdentity(
        receipt_id=_receipt_id(
            policy_id=request.policy_id,
            host=request.host_adapter_id,
            fingerprint=fingerprint,
            workspace_ref=workspace,
            key=fingerprint_key,
        ),
        session_fingerprint=fingerprint,
    )


def _serialize(rows: list[ConversationContextReceipt]) -> bytes:
    return b"".join(
        json.dumps(row.as_mapping(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
        for row in rows
    )


def _receipt_sort_key(
    row: ConversationContextReceipt,
) -> tuple[str, str, str, str]:
    return (
        row.last_seen_at,
        row.policy_id,
        row.host_adapter_id,
        row.receipt_id,
    )


def _retain_receipts(
    rows: Iterable[ConversationContextReceipt],
) -> list[ConversationContextReceipt]:
    return sorted(rows, key=_receipt_sort_key)[-MAX_RETAINED_RECEIPTS:]


def read_receipts(path: Path) -> list[ConversationContextReceipt]:
    """Every receipt in this state file that THIS build can use.

    A row stamped with a different policy generation is skipped rather than
    raised on. It is not corruption: the logical key includes ``policy_id``,
    so such a row could never be matched or reused anyway, and retention will
    drop it at the next write. Failing the whole read instead would make one
    upgrade-era line permanently poison the file — every later conversation
    would report unavailable receipt state, with nothing able to prune it.
    Malformed JSON and an unsupported *schema* version stay hard failures:
    those say the file format itself cannot be trusted.
    """
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise ReceiptStateIntegrityError("conversation receipt state could not be read") from exc
    rows: list[ConversationContextReceipt] = []
    for line in payload.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ReceiptStateIntegrityError("conversation receipt state is malformed") from exc
        # Only a row that positively declares a DIFFERENT policy generation is
        # skipped. An absent or non-string `policy_id` is not a foreign
        # receipt, it is a malformed one, and must still fail the read.
        foreign = value.get("policy_id") if isinstance(value, dict) else None
        if isinstance(foreign, str) and foreign != POLICY_ID:
            continue
        rows.append(ConversationContextReceipt.from_mapping(value))
    keys = [(row.policy_id, row.host_adapter_id, row.session_fingerprint, row.workspace_ref) for row in rows]
    if len(keys) != len(set(keys)):
        raise ReceiptStateIntegrityError("conversation receipt state contains duplicate keys")
    return sorted(rows, key=_receipt_sort_key)


def find_conversation_receipt(
    request: ConversationBindRequest,
    *,
    workspace_ref: str,
    fingerprint_key: bytes,
    home_root: Path,
    lock_timeout_sec: float = 1.0,
) -> ConversationContextReceipt | None:
    """Read one existing logical receipt before any broad orientation browse."""

    prepared = prepare_receipt_identity(
        request,
        workspace_ref=workspace_ref,
        fingerprint_key=fingerprint_key,
    )
    home_root.mkdir(parents=True, exist_ok=True)
    state_path = home_root / "conversation-receipts.jsonl"
    lock_path = home_root / "conversation-receipts.lock"
    with _held_receipt_lock(lock_path, timeout_sec=lock_timeout_sec):
        rows = read_receipts(state_path)
    logical_key = (
        request.policy_id,
        request.host_adapter_id,
        prepared.session_fingerprint,
        workspace_ref,
    )
    return next(
        (
            row
            for row in rows
            if (
                row.policy_id,
                row.host_adapter_id,
                row.session_fingerprint,
                row.workspace_ref,
            )
            == logical_key
        ),
        None,
    )


def record_conversation_handoff(
    *,
    receipt_id: str,
    orientation_digest: str,
    host_adapter_id: str,
    handoff_status: str,
    handoff_token: str,
    fingerprint_key: bytes,
    home_root: Path,
    observed_at: str,
    lock_timeout_sec: float = 1.0,
) -> ConversationContextReceipt:
    """Record adapter stdout handoff separately from receipt composition."""

    receipt_id = _opaque(receipt_id, name="receipt id")
    host_adapter_id = _host(host_adapter_id)
    if handoff_status not in _HANDOFF_STATUSES:
        raise ReceiptStateIntegrityError("conversation handoff status is invalid")
    if not isinstance(handoff_token, str) or not _HEX_64_RE.fullmatch(handoff_token):
        raise ReceiptStateIntegrityError("conversation handoff token is invalid")
    expected = conversation_handoff_token(
        receipt_id,
        orientation_digest,
        host_adapter_id,
        fingerprint_key,
    )
    if not hmac.compare_digest(handoff_token, expected):
        raise ReceiptStateIntegrityError("conversation handoff token does not match")
    observed = _timestamp(observed_at)
    state_path = home_root / "conversation-receipts.jsonl"
    lock_path = home_root / "conversation-receipts.lock"
    with _held_receipt_lock(lock_path, timeout_sec=lock_timeout_sec):
        rows = read_receipts(state_path)
        matches = [
            row
            for row in rows
            if row.receipt_id == receipt_id
            and row.host_adapter_id == host_adapter_id
            and row.orientation_digest == orientation_digest
        ]
        if len(matches) != 1:
            raise ReceiptStateIntegrityError("conversation handoff receipt is unavailable")
        prior = matches[0]
        current = dataclasses.replace(
            prior,
            handoff_attempt_count=prior.handoff_attempt_count + 1,
            handed_off_count=(
                prior.handed_off_count + (1 if handoff_status == "handed_off" else 0)
            ),
            last_handoff_status=handoff_status,
            last_handoff_at=observed,
            last_seen_at=max(prior.last_seen_at, observed),
        )
        retained = [current if row.receipt_id == receipt_id else row for row in rows]
        if not atomic_write_bytes(state_path, _serialize(retained)):
            raise ReceiptStateError("conversation handoff state could not be published")
        return current


@contextlib.contextmanager
def _held_receipt_lock(path: Path, *, timeout_sec: float):
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while True:
        try:
            context = acquire_exclusive(path)
            context.__enter__()
        except LockHeldError:
            if time.monotonic() >= deadline:
                raise ReceiptStateBusyError("conversation receipt state is busy") from None
            time.sleep(0.02)
            continue
        try:
            yield
        finally:
            context.__exit__(None, None, None)
        return


def bind_conversation(
    request: ConversationBindRequest,
    snapshot: BindSnapshot,
    *,
    fingerprint_key: bytes,
    home_root: Path,
    observed_at: str,
    lock_timeout_sec: float = 1.0,
) -> ConversationBindResult:
    """Insert, reuse, or refresh one content-free conversation receipt."""

    observed = _timestamp(observed_at)
    captured = _timestamp(snapshot.captured_at)
    prepared = prepare_receipt_identity(
        request,
        workspace_ref=snapshot.workspace_ref,
        fingerprint_key=fingerprint_key,
    )
    fingerprint = prepared.session_fingerprint
    receipt_id = prepared.receipt_id
    home_root.mkdir(parents=True, exist_ok=True)
    state_path = home_root / "conversation-receipts.jsonl"
    lock_path = home_root / "conversation-receipts.lock"
    logical_key = (request.policy_id, request.host_adapter_id, fingerprint, snapshot.workspace_ref)

    with _held_receipt_lock(lock_path, timeout_sec=lock_timeout_sec):
        rows = read_receipts(state_path)
        indexed = {
            (row.policy_id, row.host_adapter_id, row.session_fingerprint, row.workspace_ref): row
            for row in rows
        }
        prior = indexed.get(logical_key)
        if prior is None:
            status: Literal["fresh", "reused", "refreshed", "degraded"] = (
                "degraded" if snapshot.degradation_codes else "fresh"
            )
            created_at = observed
            refreshed_at = None
        else:
            changed = any(
                (
                    prior.adapter_contract_version != request.adapter_contract_version,
                    prior.host_version != request.host_version,
                    prior.served_generation != snapshot.served_generation,
                    prior.generation_token != snapshot.generation_token,
                    prior.orientation_refs != snapshot.orientation_refs,
                    prior.orientation_digest != snapshot.orientation_digest,
                    prior.delivery_mode != snapshot.delivery_mode,
                    prior.degradation_codes != snapshot.degradation_codes,
                )
            )
            if changed and captured <= prior.snapshot_captured_at:
                # A delayed bind may finish after a newer snapshot has already
                # committed. Preserve the newer receipt and suppress this
                # caller's capsule; otherwise an old generation/revision can
                # overwrite durable state and be handed to the host.
                last_seen_at = max(observed, prior.last_seen_at)
                current = dataclasses.replace(prior, last_seen_at=last_seen_at)
                indexed[logical_key] = current
                retained = _retain_receipts(indexed.values())
                if not atomic_write_bytes(state_path, _serialize(retained)):
                    raise ReceiptStateError(
                        "conversation receipt state could not be published"
                    )
                return ConversationBindResult(
                    status="degraded",
                    receipt=current,
                    retained_receipts=len(retained),
                    snapshot_accepted=False,
                )
            status = (
                "degraded"
                if snapshot.degradation_codes
                else "refreshed" if changed else "reused"
            )
            created_at = prior.created_at
            refreshed_at = observed if changed else prior.refreshed_at
        handoff_attempt_count = 0 if prior is None else prior.handoff_attempt_count
        handed_off_count = 0 if prior is None else prior.handed_off_count
        last_handoff_status = None if prior is None else prior.last_handoff_status
        last_handoff_at = None if prior is None else prior.last_handoff_at
        last_seen_at = (
            observed
            if prior is None or observed >= prior.last_seen_at
            else prior.last_seen_at
        )
        snapshot_captured_at = (
            captured
            if prior is None
            else max(captured, prior.snapshot_captured_at)
        )
        current = ConversationContextReceipt(
            receipt_schema_version=RECEIPT_SCHEMA_VERSION,
            policy_id=request.policy_id,
            receipt_id=receipt_id,
            host_adapter_id=request.host_adapter_id,
            host_version=request.host_version,
            adapter_contract_version=request.adapter_contract_version,
            fingerprint_version=FINGERPRINT_VERSION,
            session_fingerprint=fingerprint,
            workspace_ref=snapshot.workspace_ref,
            served_generation=snapshot.served_generation,
            generation_token=snapshot.generation_token,
            orientation_refs=snapshot.orientation_refs,
            orientation_digest=snapshot.orientation_digest,
            delivery_mode=snapshot.delivery_mode,
            status=status,
            degradation_codes=snapshot.degradation_codes,
            snapshot_captured_at=snapshot_captured_at,
            handoff_attempt_count=handoff_attempt_count,
            handed_off_count=handed_off_count,
            last_handoff_status=last_handoff_status,
            last_handoff_at=last_handoff_at,
            created_at=created_at,
            refreshed_at=refreshed_at,
            last_seen_at=last_seen_at,
        )
        indexed[logical_key] = current
        retained = _retain_receipts(indexed.values())
        if not atomic_write_bytes(state_path, _serialize(retained)):
            raise ReceiptStateError("conversation receipt state could not be published")
        return ConversationBindResult(
            status=status,
            receipt=current,
            retained_receipts=len(retained),
            snapshot_accepted=True,
        )


__all__ = [
    "BIND_REQUEST_SCHEMA_VERSION",
    "FINGERPRINT_VERSION",
    "MAX_RETAINED_RECEIPTS",
    "POLICY_ID",
    "RECEIPT_SCHEMA_VERSION",
    "BindSnapshot",
    "ConversationBindRequest",
    "ConversationBindResult",
    "ConversationContextReceipt",
    "PreparedReceiptIdentity",
    "ReceiptOrientationRef",
    "ReceiptStateBusyError",
    "ReceiptStateError",
    "ReceiptStateIntegrityError",
    "bind_conversation",
    "conversation_handoff_token",
    "fingerprint_host_session",
    "find_conversation_receipt",
    "prepare_receipt_identity",
    "record_conversation_handoff",
    "read_receipts",
]
