"""Hidden host-adapter bridge for AgentUse V3 conversation binding."""

from __future__ import annotations

import datetime as dt
import json
import sys
from collections.abc import Mapping
from typing import BinaryIO, TextIO

from daecore.agent_use.binding import (
    BindSnapshot,
    ConversationBindRequest,
    ReceiptOrientationRef,
    ReceiptStateError,
    bind_conversation,
    conversation_handoff_token,
    find_conversation_receipt,
    prepare_receipt_identity,
    record_conversation_handoff,
)
from daecore.agent_use.orientation import (
    CapturedOrientation,
    OrientationRefStaleError,
    build_orientation_capsule,
    capture_structured_orientation,
    rehydrate_structured_orientation,
    resolve_orientation_scope,
)
from daecore.cli import exit_codes
from daecore.paths import home

RESULT_SCHEMA_VERSION = "conversation-bind.result.v1"
HANDOFF_ACK_SCHEMA_VERSION = "conversation-bind.handoff.v1"
HANDOFF_RESULT_SCHEMA_VERSION = "conversation-bind.handoff-result.v1"
MAX_STDIN_BYTES = 65_536
MAX_RESULT_BYTES = 24_576


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _resolve_receipt_key() -> bytes:
    from daecore.security.keys import derive_context_receipt_key
    from daecore.security.sqlcipher_keystore import resolve_key

    verdict = resolve_key(
        encryption_required=False,
        create=False,
        existing_store=True,
    )
    if verdict.key is None:
        raise ReceiptStateError("installation key is unavailable")
    return derive_context_receipt_key(verdict.key)


def _emit(stdout: TextIO, payload: Mapping[str, object]) -> bool:
    """Write one result line; False when the stream is unwritable.

    The bridge is spawned by host adapters, so its stdout can be a closed
    pipe or an invalid console handle (a ``pythonw`` parent, a torn-down
    host). A dead stream makes delivery impossible — that is an exit-code
    outcome, never a traceback into the CLI crash log. ``ValueError`` covers
    writes to an already-closed stream object; the flush runs here so the
    failure surfaces now instead of as interpreter-shutdown noise.
    """
    encoded = (
        json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    )
    if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
        encoded = json.dumps(
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "ok": False,
                "code": "result-too-large",
            },
            sort_keys=True,
            separators=(",", ":"),
        ) + "\n"
    try:
        stdout.write(encoded)
        stdout.flush()
    except (OSError, ValueError):
        return False
    return True


def _emit_result(
    stdout: TextIO, payload: Mapping[str, object], *, exit_code: int,
) -> int:
    """Emit, translating an unwritable stream into a failure exit.

    A lost payload must not exit 0: the spawning adapter reads stdout, and a
    clean exit with nothing delivered would read as a delivered result.
    """
    if not _emit(stdout, payload):
        return exit_codes.FAILED
    return exit_code


def _delivery_mode(request: ConversationBindRequest) -> str:
    if request.host_adapter_id in {"claude-code", "codex-cli"} and (
        "session_seed_context" in request.declared_delivery_capabilities
    ):
        return "additional_context"
    return "fallback_available"


def _render_capsule(
    captured: CapturedOrientation,
    *,
    receipt_id: str,
    extra_degradations: tuple[str, ...] = (),
):
    return build_orientation_capsule(
        captured.items,
        receipt_id=receipt_id,
        workspace_ref=captured.workspace_ref,
        served_generation=captured.served_generation,
        generation_token=captured.generation_token,
        degradation_codes=tuple(
            sorted({*captured.degradation_codes, *extra_degradations})
        ),
    )


def _degraded_payload(
    captured: CapturedOrientation,
    *,
    codes: tuple[str, ...],
) -> dict[str, object]:
    capsule = _render_capsule(
        captured,
        receipt_id="receipt-unavailable",
        extra_degradations=codes,
    )
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "ok": True,
        "status": "degraded",
        "receipt_id": None,
        "workspace_ref": captured.workspace_ref,
        "served_generation": captured.served_generation,
        "generation_token": captured.generation_token,
        "orientation_digest": capsule.orientation_digest,
        "delivery_mode": "fallback_available",
        "degradation_codes": sorted(
            {*captured.degradation_codes, *codes}
        ),
        "capsule": capsule.rendered,
        "retained_receipts": None,
    }


def _unavailable_payload(*codes: str) -> dict[str, object]:
    """Return a content-free degradation when no capsule can be built."""

    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "ok": True,
        "status": "degraded",
        "receipt_id": None,
        "degradation_codes": list(codes),
        "capsule": None,
    }


def _handoff_ack_payload(
    value: object,
    *,
    stdout: TextIO,
) -> int:
    expected = {
        "schema_version",
        "receipt_id",
        "orientation_digest",
        "host_adapter_id",
        "handoff_status",
        "handoff_token",
        "observed_at",
    }
    try:
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("invalid handoff acknowledgement")
        key = _resolve_receipt_key()
        receipt = record_conversation_handoff(
            receipt_id=value["receipt_id"],
            orientation_digest=value["orientation_digest"],
            host_adapter_id=value["host_adapter_id"],
            handoff_status=value["handoff_status"],
            handoff_token=value["handoff_token"],
            fingerprint_key=key,
            home_root=home(),
            observed_at=value["observed_at"],
        )
    except Exception:  # noqa: BLE001 — acknowledgement errors stay content-free
        return _emit_result(
            stdout,
            {
                "schema_version": HANDOFF_RESULT_SCHEMA_VERSION,
                "ok": False,
                "code": "handoff-not-recorded",
            },
            exit_code=exit_codes.FAILED,
        )
    return _emit_result(
        stdout,
        {
            "schema_version": HANDOFF_RESULT_SCHEMA_VERSION,
            "ok": True,
            "handoff_status": receipt.last_handoff_status,
        },
        exit_code=exit_codes.OK,
    )


def bind_payload(payload: bytes, *, stdout: TextIO | None = None) -> int:
    """Bind one bounded stdin request without echoing identity or paths."""

    stream = sys.stdout if stdout is None else stdout
    try:
        if len(payload) > MAX_STDIN_BYTES:
            raise ValueError("oversize")
        decoded = json.loads(payload.decode("utf-8"))
        if (
            isinstance(decoded, dict)
            and decoded.get("schema_version") == HANDOFF_ACK_SCHEMA_VERSION
        ):
            return _handoff_ack_payload(decoded, stdout=stream)
        request = ConversationBindRequest.from_mapping(decoded)
    except Exception:  # noqa: BLE001 — error output must remain content-free
        return _emit_result(
            stream,
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "ok": False,
                "code": "invalid-request",
            },
            exit_code=exit_codes.FAILED,
        )

    if request.raw_host_session_id is None:
        try:
            captured = capture_structured_orientation(request.request_cwd)
        except Exception:  # noqa: BLE001 — host startup remains fail-soft
            return _emit_result(
                stream,
                _unavailable_payload("orientation-unavailable"),
                exit_code=exit_codes.OK,
            )
        return _emit_result(
            stream,
            _degraded_payload(captured, codes=("session-identity-unavailable",)),
            exit_code=exit_codes.OK,
        )

    try:
        key = _resolve_receipt_key()
    except Exception:  # noqa: BLE001 — never stringify key/session failures
        try:
            captured = capture_structured_orientation(request.request_cwd)
        except Exception:  # noqa: BLE001 — no key and no orientation
            return _emit_result(
                stream,
                _unavailable_payload(
                    "orientation-unavailable",
                    "receipt-key-unavailable",
                ),
                exit_code=exit_codes.OK,
            )
        return _emit_result(
            stream,
            _degraded_payload(captured, codes=("receipt-key-unavailable",)),
            exit_code=exit_codes.OK,
        )

    capture_started_at = _now_utc()
    captured: CapturedOrientation | None = None
    state_path = home() / "conversation-receipts.jsonl"
    if state_path.exists():
        try:
            scope = resolve_orientation_scope(request.request_cwd)
            prior = find_conversation_receipt(
                request,
                workspace_ref=scope.workspace_ref,
                fingerprint_key=key,
                home_root=home(),
            )
            if (
                prior is not None
                and prior.adapter_contract_version
                == request.adapter_contract_version
                and prior.served_generation == scope.served_generation
                and prior.generation_token == scope.generation_token
            ):
                captured = rehydrate_structured_orientation(
                    request.request_cwd,
                    prior.orientation_refs,
                    scope=scope,
                    degradation_codes=prior.degradation_codes,
                )
        except OrientationRefStaleError:
            captured = None
        except Exception:  # noqa: BLE001 — authoritative bind below reports state failure
            captured = None
    if captured is None:
        try:
            captured = capture_structured_orientation(request.request_cwd)
        except Exception:  # noqa: BLE001 — host startup remains fail-soft
            return _emit_result(
                stream,
                _unavailable_payload("orientation-unavailable"),
                exit_code=exit_codes.OK,
            )

    try:
        prepared = prepare_receipt_identity(
            request,
            workspace_ref=captured.workspace_ref,
            fingerprint_key=key,
        )
        capsule = _render_capsule(captured, receipt_id=prepared.receipt_id)
        orientation_refs = tuple(
            ReceiptOrientationRef(item.evidence_ref, item.revision)
            for item in capsule.selected_refs
        )
        snapshot = BindSnapshot(
            workspace_ref=captured.workspace_ref,
            served_generation=captured.served_generation,
            generation_token=captured.generation_token,
            orientation_refs=orientation_refs,
            orientation_digest=capsule.orientation_digest,
            delivery_mode=_delivery_mode(request),
            degradation_codes=captured.degradation_codes,
            captured_at=capture_started_at,
        )
        result = bind_conversation(
            request,
            snapshot,
            fingerprint_key=key,
            home_root=home(),
            observed_at=_now_utc(),
        )
    except Exception:  # noqa: BLE001 — never leak state/session details
        return _emit_result(
            stream,
            _degraded_payload(captured, codes=("receipt-state-unavailable",)),
            exit_code=exit_codes.OK,
        )

    if not result.snapshot_accepted:
        return _emit_result(
            stream,
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "ok": True,
                "status": "degraded",
                "receipt_id": result.receipt.receipt_id,
                "workspace_ref": result.receipt.workspace_ref,
                "served_generation": result.receipt.served_generation,
                "generation_token": result.receipt.generation_token,
                "orientation_digest": result.receipt.orientation_digest,
                "delivery_mode": result.receipt.delivery_mode,
                "degradation_codes": [
                    *result.receipt.degradation_codes,
                    "stale-snapshot-ignored",
                ],
                "capsule": None,
                "retained_receipts": result.retained_receipts,
            },
            exit_code=exit_codes.OK,
        )

    release_notice = None
    if result.status == "fresh":
        try:
            from daecore.daemon.update import agent_release_notice

            release_notice = agent_release_notice()
        except Exception:  # noqa: BLE001 - host context binding stays fail-soft
            release_notice = None

    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "ok": True,
        "status": result.status,
        "receipt_id": result.receipt.receipt_id,
        "workspace_ref": result.receipt.workspace_ref,
        "served_generation": result.receipt.served_generation,
        "generation_token": result.receipt.generation_token,
        "orientation_digest": result.receipt.orientation_digest,
        "delivery_mode": result.receipt.delivery_mode,
        "degradation_codes": list(result.receipt.degradation_codes),
        "capsule": capsule.rendered,
        "handoff_token": conversation_handoff_token(
            result.receipt.receipt_id,
            result.receipt.orientation_digest,
            result.receipt.host_adapter_id,
            key,
        ),
        "retained_receipts": result.retained_receipts,
    }
    if release_notice is not None:
        payload["release_notice"] = release_notice
    return _emit_result(
        stream,
        payload,
        exit_code=exit_codes.OK,
    )


def _stdin_bytes(stdin: BinaryIO) -> bytes:
    return stdin.read(MAX_STDIN_BYTES + 1)


def cmd_context_bind(_args) -> int:
    return bind_payload(_stdin_bytes(sys.stdin.buffer))


__all__ = [
    "MAX_RESULT_BYTES",
    "MAX_STDIN_BYTES",
    "HANDOFF_ACK_SCHEMA_VERSION",
    "HANDOFF_RESULT_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION",
    "bind_payload",
    "cmd_context_bind",
]
