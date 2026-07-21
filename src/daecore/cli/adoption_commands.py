"""Internal host-adapter bridge for adoption evidence."""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import BinaryIO, TextIO

from daecore.agent_use.adoption import (
    AdoptionEvent,
    AdoptionLedgerBusyError,
    AdoptionLedgerError,
    AdoptionLedgerIntegrityError,
    read_adoption_summary,
    record_adoption_event,
    resolve_installation_adoption_key,
)
from daecore.cli import exit_codes
from daecore.paths import home

RESULT_SCHEMA_VERSION = "adoption-recorder.result.v1"
SUMMARY_SCHEMA_VERSION = "adoption-summary.result.v1"
_MAX_STDIN_BYTES = 65_536


def _resolve_adoption_key() -> bytes:
    return resolve_installation_adoption_key()


def _emit(stdout: TextIO, payload: Mapping[str, object]) -> None:
    stdout.write(json.dumps(dict(payload), sort_keys=True, separators=(",", ":")) + "\n")


def _failure_code(exc: BaseException) -> str:
    if isinstance(exc, AdoptionLedgerBusyError):
        return "ledger-busy"
    if isinstance(exc, AdoptionLedgerIntegrityError):
        return "invalid-event"
    return "recorder-unavailable"


def record_payload(payload: bytes, *, stdout: TextIO | None = None) -> int:
    """Validate and record one bounded stdin payload without echoing content."""
    stream = sys.stdout if stdout is None else stdout
    try:
        if len(payload) > _MAX_STDIN_BYTES:
            raise AdoptionLedgerIntegrityError("adoption event exceeds the input limit")
        event = AdoptionEvent.from_mapping(json.loads(payload.decode("utf-8")))
        result = record_adoption_event(
            event,
            fingerprint_key=_resolve_adoption_key(),
            home_root=home(),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        failure = AdoptionLedgerIntegrityError("adoption event is malformed")
        failure.__cause__ = exc
        _emit(stream, {
            "schema_version": RESULT_SCHEMA_VERSION,
            "ok": False,
            "code": _failure_code(failure),
        })
        return exit_codes.FAILED
    except (AdoptionLedgerError, OSError, ValueError) as exc:
        _emit(stream, {
            "schema_version": RESULT_SCHEMA_VERSION,
            "ok": False,
            "code": _failure_code(exc),
        })
        return exit_codes.FAILED
    _emit(stream, {
        "schema_version": RESULT_SCHEMA_VERSION,
        "ok": True,
        "disposition": result.disposition,
        "retained_sessions": result.retained_sessions,
    })
    return exit_codes.OK


def _stdin_bytes(stdin: BinaryIO) -> bytes:
    return stdin.read(_MAX_STDIN_BYTES + 1)


def cmd_adoption_record(_args) -> int:
    return record_payload(_stdin_bytes(sys.stdin.buffer))


def cmd_adoption_summary(_args) -> int:
    try:
        summary = read_adoption_summary(
            home() / "adoption-ledger.jsonl",
            fingerprint_key=_resolve_adoption_key(),
        )
    except (AdoptionLedgerError, OSError, ValueError) as exc:
        _emit(sys.stdout, {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "ok": False,
            "code": _failure_code(exc),
        })
        return exit_codes.FAILED
    _emit(sys.stdout, {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "ok": True,
        **summary.__dict__,
    })
    return exit_codes.OK


__all__ = [
    "RESULT_SCHEMA_VERSION",
    "SUMMARY_SCHEMA_VERSION",
    "cmd_adoption_record",
    "cmd_adoption_summary",
    "record_payload",
]
