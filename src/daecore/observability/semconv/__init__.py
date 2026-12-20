"""Shared event conventions for runtime emission and retained log checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import EventValidationIssue, EventVerificationReport
from .schemas import LOG_SCHEMAS, QUERY_RESULT_SCHEMA_VERSION, known_event_names, log_name_for_path
from .validation import validate_event_record
from .verification import event_snapshot, verify_event_logs


def runtime_issues_for_path(path: Path | str, record: dict[str, Any]) -> list[EventValidationIssue]:
    log_name = log_name_for_path(path)
    if log_name is None:
        return []
    return validate_event_record(log_name, record, file=Path(path).name)


__all__ = [
    'LOG_SCHEMAS',
    'QUERY_RESULT_SCHEMA_VERSION',
    'EventValidationIssue',
    'EventVerificationReport',
    'event_snapshot',
    'known_event_names',
    'log_name_for_path',
    'runtime_issues_for_path',
    'validate_event_record',
    'verify_event_logs',
]
