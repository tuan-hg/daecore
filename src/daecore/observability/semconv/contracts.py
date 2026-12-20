"""Event schema types and the reports shared by writers and log readers."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FieldSpec:
    kind: str
    allow_none: bool = False


STR = FieldSpec('str')
NULLABLE_STR = FieldSpec('str', allow_none=True)
INT = FieldSpec('int')
NUMBER = FieldSpec('number')
BOOL = FieldSpec('bool')
LIST = FieldSpec('list')
DICT = FieldSpec('dict')


@dataclass(frozen=True)
class EventSchema:
    required: dict[str, FieldSpec] = field(default_factory=dict)
    optional: dict[str, FieldSpec] = field(default_factory=dict)
    # A closed event refuses any field its schema and its log's base do not
    # name, so a stray value can never ride along in a content-free row.
    closed: bool = False


@dataclass(frozen=True)
class LogSchema:
    filename: str
    base_required: dict[str, FieldSpec]
    events: dict[str, EventSchema]
    base_optional: dict[str, FieldSpec] = field(default_factory=dict)
    event_field: str | None = 'kind'
    synthetic_event: str | None = None
    # Content-bearing logs rest as sealed lines; conformance reads them
    # through the telemetry key rather than as raw JSON.
    sealed: bool = False


@dataclass(frozen=True)
class EventValidationIssue:
    log_name: str
    code: str
    message: str
    file: str | None = None
    line: int | None = None
    event_name: str | None = None
    field: str | None = None
    event_timestamp: str | None = None


@dataclass(frozen=True)
class EventVerificationReport:
    home: str
    files_checked: int
    records_checked: int
    issues: list[EventValidationIssue]
    verified_at: str | None = None

    @property
    def ok(self) -> bool:
        return not self.issues
