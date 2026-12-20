"""Validate one event with its log, line and schema context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import EventValidationIssue, FieldSpec, LogSchema
from .query_validation import validate_query
from .schemas import LOG_SCHEMAS

_LEVELS = {'debug', 'info', 'warn', 'error'}


def validate_event_record(
    log_name: str,
    record: dict[str, Any],
    *,
    file: str | None = None,
    line: int | None = None,
) -> list[EventValidationIssue]:
    """Validate a current event emission against the live vocabulary."""
    schema = LOG_SCHEMAS.get(log_name)
    timestamp = _event_timestamp(record)
    if schema is None:
        return [
            EventValidationIssue(
                log_name,
                'unknown_log',
                f'unknown event log: {log_name}',
                file,
                line,
                event_timestamp=timestamp,
            )
        ]
    location = _Location(log_name, file, line, _event_name(schema, record), timestamp)
    return location.validate(schema, record)


@dataclass(frozen=True)
class _Location:
    log_name: str
    file: str | None
    line: int | None
    event_name: str | None
    timestamp: str | None

    def issue(self, code, message, field=None):
        return EventValidationIssue(
            self.log_name,
            code,
            message,
            self.file,
            self.line,
            self.event_name,
            field,
            self.timestamp,
        )

    def validate(self, schema, record):
        issues = self.fields(record, schema.base_required, schema.base_optional)
        level = record.get('level')
        if isinstance(level, str) and level not in _LEVELS:
            issues.append(
                self.issue(
                    'invalid_value', f"field 'level' must be one of {sorted(_LEVELS)}", 'level'
                )
            )
        if self.event_name is None:
            issues.append(self.issue('missing_event_name', 'event name is missing'))
            return issues
        event = schema.events.get(self.event_name)
        if event is None:
            issues.append(
                self.issue('unknown_event_name', f'unknown event name: {self.event_name}')
            )
            return issues
        issues.extend(self.fields(record, event.required, event.optional))
        if event.closed:
            issues.extend(self.unknown_fields(record, schema, event))
        if self.log_name == 'queries':
            issues.extend(validate_query(record, self.issue))
        return issues

    def fields(self, record, required, optional):
        issues = []
        for name, spec in required.items():
            if name not in record:
                issues.append(self.issue('missing_field', f'missing required field: {name}', name))
            elif not _matches_spec(record[name], spec):
                issues.append(self.type_error(name, spec))
        for name, spec in optional.items():
            if name in record and not _matches_spec(record[name], spec):
                issues.append(self.type_error(name, spec))
        return issues

    def type_error(self, name, spec):
        return self.issue('invalid_type', f"field '{name}' must be {spec.kind}", name)

    def unknown_fields(self, record, schema, event):
        names = {*schema.base_required, *schema.base_optional, *event.required, *event.optional}
        if schema.event_field is not None:
            names.add(schema.event_field)
        for name in sorted(set(record) - names):
            yield self.issue(
                'unknown_field',
                f"field '{name}' is not part of the closed {self.event_name} schema",
                name,
            )


def _event_timestamp(record: dict[str, Any]) -> str | None:
    for field_name in ('timestamp', 'ts', 'created_at'):
        value = record.get(field_name)
        if isinstance(value, str):
            return value
    return None


def _event_name(schema: LogSchema, record: dict[str, Any]) -> str | None:
    if schema.synthetic_event is not None:
        return schema.synthetic_event
    if schema.event_field is None:
        return None
    value = record.get(schema.event_field)
    if isinstance(value, str) and value:
        return value
    return None


def _matches_spec(value: Any, spec: FieldSpec) -> bool:
    if value is None:
        return spec.allow_none
    if spec.kind == 'str':
        return isinstance(value, str)
    if spec.kind == 'int':
        return isinstance(value, int) and not isinstance(value, bool)
    if spec.kind == 'number':
        return isinstance(value, int | float) and not isinstance(value, bool)
    if spec.kind == 'bool':
        return isinstance(value, bool)
    if spec.kind == 'list':
        return isinstance(value, list)
    if spec.kind == 'dict':
        return isinstance(value, dict)
    return False
