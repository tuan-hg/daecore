"""Verify a snapshot of the active logs and optionally the retained query archive."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

from daecore.observability.rotate import decode_line, log_snapshot
from daecore.time_utils import utc_now

from .contracts import EventValidationIssue, EventVerificationReport, LogSchema
from .schemas import LOG_SCHEMAS
from .validation import validate_event_record


def _archive_verification_lines(segments, log_name, issues):
    """Verify one immutable archive segment at a time, outside the writer lock."""
    from daecore.observability.telemetry_seal import TelemetrySealError, read_archive_segment_lines

    for segment in segments:
        try:
            lines = read_archive_segment_lines(segment)
        except TelemetrySealError as exc:
            issues.append(
                EventValidationIssue(
                    log_name, 'unreadable_archive_segment', str(exc), segment.name, None
                )
            )
            continue
        for line_number, line in enumerate(lines, 1):
            yield segment, line_number, line
        del lines


def event_snapshot(path: Path, *, include_query_archive: bool):
    """Include the sealed query archive only for readers of the full query history."""
    if include_query_archive:
        from daecore.observability.telemetry_seal import archive_segment_paths

        return log_snapshot(path, list_archives=archive_segment_paths)
    return log_snapshot(path)


@dataclass
class _LogCheck:
    name: str
    schema: LogSchema
    files: int = 0
    records: int = 0
    issues: list[EventValidationIssue] = field(default_factory=list)

    def verify(self, path: Path, *, include_archive: bool) -> None:
        archives = ()
        read_error = None
        try:
            with event_snapshot(path, include_query_archive=include_archive) as snapshot:
                archives = snapshot.archives
                self.files = len(archives) + len(snapshot.ring)
                if not self.files:
                    return
                live = list(snapshot.lines())
        except (OSError, UnicodeDecodeError) as exc:
            read_error = EventValidationIssue(
                self.name, 'read_error', f'could not read {path.name}: {exc}', path.name
            )
            if not archives:
                self.issues.append(read_error)
                return
            live = []

        # The archive streams after releasing the writer lock. Report its faults before row issues.
        lines = (
            chain(_archive_verification_lines(archives, self.name, self.issues), live)
            if archives
            else live
        )
        row_issues = self._read(lines)
        if read_error:
            self.issues.append(read_error)
        self.issues.extend(row_issues)

    def _read(self, lines):
        key = None
        if self.schema.sealed:
            from daecore.observability.telemetry_seal import telemetry_key

            key = telemetry_key()
            if key is None:
                # Archive hashes still carry evidence when the key is unavailable.
                for _line in lines:
                    pass
                return [
                    EventValidationIssue(
                        self.name,
                        'telemetry_key_unavailable',
                        f'{self.schema.filename} is sealed and the telemetry key could not be resolved; '
                        'its records were not verified',
                        self.schema.filename,
                    )
                ]
        issues = []
        for segment, number, raw in lines:
            text = raw.strip()
            if text:
                self.records += 1
                issues.extend(self._line(text, key, segment.name, number))
        return issues

    def _line(self, text, key, filename, number):
        def failure(code, message):
            return [EventValidationIssue(self.name, code, message, filename, number)]

        if self.schema.sealed:
            from daecore.observability.telemetry_seal import open_line

            text = open_line(text, key)
            if text is None:
                return failure(
                    'unreadable_sealed_line', 'sealed telemetry line could not be opened'
                )
        try:
            row = decode_line(text)
        except ValueError as exc:
            return failure('invalid_json', f'invalid JSON: {exc}')
        if not isinstance(row, dict):
            return failure('invalid_record_type', 'event record must be a JSON object')
        return validate_event_record(self.name, row, file=filename, line=number)


def verify_event_logs(
    home: Path | str, *, include_query_archive: bool = False
) -> EventVerificationReport:
    """Monitoring checks the live rings. Doctor also checks archived queries."""
    root = Path(home).expanduser()
    files = records = 0
    issues = []
    for name, schema in LOG_SCHEMAS.items():
        check = _LogCheck(name, schema)
        check.verify(
            root / schema.filename, include_archive=include_query_archive and name == 'queries'
        )
        files += check.files
        records += check.records
        issues.extend(check.issues)
    return EventVerificationReport(
        str(root), files, records, issues, utc_now().isoformat(timespec='seconds')
    )
