"""Strict CSV headers, bounded row groups and field continuations."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from daecore.chunking.structural import (
    MAX_SECTION_CHARS,
)
from daecore.chunking.structural import (
    split_plain_value as _split_plain_value,
)
from daecore.input_budget import bounded_parse, charge

from ._chunks import RecordFrame, append_sized_chunks, to_chunk
from ._source import (
    ChunkDict,
    ExtractionOutcome,
    open_source_text,
    relpath,
)

_CSV_DEFAULT_ROWS_PER_CHUNK = 25


_CSV_MAX_ROWS_PER_CHUNK = 1_000


_CSV_MAX_COLUMNS = 128


def _csv_input_lines(lines):
    """Reserve worst-case cell storage before the standard CSV parser runs.

    Quotes can reduce the number of fields, so counting every comma is a
    conservative bound. Line storage is charged by open_source_text; only
    field-object/list overhead remains. csv.reader owns all quoting rules.
    """
    for line in lines:
        charge(allocation=(line.count(',') + 1) * 96)
        yield line


def _csv_rows_per_chunk(options: dict[str, Any]) -> int:
    raw = options.get('csv_rows_per_chunk', _CSV_DEFAULT_ROWS_PER_CHUNK)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return _CSV_DEFAULT_ROWS_PER_CHUNK
    return min(_CSV_MAX_ROWS_PER_CHUNK, max(1, raw))


def _render_csv_row(header: list[str], row: list[str], row_number: int) -> str:
    lines = [f'row: {row_number}']
    lines.extend(
        f'{column}: {value.strip()}'
        for column, value in zip(header, row, strict=True)
    )
    return '\n'.join(lines)


def _render_oversized_csv_row(
    header: list[str],
    row: list[str],
    row_number: int,
) -> list[str]:
    """Bound a giant row while repeating its record and header identity."""
    prefix = f'row: {row_number}\ncolumns: {", ".join(header)}\n'
    frame = RecordFrame(prefix, MAX_SECTION_CHARS, 'CSV')
    payload_budget = frame.payload_budget
    if payload_budget < 1:
        return []

    units: list[str] = []
    for column, raw_value in zip(header, row, strict=True):
        value = raw_value.strip()
        line = f'{column}: {value}'
        if len(line) <= payload_budget:
            units.append(line)
            continue
        local_label = f'field {column}'
        value_budget = payload_budget - len(column) - len(local_label) - 16
        if value_budget < 1:
            return []
        parts = _split_plain_value(value, value_budget)
        for index, part in enumerate(parts, start=1):
            units.append(
                f'{local_label} segment {index}/{len(parts)}\n'
                f'{column}: {part}'
            )

    return frame.render(units)


def _header_error(header: list[str]) -> str | None:
    if len(header) > _CSV_MAX_COLUMNS:
        return 'csv_header_too_wide'
    if any(not column for column in header):
        return 'csv_blank_header'
    normalized = [column.casefold() for column in header]
    if len(set(normalized)) != len(normalized):
        return 'csv_duplicate_header'
    if len(f'row: 1\ncolumns: {", ".join(header)}\n') >= MAX_SECTION_CHARS:
        return 'csv_header_render_too_large'
    return None


class _CsvRead:
    """One header, its row counters, and the bounded group awaiting emission."""

    def __init__(self, filepath, source, options, repo_root):
        self.path, self.title = relpath(filepath, repo_root), Path(filepath).stem
        self.source, self.limit = source, _csv_rows_per_chunk(options)
        self.chunks: list[ChunkDict] = []
        self.group: list[tuple[int, str]] = []
        self.group_chars = 0
        self.seen = self.emitted = self.skipped = 0
        self.header: list[str] | None = None

    def _flush(self):
        if not self.group:
            return
        start, end = self.group[0][0], self.group[-1][0]
        append_sized_chunks(
            self.chunks, source=self.source, source_path=self.path,
            content='\n\n'.join(rendered for _number, rendered in self.group),
            section_path=f'rows_{start}_{end}', title=self.title, type='csv-records',
        )
        self.group.clear()
        self.group_chars = 0

    def invalid_row(self, reason):
        # A rejected file publishes neither prior chunks nor a partial emitted count.
        return ExtractionOutcome([], 'malformed', reason, records_seen=self.seen,
                                 skipped_records=self.skipped, malformed_records=1)

    def _oversized(self, row):
        self._flush()
        parts = _render_oversized_csv_row(self.header, row, self.seen)
        if not parts:
            return self.invalid_row('csv_header_render_too_large')
        for index, content in enumerate(parts, start=1):
            section_path = (f'row_{self.seen} (segment {index}/{len(parts)})'
                            if len(parts) > 1 else f'row_{self.seen}')
            self.chunks.append(to_chunk(
                source=self.source, source_path=self.path, content=content,
                section_path=section_path, title=self.title, type='csv-records',
            ))
        return None

    def _append_row(self, row):
        rendered = _render_csv_row(self.header, row, self.seen)
        if len(rendered) > MAX_SECTION_CHARS:
            return self._oversized(row)
        separator = 2 if self.group else 0
        if self.group and (len(self.group) >= self.limit
                           or self.group_chars + separator + len(rendered) > MAX_SECTION_CHARS):
            self._flush()
            separator = 0
        self.group.append((self.seen, rendered))
        self.group_chars += separator + len(rendered)
        return None

    def consume(self, row):
        if not any(cell.strip() for cell in row):
            self.skipped += 1
            return None
        if self.header is None:
            self.header = [cell.strip() for cell in row]
            if self.header:
                self.header[0] = self.header[0].lstrip('\ufeff')
            reason = _header_error(self.header)
            return ExtractionOutcome([], 'malformed', reason, skipped_records=self.skipped) if reason else None
        self.seen += 1
        if len(row) != len(self.header):
            return self.invalid_row('csv_inconsistent_row_width')
        failure = self._append_row(row)
        if failure is None:
            self.emitted += 1
        return failure

    def finish(self):
        self._flush()
        counts = dict(records_seen=self.seen, records_emitted=self.emitted, skipped_records=self.skipped)
        if self.header is None:
            return ExtractionOutcome([], 'empty', 'csv_empty', **counts)
        if not self.seen:
            return ExtractionOutcome([], 'empty', 'csv_no_data_rows', **counts)
        return ExtractionOutcome(self.chunks, 'parsed', 'chunks_emitted', **counts)


@bounded_parse
def parse_csv_records_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Parse a conventional header-first CSV into bounded row groups.

    Every row is rendered as column-labelled text, so the header context stays
    in the embedding input. Empty rows are ignored. A missing, duplicate, or
    over-wide header and any inconsistent data-row width reject the whole file;
    silently shifting values into the wrong columns is worse than no chunks.
    """
    read = _CsvRead(filepath, source_name, options, repo_root)
    try:
        with open_source_text(filepath, newline='') as handle:
            for row in csv.reader(_csv_input_lines(handle), strict=True):
                failure = read.consume(row)
                if failure is not None:
                    return failure
    except (csv.Error, UnicodeError):
        return read.invalid_row('csv_malformed')
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')
    return read.finish()
