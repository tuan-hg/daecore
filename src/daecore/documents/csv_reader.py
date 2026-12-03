"""Read logical CSV rows and locate their original cells before passage packing."""
from __future__ import annotations

import csv
import re
from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from daecore.documents._line_units import LineUnits
from daecore.documents._record_input import read_record_input
from daecore.documents.csv_records import csv_header_error, csv_input_lines, render_csv_row
from daecore.documents.model import (
    DocumentUnit,
    ReaderNote,
    ReaderResult,
    RecordValue,
    SourceLocation,
    ValueSubstitution,
)
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.record_units import literal_record_text
from daecore.input_budget import charge

_DOUBLED_QUOTE = re.compile('""')


@dataclass(frozen=True, slots=True)
class CsvReaderResult(ReaderResult):
    """Header cells supply the origins of column labels without repeating them in every row."""

    tabular = True
    header: tuple[RecordValue, ...] = ()


def _field_ends(text, start, row):
    """Recover spelling widths from the standard parser's decoded Excel-dialect fields."""
    for value in row:
        end = start + len(value)
        if text.startswith('"', start):
            # Two delimiters, and one extra source character for each embedded quote.
            quotes = value.count('"')
            charge(objects=quotes, allocation=quotes * 192)
            end += 2 + quotes
        yield end
        start = end + 1  # The next field starts after the comma.


def _values(document, start, ends, location):
    for end in ends:
        quoted = document.text.startswith('"', start)
        substitutions = ()
        if quoted:
            substitutions = tuple(ValueSubstitution(TextRange('document', m.start(), m.end()), '"')
                                  for m in _DOUBLED_QUOTE.finditer(document.text, start + 1, end - 1))
        cell_location = location
        if location.lines[1] - location.lines[0] > 1:
            line = document.positions.char_line
            cell_location = SourceLocation((line(start), line(max(start, end - 1)) + 1),
                                           record_ordinal=location.record_ordinal)
        yield RecordValue('string', TextRange('document', start, end), document, cell_location,
                          quoted=quoted, substitutions=substitutions)
        start = end + 1


class _RowIndex:
    """Keep integer coordinates for admitted rows. Construct their located values on request."""

    def __init__(self, document, width):
        self.document = document
        self.width = width
        self.starts = array('I')  # Physical line numbers, including for raw rows.
        self.stops = array('I')
        self.field_indices = array('i')
        self.field_ends = array('I')

    def append(self, row, first, stop):
        self.starts.append(first)
        self.stops.append(stop)
        if len(row) != self.width:
            self.field_indices.append(-1)
            return
        self.field_indices.append(len(self.field_ends))
        start = self.document.positions.line_char(first)
        self.field_ends.extend(_field_ends(self.document.text, start, row))

    def unit_at(self, ordinal, first):
        char = self.document.positions.line_char
        stop = self.stops[ordinal]
        location = SourceLocation((first, stop), record_ordinal=ordinal)
        span = TextRange('document', char(first), char(stop))
        offset = self.field_indices[ordinal]
        values = ()
        if offset >= 0:
            ends = self.field_ends[offset:offset + self.width]
            values = tuple(_values(self.document, span.start, ends, location))
        return DocumentUnit('record', span, location, values=values)


def _read_rows(document: DocumentText) -> ReaderResult:
    positions = document.positions
    char = positions.line_char
    lines = (document.text[char(i):char(i + 1)] for i in range(positions.line_count) if char(i) < len(document.text))
    rows = csv.reader(csv_input_lines(lines), strict=True)
    index = None
    texts, notes = [], []
    stop = 0
    try:
        for row in rows:
            first, stop = stop, rows.line_num
            if not row:
                continue
            if index is None:
                labels = [value.strip() for value in row]
                if not any(labels):
                    continue
                reason = csv_header_error(labels)
                if reason:
                    return ReaderResult(document, 'records', disposition='malformed', reason=reason)
                ends = _field_ends(document.text, char(first), row)
                header = tuple(_values(document, char(first), ends, SourceLocation((first, stop))))
                index = _RowIndex(document, len(labels))
                continue

            ordinal = len(texts)
            charge(objects=1 + len(row), allocation=64)
            index.append(row, first, stop)
            if len(row) == index.width:
                text = render_csv_row(labels, row, ordinal + 1)
            else:
                span = TextRange('document', char(first), char(stop))
                location = SourceLocation((first, stop), record_ordinal=ordinal)
                notes.append(ReaderNote('recovered', f'expected {index.width} columns, found {len(row)}',
                                        location, len(row), 'columns', span))
                text = literal_record_text(document.text, span.start, span.end)
            charge(output=len(text.encode('utf-8')), allocation=len(text) * 8)
            texts.append(text)
    except csv.Error:
        return ReaderResult(document, 'records', disposition='malformed', reason='csv_malformed')

    if index is None:
        return ReaderResult(document, 'records', disposition='empty', reason='csv_empty')
    if not texts:
        return CsvReaderResult(document, 'records', disposition='empty', reason='csv_no_data_rows', header=header)
    return CsvReaderResult(document, 'records', LineUnits(index.starts, index.unit_at), notes=tuple(notes),
                           retained_units=tuple(texts), header=header)


def read_csv(raw: bytes, filename: str | Path, options: Mapping[str, object] | None = None) -> ReaderResult:
    """Read one captured CSV. Packing options apply only after the reader has fixed its records."""
    path = Path(filename)
    if path.suffix.lower() != '.csv':
        raise ValueError(f'unsupported CSV suffix: {path.suffix}')
    return read_record_input(raw, path, _read_rows)
