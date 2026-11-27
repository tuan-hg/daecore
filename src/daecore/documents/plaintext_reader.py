"""Read plain-text paragraphs and retained log lines from captured bytes."""
from __future__ import annotations

from array import array
from collections.abc import Mapping
from pathlib import Path

from daecore.documents._line_units import LineUnits
from daecore.documents._reader_metadata import reader_metadata
from daecore.documents._text_input import inspect_text
from daecore.documents.links import prose_links
from daecore.documents.model import DocumentUnit, ReaderLink, ReaderResult, SourceLocation
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import literal_record_text
from daecore.documents.text import TextPositions


def _log_records(positions: TextPositions):
    def unit_at(ordinal, line):
        char = positions.line_char
        return DocumentUnit('line', TextRange('document', char(line), char(line + 1)),
                            SourceLocation((line, line + 1), record_ordinal=ordinal))

    physical_lines = array('Q')
    texts = []
    for line in range(positions.line_count):
        start, end = positions.line_char(line), positions.line_char(line + 1)
        text = literal_record_text(positions.text, start, end)
        if text and not text.isspace():
            physical_lines.append(line)
            texts.append(text)
    units = LineUnits(physical_lines, unit_at) if texts else ()
    return units, tuple(texts)


def read_plaintext(raw: bytes, filename: str | Path, options: Mapping[str, object] | None = None) -> ReaderResult:
    """Read a .txt or .log capture; filename supplies its storage kind and metadata fallbacks."""
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix not in {'.txt', '.log'}:
        raise ValueError(f'unsupported plain-text suffix: {suffix}')
    document, refusal = inspect_text(raw)
    if refusal:
        return ReaderResult(document, 'records' if suffix == '.log' else 'text', disposition='unsupported', reason=refusal)
    positions = document.positions
    title, lead, day = reader_metadata({}, options or {}, path.stem, ())
    if suffix == '.log':
        units, retained = _log_records(positions)
        return ReaderResult(document, 'records', units, retained_units=retained,
                            disposition='parsed' if retained else 'empty', title=title, lead=lead, date=day)

    char = positions.line_char
    units = tuple(DocumentUnit('paragraph', TextRange('document', char(first), char(end)), SourceLocation((first, end)))
                  for first, end in positions.paragraph_lines())
    links = tuple(ReaderLink.from_written(link, positions) for link in prose_links(positions))
    return ReaderResult(document, 'text', units, links=links, disposition='parsed' if units else 'empty',
                        title=title, lead=lead, date=day)
