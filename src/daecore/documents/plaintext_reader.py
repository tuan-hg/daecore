"""Read plain-text paragraphs and retained log lines from captured bytes."""
from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from daecore.documents._reader_metadata import reader_metadata
from daecore.documents._text_input import inspect_text
from daecore.documents.links import prose_links
from daecore.documents.model import DocumentUnit, ReaderLink, ReaderResult, SourceLocation
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import literal_record_text
from daecore.documents.text import TextPositions


@dataclass(frozen=True, slots=True)
class _UnitHash:
    """Give tuple its original element hash. Hashing the integer again can change it."""

    value: int

    def __hash__(self):
        return self.value


class _LogLines(Sequence[DocumentUnit]):
    """Keep only the physical line number per record. A repeatable lookup supplies its location."""

    def __init__(self, positions: TextPositions, lines: array):
        self._positions = positions
        self._lines = lines

    def __len__(self):
        return len(self._lines)

    def __eq__(self, other):
        if not isinstance(other, (_LogLines, tuple)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))

    def __hash__(self):
        # Let tuple mix the hashes without keeping all the located units alive.
        return hash(tuple(_UnitHash(hash(unit)) for unit in self))

    def __repr__(self):
        out = StringIO()
        out.write('(')
        for ordinal, unit in enumerate(self):
            if ordinal:
                out.write(', ')
            out.write(repr(unit))
        out.write(',)' if len(self) == 1 else ')')
        return out.getvalue()

    def __getitem__(self, ordinal):
        if isinstance(ordinal, slice):
            return tuple(self[i] for i in range(*ordinal.indices(len(self))))
        line = self._lines[ordinal]
        if ordinal < 0:
            ordinal += len(self)
        char = self._positions.line_char
        return DocumentUnit('line', TextRange('document', char(line), char(line + 1)),
                            SourceLocation((line, line + 1), record_ordinal=ordinal))


def _log_records(positions: TextPositions):
    physical_lines = array('Q')
    texts = []
    for line in range(positions.line_count):
        start, end = positions.line_char(line), positions.line_char(line + 1)
        text = literal_record_text(positions.text, start, end)
        if text and not text.isspace():
            physical_lines.append(line)
            texts.append(text)
    units = _LogLines(positions, physical_lines) if texts else ()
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
