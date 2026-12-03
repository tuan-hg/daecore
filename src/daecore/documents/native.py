"""A native document as its decoder returns it: one closed form, built in the decoder and checked in the parent.

The decoder assembles the document text from its units. Each unit starts on a line of its own and units are kept
apart by a blank line. A table is written one row per line with `` | `` between its cells, and a cell that spans
rows is written again, marked as inherited, in each later row it covers. A generated label, such as a page or slide
heading, is a plain line of its own. Links, anchors and notes point into that text.

The parent trusts nothing in the result. ``read_native`` checks every field against this one form, with its counts
and sizes bounded, before any of it becomes a document; the workspace, path and input identity are the parent's own.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from daecore.documents.links import link_target
from daecore.documents.model import (
    DocumentUnit,
    ReaderAnchor,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    SourceLocation,
    TableCell,
)
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.sections import sections_from_headings

FORMATS = frozenset({'pdf', 'html', 'docx', 'pptx'})
TEXT_BYTES = 8 * 1024 * 1024
UNITS = 250_000
CELLS = 250_000
LINKS = 250_000
ANCHORS = 250_000
NOTES = 4096
# Notes kept back for those with no place, which hold what a full document adds: one per reason the decoders write.
UNPLACED_NOTES = 64
LEVELS = 64
SPAN = 1000
NAME_CHARS = 512
TARGET_CHARS = 4096
TITLE_CHARS = 1024

KINDS = frozenset({'heading', 'paragraph', 'list item', 'code', 'table', 'note'})
# What a generated unit is, and the kind of unit each is: a page, slide or part heading, a label line, or a line
# listing a page's links.
ROLES = {'page': 'heading', 'slide': 'heading', 'part': 'heading', 'label': 'paragraph', 'links': 'paragraph'}
MEASURES = frozenset({'characters', 'pages', 'slides', 'elements', 'parts', 'annotations', 'links'})
_LOCATION = {'page': int, 'slide': int, 'block': int, 'part': str}
_REASON = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')
# A part name as an Office package admits it: a relative path inside the package, here of printable characters.
PART_CHARS = 256
_UNPRINTABLE = re.compile(r'[\x00-\x1f\x7f-\x9f\\\ud800-\udfff]')
# A link target or anchor name holding a control character, C0 or C1, or half a character is no target or name.
_UNUSABLE = re.compile(r'[\x00-\x1f\x7f-\x9f\ud800-\udfff]')
# What document text cannot hold: NUL, and half a character, such as a damaged PDF font map gives.
_UNWRITABLE = re.compile(r'[\x00\ud800-\udfff]')
# The recovered note counting the characters a decoder replaced; the ledger shows it as a text file's count.
REPLACED_CHARACTERS = 'replaced_characters'


class NativeLimit(Exception):
    """The document's text, units or table spans exceed what one native document may hold."""


class NativeResultRefused(ValueError):
    """A decoder result that is not in the native form; nothing of it is used."""


Link = tuple[str, str, str]  # ('link', text, target)
Anchor = tuple[str, str]  # ('anchor', name)
Piece = str | Link | Anchor


@dataclass(frozen=True, slots=True)
class Cell:
    """One authored table cell, before its row and column are worked out."""

    pieces: Sequence[Piece]
    rows: int = 1
    columns: int = 1


class NativeBuilder:
    """Assemble one native document in the decoder: its text, units, links, anchors and notes."""

    def __init__(self, format: str, *, stand_in: str | None = None):
        if format not in FORMATS:
            raise ValueError(f'unknown native format: {format}')
        self.format = format
        # A character the decoder put where its input held a NUL its parser cannot keep: it counts as that NUL.
        self._stand_in = stand_in
        self._parts: list[str] = []
        self._length = 0
        self._bytes = 0
        self._cells = 0
        self.units: list[dict] = []
        self.links: list[dict] = []
        self.anchors: list[dict] = []
        self._pending: list[str] = []
        self._notes: dict[tuple, dict] = {}
        self._replaced = 0

    # Text ---------------------------------------------------------------------------------------------------

    def _restored(self, text: str) -> str:
        """The text with each stand-in back as the NUL it stands for."""
        return text.replace(self._stand_in, '\x00') if self._stand_in and text else text

    def _clean(self, text: str, *, single_line: bool) -> str:
        """Normalized line ends, and U+FFFD, counted, for each character the text cannot hold."""
        text = self._restored(text)
        text, replaced = _UNWRITABLE.subn('�', text.replace('\r\n', '\n').replace('\r', '\n'))
        self._replaced += replaced
        return re.sub(r'\s+', ' ', text) if single_line else text

    def _write(self, text: str) -> int:
        """Append text; return where it starts."""
        start = self._length
        self._bytes += len(text.encode('utf-8'))
        if self._bytes > TEXT_BYTES:
            raise NativeLimit(f'extracted document text limit exceeded ({TEXT_BYTES >> 20} MiB)')
        self._parts.append(text)
        self._length += len(text)
        return start

    def _open_unit(self) -> int:
        if len(self.units) >= UNITS:
            raise NativeLimit(f'extracted document unit limit exceeded ({UNITS:,} units)')
        if self.units:
            self._write('\n\n')
        start = self._length
        for name in self._pending:
            self.anchors.append({'name': name, 'offset': start})
        self._pending.clear()
        return start

    def _inline(self, pieces: Iterable[Piece], *, single_line: bool):
        out: list[str] = []
        links: list[tuple[int, int, str]] = []
        anchors: list[tuple[int, str]] = []
        length = 0
        for piece in pieces:
            if isinstance(piece, str):
                text = self._clean(piece, single_line=single_line)
            elif piece[0] == 'link':
                text = self._clean(piece[1], single_line=single_line)
                target = self._restored(piece[2])
                if text.strip() and _usable_target(target):
                    links.append((length, length + len(text), target))
            elif piece[0] == 'anchor':
                name = self._restored(piece[1])
                if name and not _UNUSABLE.search(name):
                    anchors.append((length, name[:NAME_CHARS]))
                continue
            else:
                raise ValueError(f'unknown inline piece: {piece[0]}')
            out.append(text)
            length += len(text)
        joined = ''.join(out)
        left = len(joined) - len(joined.lstrip())
        text = joined.strip()
        kept = []
        for start, end, target in links:
            start, end = max(0, start - left), min(len(text), end - left)
            # A link keeps only the words it covers, never the space around them.
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start < end:
                kept.append((start, end, target))
        return text, kept, [(min(max(0, offset - left), len(text)), name) for offset, name in anchors]

    def _place(self, start: int, links, anchors) -> None:
        for lo, hi, target in links:
            if len(self.links) >= LINKS:
                raise NativeLimit(f'extracted document link limit exceeded ({LINKS:,} links)')
            self.links.append({'start': start + lo, 'end': start + hi, 'target': target})
        for offset, name in anchors:
            self._anchor(name, start + offset)

    def _anchor(self, name: str, offset: int) -> None:
        if len(self.anchors) >= ANCHORS:
            raise NativeLimit(f'extracted document anchor limit exceeded ({ANCHORS:,} anchors)')
        self.anchors.append({'name': name, 'offset': offset})

    # Units --------------------------------------------------------------------------------------------------

    def heading(self, pieces: Iterable[Piece] | str, level: int, location: Mapping[str, Any], *,
                role: str | None = None) -> bool:
        """A heading of this level; False when it has no text."""
        text, links, anchors = self._inline([pieces] if isinstance(pieces, str) else pieces, single_line=True)
        if not text:
            self._pending.extend(name for _offset, name in anchors)
            return False
        start = self._open_unit()
        self._write(text)
        self._place(start, links, anchors)
        unit = {'kind': 'heading', 'start': start, 'end': start + len(text), 'location': dict(location),
                'level': max(1, min(level, LEVELS))}
        if role is not None:
            unit['role'] = role
        self.units.append(unit)
        return True

    def block(self, kind: str, pieces: Iterable[Piece], location: Mapping[str, Any], *,
              role: str | None = None) -> bool:
        """A paragraph, list item, code block or note; False when it has no text."""
        text, links, anchors = self._inline(pieces, single_line=False)
        if not text:
            self._pending.extend(name for _offset, name in anchors)
            return False
        start = self._open_unit()
        self._write(text)
        self._place(start, links, anchors)
        unit = {'kind': kind, 'start': start, 'end': start + len(text), 'location': dict(location)}
        if role is not None:
            unit['role'] = role
        self.units.append(unit)
        return True

    def table(self, rows: Sequence[Sequence[Cell]], location: Mapping[str, Any]) -> bool:
        """A table from its authored cells, row by row; False when no cell holds text.

        Each cell takes the first grid column no earlier cell covers. A cell that spans rows is written again, as an
        inherited copy, in each later row it covers.
        """
        placed: list[tuple[str, list, list, int, int, int, int]] = []
        # The cells an earlier row's spanning cell covers, by row and then column.
        covered: dict[int, dict[int, int]] = {}
        lines: list[list[tuple[int, bool]]] = []
        for r, row in enumerate(rows):
            items: list[tuple[int, bool]] = []
            column = 0
            queue = list(row)
            here = covered.pop(r, {})
            while True:
                origin = here.get(column)
                if origin is not None:
                    items.append((origin, True))
                    column += placed[origin][6]
                    continue
                if not queue:
                    later = [c for c in here if c > column]
                    if later:
                        column = min(later)
                        continue
                    break
                cell = queue.pop(0)
                text, links, anchors = self._inline(cell.pieces, single_line=True)
                spans_rows = max(1, min(cell.rows, SPAN, len(rows) - r))
                spans_columns = max(1, min(cell.columns, SPAN))
                index = len(placed)
                placed.append((text, links, anchors, r, column, spans_rows, spans_columns))
                for below in range(r + 1, r + spans_rows):
                    for across in range(column, column + spans_columns):
                        covered.setdefault(below, {})[across] = index
                self._cells += 1 + (spans_rows - 1) * spans_columns
                if self._cells > CELLS:
                    raise NativeLimit(f'extracted document table cell limit exceeded ({CELLS:,} cells)')
                items.append((index, False))
                column += spans_columns
            if any(placed[index][0] for index, _ in items):
                lines.append(items)
        if not lines:
            return False
        start = self._open_unit()
        cells = []
        for line_number, items in enumerate(lines):
            if line_number:
                self._write('\n')
            for position, (index, inherited) in enumerate(items):
                if position:
                    self._write(' | ')
                text, links, anchors, row, column, spans_rows, spans_columns = placed[index]
                at = self._write(text)
                if not inherited:
                    self._place(at, links, anchors)
                cell = {'start': at, 'end': at + len(text), 'row': row, 'column': column,
                        'rows': spans_rows, 'columns': spans_columns}
                if inherited:
                    cell['inherited'] = True
                cells.append(cell)
        self.units.append({'kind': 'table', 'start': start, 'end': self._length, 'location': dict(location),
                           'cells': cells})
        return True

    def anchor(self, name: str) -> None:
        """A named destination between units: it lands at the start of the next unit."""
        name = self._restored(name)
        if name and not _UNUSABLE.search(name):
            self._pending.append(name[:NAME_CHARS])

    # Accounting ---------------------------------------------------------------------------------------------

    def omit(self, reason: str, location: Mapping[str, Any] | None = None, *, extent: int | None = None,
             measure: str = 'parts') -> None:
        """Record content left out, adding to the same reason at the same place."""
        self._note('omission', reason, location, extent, measure)

    def recover(self, reason: str, location: Mapping[str, Any] | None = None, *, extent: int | None = None,
                measure: str = 'parts') -> None:
        """Record damage the decoder read past."""
        self._note('recovered', reason, location, extent, measure)

    def _note(self, kind, reason, location, extent, measure) -> None:
        key = kind, reason, tuple(sorted((location or {}).items())), measure
        if key not in self._notes and len(self._notes) >= NOTES - UNPLACED_NOTES:
            # Past the bound a note adds to its reason's note with no place, so every reason stays counted.
            key, location = (kind, reason, (), measure), None
        note = self._notes.get(key)
        if note is None:
            if len(self._notes) >= NOTES:
                raise NativeLimit(f'extracted document note limit exceeded ({NOTES:,} notes)')
            note = self._notes[key] = {'kind': kind, 'reason': reason, 'measure': measure, 'extent': extent}
            if location:
                note['location'] = dict(location)
        elif note['extent'] is not None:
            note['extent'] = None if extent is None else note['extent'] + extent

    @property
    def has_text(self) -> bool:
        return bool(self.units)

    def finish(self) -> dict:
        offset = self._length
        for name in self._pending:
            self._anchor(name, offset)
        self._pending.clear()
        if self._replaced:
            self.recover(REPLACED_CHARACTERS, extent=self._replaced, measure='characters')
            self._replaced = 0
        return {'format': self.format, 'text': ''.join(self._parts), 'units': self.units, 'links': self.links,
                'anchors': self.anchors, 'notes': list(self._notes.values())}


# The parent's check -----------------------------------------------------------------------------------------------


def _refuse(reason: str):
    raise NativeResultRefused(reason)


def _int(value, low: int, high: int, what: str) -> int:
    if type(value) is not int or not low <= value <= high:
        _refuse(f'{what} out of range')
    return value


def _keys(value, required: set[str], optional: set[str], what: str) -> dict:
    if not isinstance(value, dict) or not required <= value.keys() <= required | optional:
        _refuse(f'{what} has unknown or missing fields')
    return value


def _list(value, limit: int, what: str) -> list:
    if not isinstance(value, list) or len(value) > limit:
        _refuse(f'{what} is not a bounded list')
    return value


def _usable_target(value: object) -> bool:
    """Whether a link target can be kept: within the bound, and holding no control character either as written or
    in the path and fragment it names once its percent-escapes are decoded."""
    if not isinstance(value, str) or not value or len(value) > TARGET_CHARS or _UNUSABLE.search(value):
        return False
    _kind, written, fragment = link_target(value)
    return not _UNUSABLE.search(written) and not (fragment and _UNUSABLE.search(fragment))


def _part_name(value: object) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= PART_CHARS and not value.startswith('/')
            and not _UNPRINTABLE.search(value) and '..' not in value.split('/'))


def _location(value) -> SourceLocation:
    location = _keys(value, set(), set(_LOCATION), 'location')
    if not location:
        _refuse('location names no place')
    fields = {}
    for key, kind in _LOCATION.items():
        if key not in location:
            continue
        if kind is int:
            fields[key] = _int(location[key], 1, 10_000_000, key)
        elif not _part_name(location[key]):
            _refuse('part name out of form')
        else:
            fields[key] = location[key]
    return SourceLocation(**fields)


def read_native(wire, *, format: str, input_digest: bytes, options: Mapping[str, object] | None = None,
                stem: str = '') -> ReaderResult:
    """The document a decoder's native result gives, once every field passed the native form.

    Raises ``NativeResultRefused`` for anything outside the form: unknown or missing fields, a count over its bound,
    a range outside the text or out of order, a unit or cell that overlaps another, text outside every unit, a link
    that leaves its unit, or a field of the wrong kind.
    """
    from daecore.documents._reader_metadata import reader_metadata

    wire = _keys(wire, {'format', 'text', 'units', 'links', 'anchors', 'notes'}, set(), 'document')
    if wire['format'] != format:
        _refuse('document format differs from its file')
    text = wire['text']
    if not isinstance(text, str):
        _refuse('document text is not text')
    try:
        encoded = len(text.encode('utf-8'))
    except UnicodeEncodeError:
        _refuse('document text holds half a character')
    if encoded > TEXT_BYTES:
        _refuse('document text over its limit')
    if '\r' in text or '\x00' in text:
        _refuse('document text is not normalized')
    size = len(text)
    document = DocumentText.native(text, input_digest=input_digest)

    units: list[DocumentUnit] = []
    headings = []
    cell_count = 0
    previous_end = 0
    for raw in _list(wire['units'], UNITS, 'units'):
        unit = _keys(raw, {'kind', 'start', 'end', 'location'}, {'level', 'role', 'cells'}, 'unit')
        kind = unit['kind']
        if type(kind) is not str or kind not in KINDS:
            _refuse('unknown unit kind')
        start = _int(unit['start'], 0, size, 'unit start')
        end = _int(unit['end'], start + 1, size, 'unit end')
        if start < previous_end or text[previous_end:start].strip():
            _refuse('units overlap or leave text outside every unit')
        previous_end = end
        if ('level' in unit) != (kind == 'heading') or ('cells' in unit) != (kind == 'table'):
            _refuse('a heading needs a level and a table its cells, and nothing else takes them')
        role = unit.get('role')
        if 'role' in unit and (type(role) is not str or ROLES.get(role) != kind):
            _refuse('unknown generated role, or one its unit kind cannot take')
        level = _int(unit['level'], 1, LEVELS, 'heading level') if kind == 'heading' else None
        if kind == 'heading' and '\n' in text[start:end]:
            _refuse('a heading takes one line')
        location = _location(unit['location'])
        cells = ()
        if kind == 'table':
            cells = _cells(unit['cells'], start, end, text)
            cell_count += len(cells)
            if cell_count > CELLS:
                _refuse('too many table cells')
        span = TextRange('document', start, end)
        units.append(DocumentUnit(kind, span, location, level, role, cells))
        if kind == 'heading':
            headings.append((span, text[start:end], level, role is None))
    if text[previous_end:].strip():
        _refuse('text after the last unit')

    starts = [u.span.start for u in units]
    links = []
    previous_end = 0
    for raw in _list(wire['links'], LINKS, 'links'):
        link = _keys(raw, {'start', 'end', 'target'}, set(), 'link')
        # Links are units of one kind: each starts at or after the end of the one before, so none overlap.
        start = _int(link['start'], previous_end, size, 'link start')
        end = _int(link['end'], start + 1, size, 'link end')
        previous_end = end
        owner = bisect_right(starts, start) - 1
        if owner < 0 or end > units[owner].span.end:
            _refuse('a link leaves its unit')
        target = link['target']
        if not _usable_target(target):
            _refuse('link target out of form')
        target_kind, written_target, fragment = link_target(target)
        links.append(ReaderLink(TextRange('document', start, end), 'explicit', 'html', target_kind, written_target,
                                fragment))

    outline = sections_from_headings([(span, title, level) for span, title, level, _authored in headings], size)
    section_starts = [s.span.start for s in outline]
    anchors = []
    for raw in _list(wire['anchors'], ANCHORS, 'anchors'):
        anchor = _keys(raw, {'name', 'offset'}, set(), 'anchor')
        name = anchor['name']
        if not isinstance(name, str) or not name or len(name) > NAME_CHARS or _UNUSABLE.search(name):
            _refuse('anchor name out of form')
        offset = _int(anchor['offset'], 0, size, 'anchor offset')
        section = bisect_right(section_starts, offset) - 1
        anchors.append(ReaderAnchor(name, offset, section if section >= 0 else None, 'html'))

    notes = []
    for raw in _list(wire['notes'], NOTES, 'notes'):
        note = _keys(raw, {'kind', 'reason', 'measure', 'extent'}, {'location'}, 'note')
        if note['kind'] not in ('omission', 'recovered') or not isinstance(note['reason'], str) \
                or not _REASON.fullmatch(note['reason']) or type(note['measure']) is not str \
                or note['measure'] not in MEASURES:
            _refuse('note out of form')
        extent = None if note['extent'] is None else _int(note['extent'], 0, 2 ** 53, 'note extent')
        if note['reason'] == REPLACED_CHARACTERS:
            # One count for the whole text, never more than the U+FFFD it holds; an authored U+FFFD can add to those.
            replaced = text.count('�')
            if (note['kind'] != 'recovered' or note['measure'] != 'characters' or 'location' in note
                    or extent is None or not 1 <= extent <= replaced
                    or any(other.reason == REPLACED_CHARACTERS for other in notes)):
                _refuse('replaced character count out of form')
        location = _location(note['location']) if 'location' in note else SourceLocation()
        notes.append(ReaderNote(note['kind'], note['reason'], location, extent, note['measure']))

    authored = [s for s, (_span, _title, _level, own) in zip(outline, headings, strict=True) if own]
    title, lead = reader_metadata({}, options or {}, stem, authored)
    result = ReaderResult(document, 'text', tuple(units), outline, tuple(links), tuple(notes),
                          disposition='parsed' if units else 'empty',
                          reason=None if units else 'no_indexable_content',
                          title=title, lead=lead, anchors=tuple(anchors))
    return result


def _cells(value, start: int, end: int, text: str) -> tuple[TableCell, ...]:
    """A table's cells. A copied cell must copy an authored cell earlier in the table: its place, its spans and its
    text are that cell's."""
    cells = []
    origins: dict[tuple[int, int], TableCell] = {}
    previous = start
    for raw in _list(value, CELLS, 'cells'):
        cell = _keys(raw, {'start', 'end', 'row', 'column', 'rows', 'columns'}, {'inherited'}, 'cell')
        lo = _int(cell['start'], previous, end, 'cell start')
        hi = _int(cell['end'], lo, end, 'cell end')
        previous = hi
        inherited = cell.get('inherited', False)
        if type(inherited) is not bool:
            _refuse('cell inheritance out of form')
        cells.append(TableCell(TextRange('document', lo, hi), _int(cell['row'], 0, UNITS, 'cell row'),
                               _int(cell['column'], 0, CELLS, 'cell column'), _int(cell['rows'], 1, SPAN, 'row span'),
                               _int(cell['columns'], 1, SPAN, 'column span'), inherited))
        added = cells[-1]
        if not inherited:
            origins[(added.row, added.column)] = added
            continue
        origin = origins.get((added.row, added.column))
        if (origin is None or (origin.row_span, origin.column_span) != (added.row_span, added.column_span)
                or text[origin.span.start:origin.span.end] != text[lo:hi]):
            _refuse('a copied cell does not copy an authored cell before it')
    if not cells:
        _refuse('a table needs its cells')
    return tuple(cells)


__all__ = ['CELLS', 'Cell', 'FORMATS', 'NativeBuilder', 'NativeLimit', 'NativeResultRefused',
           'TEXT_BYTES', 'read_native']
