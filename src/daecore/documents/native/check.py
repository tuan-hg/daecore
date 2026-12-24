"""The parent's check of a decoder's native result, of which it trusts nothing.

``read_native`` checks every field against the one form, with its counts and sizes bounded, before any of it becomes a
document; the workspace, path and input identity are the parent's own.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import NoReturn

from daecore.documents._reader_metadata import reader_metadata
from daecore.documents.link_targets import link_target
from daecore.documents.model import (
    DocumentUnit,
    ReaderAnchor,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    Section,
    SourceLocation,
    TableCell,
)
from daecore.documents.native import form
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.sections import sections_from_headings

_REASON = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')
_PLACES = ('page', 'slide', 'block')
_UNPRINTABLE = re.compile(r'[\x00-\x1f\x7f-\x9f\\\ud800-\udfff]')


class NativeResultRefused(ValueError):
    """A decoder result that is not in the native form; nothing of it is used."""


def read_native(wire, *, format: str, input_digest: bytes, options: Mapping[str, object] | None = None,
                stem: str = '') -> ReaderResult:
    """The document a decoder's native result gives, once every field passed the native form.

    Raises ``NativeResultRefused`` for anything outside the form: unknown or missing fields, a count over its bound,
    a range outside the text or out of order, a unit or cell that overlaps another, text outside every unit, a link
    that leaves its unit, or a field of the wrong kind.
    """
    wire = _keys(wire, {'format', 'text', 'units', 'links', 'anchors', 'notes'}, set(), 'document')
    if wire['format'] != format:
        _refuse('document format differs from its file')
    text = _document_text(wire['text'])
    units = _units(wire['units'], text)
    links = _links(wire['links'], units, len(text))
    headings = [unit for unit in units if unit.kind == 'heading']
    outline = sections_from_headings([(unit.span, text[unit.span.start:unit.span.end], unit.level)
                                      for unit in headings], len(text))
    anchors = _anchors(wire['anchors'], outline, len(text))
    notes = _notes(wire['notes'], text)
    # A generated heading never titles a document.
    authored = [section for section, unit in zip(outline, headings, strict=True) if unit.generated_role is None]
    title, lead = reader_metadata({}, options or {}, stem, authored)
    return ReaderResult(DocumentText.native(text, input_digest=input_digest), 'text', units, outline, links, notes,
                        disposition='parsed' if units else 'empty',
                        reason=None if units else 'no_indexable_content',
                        title=title, lead=lead, anchors=anchors)


def _refuse(reason: str) -> NoReturn:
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


def _document_text(value) -> str:
    if not isinstance(value, str):
        _refuse('document text is not text')
    try:
        size = len(value.encode('utf-8'))
    except UnicodeEncodeError:
        _refuse('document text holds half a character')
    if size > form.TEXT_BYTES:
        _refuse('document text over its limit')
    if '\r' in value or '\x00' in value:
        _refuse('document text is not normalized')
    return value


# Units ----------------------------------------------------------------------------------------------------------------


def _units(value, text: str) -> tuple[DocumentUnit, ...]:
    units: list[DocumentUnit] = []
    cells = previous_end = 0
    for raw in _list(value, form.UNITS, 'units'):
        unit = _unit(raw, text, previous_end)
        previous_end = unit.span.end
        cells += len(unit.cells)
        if cells > form.CELLS:
            _refuse('too many table cells')
        units.append(unit)
    if text[previous_end:].strip():
        _refuse('text after the last unit')
    return tuple(units)


def _unit(raw, text: str, previous_end: int) -> DocumentUnit:
    unit = _keys(raw, {'kind', 'start', 'end', 'location'}, {'level', 'role', 'cells'}, 'unit')
    kind = unit['kind']
    if type(kind) is not str or kind not in form.KINDS:
        _refuse('unknown unit kind')
    span = _unit_span(unit, text, previous_end)
    if ('level' in unit) != (kind == 'heading') or ('cells' in unit) != (kind == 'table'):
        _refuse('a heading needs a level and a table its cells, and nothing else takes them')
    if 'role' in unit:
        _check_role(unit['role'], kind)
    level = _heading_level(unit['level'], text[span.start:span.end]) if kind == 'heading' else None
    location = _location(unit['location'])
    cells = _cells(unit['cells'], span, text) if kind == 'table' else ()
    return DocumentUnit(kind, span, location, level, unit.get('role'), cells)


def _unit_span(unit: dict, text: str, previous_end: int) -> TextRange:
    start = _int(unit['start'], 0, len(text), 'unit start')
    end = _int(unit['end'], start + 1, len(text), 'unit end')
    if start < previous_end or text[previous_end:start].strip():
        _refuse('units overlap or leave text outside every unit')
    return TextRange('document', start, end)


def _check_role(role, kind: str) -> None:
    if type(role) is not str or form.ROLES.get(role) != kind:
        _refuse('unknown generated role, or one its unit kind cannot take')


def _heading_level(value, title: str) -> int:
    level = _int(value, 1, form.LEVELS, 'heading level')
    if '\n' in title:
        _refuse('a heading takes one line')
    return level


def _location(value) -> SourceLocation:
    location = _keys(value, set(), {*_PLACES, 'part'}, 'location')
    if not location:
        _refuse('location names no place')
    places = {key: _int(location[key], 1, 10_000_000, key) for key in _PLACES if key in location}
    if 'part' in location and not _part_name(location['part']):
        _refuse('part name out of form')
    return SourceLocation(**places, part=location.get('part'))


def _part_name(value: object) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= form.PART_CHARS and not value.startswith('/')
            and not _UNPRINTABLE.search(value) and '..' not in value.split('/'))


def _cells(value, table: TextRange, text: str) -> tuple[TableCell, ...]:
    cells: list[TableCell] = []
    origins: dict[tuple[int, int], TableCell] = {}
    previous_end = table.start
    for raw in _list(value, form.CELLS, 'cells'):
        cell = _cell(raw, previous_end, table.end)
        previous_end = cell.span.end
        if cell.inherited:
            _check_copy(cell, origins.get((cell.row, cell.column)), text)
        else:
            origins[(cell.row, cell.column)] = cell
        cells.append(cell)
    if not cells:
        _refuse('a table needs its cells')
    return tuple(cells)


def _cell(raw, low: int, high: int) -> TableCell:
    cell = _keys(raw, {'start', 'end', 'row', 'column', 'rows', 'columns'}, {'inherited'}, 'cell')
    start = _int(cell['start'], low, high, 'cell start')
    end = _int(cell['end'], start, high, 'cell end')
    inherited = cell.get('inherited', False)
    if type(inherited) is not bool:
        _refuse('cell inheritance out of form')
    return TableCell(TextRange('document', start, end), _int(cell['row'], 0, form.UNITS, 'cell row'),
                     _int(cell['column'], 0, form.CELLS, 'cell column'), _int(cell['rows'], 1, form.SPAN, 'row span'),
                     _int(cell['columns'], 1, form.SPAN, 'column span'), inherited)


def _check_copy(copy: TableCell, origin: TableCell | None, text: str) -> None:
    """A copied cell must copy an authored cell earlier in the table: its place, its spans and its text."""
    def content(cell: TableCell):
        return cell.row_span, cell.column_span, text[cell.span.start:cell.span.end]

    if origin is None or content(origin) != content(copy):
        _refuse('a copied cell does not copy an authored cell before it')


# What points into the text ----------------------------------------------------------------------------------------------


def _links(value, units: Sequence[DocumentUnit], size: int) -> tuple[ReaderLink, ...]:
    starts = [unit.span.start for unit in units]
    links = []
    previous_end = 0
    for raw in _list(value, form.LINKS, 'links'):
        link = _keys(raw, {'start', 'end', 'target'}, set(), 'link')
        # Links are units of one kind: each starts at or after the end of the one before, so none overlap.
        start = _int(link['start'], previous_end, size, 'link start')
        previous_end = end = _int(link['end'], start + 1, size, 'link end')
        owner = bisect_right(starts, start) - 1
        if owner < 0 or end > units[owner].span.end:
            _refuse('a link leaves its unit')
        target = link['target']
        if not isinstance(target, str) or not form.usable_target(target):
            _refuse('link target out of form')
        links.append(ReaderLink(TextRange('document', start, end), 'explicit', 'html', *link_target(target)))
    return tuple(links)


def _anchors(value, outline: Sequence[Section], size: int) -> tuple[ReaderAnchor, ...]:
    starts = [section.span.start for section in outline]
    anchors = []
    for raw in _list(value, form.ANCHORS, 'anchors'):
        anchor = _keys(raw, {'name', 'offset'}, set(), 'anchor')
        name = anchor['name']
        if not isinstance(name, str) or len(name) > form.NAME_CHARS or not form.usable_name(name):
            _refuse('anchor name out of form')
        offset = _int(anchor['offset'], 0, size, 'anchor offset')
        section = bisect_right(starts, offset) - 1
        anchors.append(ReaderAnchor(name, offset, section if section >= 0 else None, 'html'))
    return tuple(anchors)


def _notes(value, text: str) -> tuple[ReaderNote, ...]:
    notes: list[ReaderNote] = []
    for raw in _list(value, form.NOTES, 'notes'):
        note = _keys(raw, {'kind', 'reason', 'measure', 'extent'}, {'location'}, 'note')
        if not _note_in_form(note):
            _refuse('note out of form')
        extent = None if note['extent'] is None else _int(note['extent'], 0, 2 ** 53, 'note extent')
        if note['reason'] == form.REPLACED_CHARACTERS and not _replaced_in_form(note, text, notes):
            _refuse('replaced character count out of form')
        location = _location(note['location']) if 'location' in note else SourceLocation()
        notes.append(ReaderNote(note['kind'], note['reason'], location, extent, note['measure']))
    return tuple(notes)


def _note_in_form(note: dict) -> bool:
    return (note['kind'] in ('omission', 'recovered')
            and isinstance(note['reason'], str) and _REASON.fullmatch(note['reason']) is not None
            and type(note['measure']) is str and note['measure'] in form.MEASURES)


def _replaced_in_form(note: dict, text: str, others: Sequence[ReaderNote]) -> bool:
    """One count for the whole text, never more than the U+FFFD it holds; an authored U+FFFD can add to those."""
    return ((note['kind'], note['measure']) == ('recovered', 'characters') and 'location' not in note
            and note['extent'] is not None and 1 <= note['extent'] <= text.count('\ufffd')
            and not any(other.reason == form.REPLACED_CHARACTERS for other in others))
