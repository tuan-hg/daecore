"""Assemble one native document in the decoder: its text, units, links, anchors and notes."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from daecore.documents.native import form
from daecore.documents.native.pieces import Cell, Piece, PieceWriter, Written
from daecore.documents.native.table_grid import PlacedCell, TableGrid

# Notes kept back for those with no place, which hold what a full document adds: one per reason the decoders write.
UNPLACED_NOTES = 64


class NativeLimit(Exception):
    """The document's text, units or table spans exceed what one native document may hold."""


class NativeBuilder:
    def __init__(self, format: str, *, stand_in: str | None = None):
        self.format = format
        self._writer = PieceWriter(stand_in)
        self._parts: list[str] = []
        self._length = 0
        self._bytes = 0
        self._cells = 0
        self._units: list[dict] = []
        self._links: list[dict] = []
        self._anchors: list[dict] = []
        # Named places that wait for the next unit's start.
        self._pending: list[str] = []
        self._notes: dict[tuple, dict] = {}

    @property
    def has_text(self) -> bool:
        return bool(self._units)

    def heading(self, pieces: Iterable[Piece] | str, level: int, location: Mapping[str, Any], *,
                role: str | None = None) -> bool:
        """A heading of this level; False when it has no text."""
        written = self._writer.write([pieces] if isinstance(pieces, str) else pieces, single_line=True)
        return self._add('heading', written, location, level=max(1, min(level, form.LEVELS)), role=role)

    def block(self, kind: str, pieces: Iterable[Piece], location: Mapping[str, Any], *,
              role: str | None = None) -> bool:
        """A paragraph, list item, code block or note; False when it has no text."""
        return self._add(kind, self._writer.write(pieces, single_line=False), location, role=role)

    def _add(self, kind: str, written: Written, location: Mapping[str, Any], **more) -> bool:
        if not written.text:
            self._pending.extend(name for _offset, name in written.anchors)
            return False
        start = self._open_unit()
        self._write(written.text)
        self._place(start, written)
        self._units.append({'kind': kind, 'start': start, 'end': self._length, 'location': dict(location),
                            **{name: value for name, value in more.items() if value is not None}})
        return True

    def table(self, rows: Sequence[Sequence[Cell]], location: Mapping[str, Any]) -> bool:
        """A table from its authored cells, row by row; False when no cell holds text. A row with no text is left
        out."""
        grid = list(TableGrid(rows, self._writer.write, self._admit_cells))
        lines = [row for row in grid if any(cell.written.text for cell in row)]
        if not lines:
            self._pending.extend(name for cell in dict.fromkeys(cell for row in grid for cell in row)
                                 for _offset, name in cell.written.anchors)
            return False
        start = self._open_unit()
        cells: list[dict] = []
        # A cell shown again copies an authored cell only once that is written, and a row left out writes none.
        written: set[PlacedCell] = set()
        for number, line in enumerate(lines):
            for position, cell in enumerate(line):
                self._write(' | ' if position else '\n' if number else '')
                cells.append(self._table_cell(cell, copied=cell in written))
                written.add(cell)
        self._units.append({'kind': 'table', 'start': start, 'end': self._length, 'location': dict(location),
                            'cells': cells})
        return True

    def _admit_cells(self, count: int) -> None:
        self._cells += count
        if self._cells > form.CELLS:
            raise NativeLimit(f'extracted document table cell limit exceeded ({form.CELLS:,} cells)')

    def _table_cell(self, cell: PlacedCell, *, copied: bool) -> dict:
        start = self._write(cell.written.text)
        if not copied:
            self._place(start, cell.written)
        return {'start': start, 'end': self._length, 'row': cell.row, 'column': cell.column, 'rows': cell.rows,
                'columns': cell.columns, **({'inherited': True} if copied else {})}

    def anchor(self, name: str) -> None:
        """A named destination between units: it lands at the start of the next unit."""
        if kept := self._writer.name(name):
            self._pending.append(kept)

    def omit(self, reason: str, location: Mapping[str, Any] | None = None, *, extent: int | None = None,
             measure: str = 'parts') -> None:
        """Record content left out, adding to the same reason at the same place."""
        self._note({'kind': 'omission', 'reason': reason, 'measure': measure, 'extent': extent}, location)

    def recover(self, reason: str, location: Mapping[str, Any] | None = None, *, extent: int | None = None,
                measure: str = 'parts') -> None:
        """Record damage the decoder read past."""
        self._note({'kind': 'recovered', 'reason': reason, 'measure': measure, 'extent': extent}, location)

    def _note(self, note: dict, location: Mapping[str, Any] | None) -> None:
        key = note['kind'], note['reason'], note['measure'], tuple(sorted((location or {}).items()))
        if key not in self._notes and len(self._notes) >= form.NOTES - UNPLACED_NOTES:
            # Past the bound a note adds to its reason's note with no place, so every reason stays counted.
            key, location = (*key[:-1], ()), None
        held = self._notes.get(key)
        if held is None:
            self._open_note(key, note, location)
        elif held['extent'] is not None:
            held['extent'] = None if note['extent'] is None else held['extent'] + note['extent']

    def _open_note(self, key: tuple, note: dict, location: Mapping[str, Any] | None) -> None:
        if len(self._notes) >= form.NOTES:
            raise NativeLimit(f'extracted document note limit exceeded ({form.NOTES:,} notes)')
        self._notes[key] = {**note, 'location': dict(location)} if location else note

    def finish(self) -> dict:
        self._land_pending(self._length)
        if self._writer.replaced:
            self.recover(form.REPLACED_CHARACTERS, extent=self._writer.replaced, measure='characters')
            self._writer.replaced = 0
        return {'format': self.format, 'text': ''.join(self._parts), 'units': self._units, 'links': self._links,
                'anchors': self._anchors, 'notes': list(self._notes.values())}

    def _write(self, text: str) -> int:
        """Append text; return where it starts."""
        start = self._length
        self._bytes += len(text.encode('utf-8'))
        if self._bytes > form.TEXT_BYTES:
            raise NativeLimit(f'extracted document text limit exceeded ({form.TEXT_BYTES >> 20} MiB)')
        self._parts.append(text)
        self._length += len(text)
        return start

    def _open_unit(self) -> int:
        """Start a unit apart from the one before it, and land the named places that waited for it."""
        if len(self._units) >= form.UNITS:
            raise NativeLimit(f'extracted document unit limit exceeded ({form.UNITS:,} units)')
        if self._units:
            self._write('\n\n')
        self._land_pending(self._length)
        return self._length

    def _land_pending(self, offset: int) -> None:
        for name in self._pending:
            self._anchor(name, offset)
        self._pending.clear()

    def _place(self, start: int, written: Written) -> None:
        """Put the links and named places of text written at ``start`` where they lie in the document."""
        for lo, hi, target in written.links:
            if len(self._links) >= form.LINKS:
                raise NativeLimit(f'extracted document link limit exceeded ({form.LINKS:,} links)')
            self._links.append({'start': start + lo, 'end': start + hi, 'target': target})
        for offset, name in written.anchors:
            self._anchor(name, start + offset)

    def _anchor(self, name: str, offset: int) -> None:
        if len(self._anchors) >= form.ANCHORS:
            raise NativeLimit(f'extracted document anchor limit exceeded ({form.ANCHORS:,} anchors)')
        self._anchors.append({'name': name, 'offset': offset})
