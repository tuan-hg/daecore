"""A web page's table as rows of authored cells, each with the rows and columns it spans."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import groupby
from operator import itemgetter

from daecore.document_extraction.readers.page_elements import is_hidden, tag_of
from daecore.documents.native.pieces import Cell, Piece

_ROW_GROUPS = frozenset({'thead', 'tbody', 'tfoot'})


def table_rows(table, read: Callable[..., list[Piece]], names: Callable[..., list[Piece]]) -> list[list[Cell]]:
    """The rows a page shows. A row's own names open its first cell."""
    rows = []
    for row, left in _rows_with_room(table):
        cells = [Cell(read(cell), _row_span(cell, left), _column_span(cell))
                 for cell in row if tag_of(cell) in {'td', 'th'}]
        if cells and (named := names(row)):
            cells[0] = Cell([*named, *cells[0].pieces], cells[0].rows, cells[0].columns)
        rows.append(cells)
    return rows


def stray_pieces(element, read: Callable[..., list[Piece]]) -> list[Piece]:
    """What a table holds outside its cells and captions, which a browser shows before the table."""
    pieces: list[Piece] = [element.text or '']
    for child in element:
        tag = tag_of(child)
        if tag in _ROW_GROUPS | {'tr'} and not is_hidden(child):
            pieces.extend(stray_pieces(child, read))
        elif tag not in {'td', 'th', 'caption'}:
            pieces.extend(read(child))
        pieces.append(child.tail or '')
    return pieces


def _rows_with_room(table) -> Iterator[tuple]:
    """Each row the table shows, and how many rows of its row group start at it: a cell spans rows only within its
    group."""
    shown = [(row, _group(row, table)) for row in table.iter('tr') if _belongs(row, table)]
    for _shared, members in groupby(shown, key=itemgetter(1)):
        rows = list(members)
        for index, (row, _shared) in enumerate(rows):
            yield row, len(rows) - index


def _belongs(row, table) -> bool:
    """Whether a row is shown, and is this table's rather than that of a table inside it."""
    around = list(row.iterancestors())
    return (next(parent for parent in around if tag_of(parent) == 'table') is table
            and not any(is_hidden(element) for element in (row, *around)))


def _group(row, table):
    parent = row.getparent()
    return parent if tag_of(parent) in _ROW_GROUPS else table


def _column_span(cell) -> int:
    try:
        return max(1, int(cell.get('colspan', '1')))
    except ValueError:
        return 1


def _row_span(cell, left: int) -> int:
    """A cell's row span inside its row group, which has ``left`` rows from the cell's own: a span of 0 reaches
    the group's last row, and no span passes it."""
    try:
        written = int(cell.get('rowspan', '1'))
    except ValueError:
        written = 1
    return left if written == 0 else max(1, min(written, left))
