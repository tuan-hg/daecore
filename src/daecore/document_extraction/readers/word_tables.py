"""A Word table as rows of authored cells."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from daecore.document_extraction.readers.office_xml import positive
from daecore.document_extraction.readers.word_xml import W, final_children
from daecore.documents.native.pieces import Cell, Piece, has_words


@dataclass(frozen=True, slots=True)
class _GridCell:
    column: int
    width: int
    # ``restart`` starts a vertical merge and ``continue`` lies under it.
    merge: str | None
    pieces: list[Piece]


def table_rows(table, read: Callable[..., list[Piece]]) -> list[list[Cell]]:
    """A cell that continues a vertical merge is covered by the cell that starts it. Without one above, it is a cell
    like any other."""
    rows = [_row(row, read) for row in final_children(table)
            if row.tag == W + 'tr' and row.find(f'{W}trPr/{W}del') is None]
    heights = {(number, cell.column): _height(rows, number, cell) for number, row in enumerate(rows) for cell in row}
    covered = {(number + below, column) for (number, column), height in heights.items() for below in range(1, height)}
    return [[Cell(cell.pieces, heights[number, cell.column], cell.width) for cell in row
             if (number, cell.column) not in covered] for number, row in enumerate(rows)]


def _row(row, read: Callable[..., list[Piece]]) -> list[_GridCell]:
    cells = []
    column = 0
    # A row can leave out its first grid columns; its cells start after them.
    skipped = row.find(f'{W}trPr/{W}gridBefore')
    if skipped is not None:
        column = positive(skipped.get(W + 'val'))
        cells.append(_GridCell(0, column, None, []))
    for cell in final_children(row):
        if cell.tag != W + 'tc' or cell.find(f'{W}tcPr/{W}cellDel') is not None:
            continue
        span = cell.find(f'{W}tcPr/{W}gridSpan')
        merge = cell.find(f'{W}tcPr/{W}vMerge')
        width = positive(None if span is None else span.get(W + 'val'))
        cells.append(_GridCell(column, width, None if merge is None else merge.get(W + 'val', 'continue'),
                               _cell_pieces(cell, read)))
        column += width
    return cells


def _height(rows: list[list[_GridCell]], number: int, cell: _GridCell) -> int:
    height = 1
    if cell.merge == 'restart':
        while number + height < len(rows) and any(below.column == cell.column and below.merge == 'continue'
                                                  for below in rows[number + height]):
            height += 1
    return height


def _cell_pieces(cell, read: Callable[..., list[Piece]]) -> list[Piece]:
    """A cell's paragraphs, and the cells of a table inside it, apart by `` / ``; an empty one keeps only its
    names."""
    pieces: list[Piece] = []
    for part in _cell_parts(cell, read):
        if not has_words(part):
            pieces.extend(piece for piece in part if not isinstance(piece, str) and piece[0] == 'anchor')
            continue
        if any(isinstance(piece, str) or piece[0] == 'link' for piece in pieces):
            pieces.append(' / ')
        pieces.extend(part)
    return pieces


def _cell_parts(cell, read: Callable[..., list[Piece]]):
    for child in final_children(cell):
        if child.tag == W + 'tbl':
            yield from (inner.pieces for row in table_rows(child, read) for inner in row)
        elif child.tag == W + 'p':
            yield read(child)
