"""Where each authored cell of a table lies, and which cells each row shows."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from daecore.documents.native import form
from daecore.documents.native.pieces import Cell, Written


@dataclass(frozen=True, slots=True, eq=False)
class PlacedCell:
    written: Written
    row: int
    column: int
    rows: int
    columns: int


class TableGrid:
    """Each cell takes the first grid column no earlier cell covers. A cell that spans rows is shown again, as an
    inherited copy, in each later row it covers."""

    def __init__(self, rows: Sequence[Sequence[Cell]], write: Callable[..., Written],
                 admit: Callable[[int], None]):
        self._rows = rows
        self._write = write
        # Told how many cells a placed cell adds, its copies included, before the grid grows by them.
        self._admit = admit
        # The cells an earlier row's spanning cell covers, by row and then column.
        self._covered: dict[int, dict[int, PlacedCell]] = {}

    def __iter__(self) -> Iterator[list[tuple[PlacedCell, bool]]]:
        """Each row's cells in column order, and whether the cell is an inherited copy."""
        for number, cells in enumerate(self._rows):
            yield list(self._row(number, deque(cells)))

    def _row(self, number: int, waiting: deque[Cell]) -> Iterator[tuple[PlacedCell, bool]]:
        above = self._covered.pop(number, {})
        column = 0
        while True:
            if (covering := above.get(column)) is not None:
                yield covering, True
                column += covering.columns
            elif waiting:
                placed = self._place(waiting.popleft(), number, column)
                yield placed, False
                column += placed.columns
            elif later := [covered for covered in above if covered > column]:
                column = min(later)
            else:
                return

    def _place(self, cell: Cell, row: int, column: int) -> PlacedCell:
        rows = max(1, min(cell.rows, form.SPAN, len(self._rows) - row))
        columns = max(1, min(cell.columns, form.SPAN))
        placed = PlacedCell(self._write(cell.pieces, single_line=True), row, column, rows, columns)
        self._admit(1 + (rows - 1) * columns)
        for below in range(row + 1, row + rows):
            self._covered.setdefault(below, {}).update(dict.fromkeys(range(column, column + columns), placed))
        return placed
