"""Header admission, cell allocation and row labels shared by CSV consumers."""
from collections.abc import Iterable, Iterator, Sequence

from daecore.input_budget import MAX_SECTION_CHARS, charge

_CSV_MAX_COLUMNS = 128
_CSV_DEFAULT_ROWS_PER_CHUNK = 25
_CSV_MAX_ROWS_PER_CHUNK = 1_000


def csv_row_limit(raw: object) -> int:
    """Resolve the declared row cap for a passage. It never limits the reader."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        return _CSV_DEFAULT_ROWS_PER_CHUNK
    return min(_CSV_MAX_ROWS_PER_CHUNK, max(1, raw))


def csv_input_lines(lines: Iterable[str]) -> Iterator[str]:
    """Reserve field storage before csv.reader allocates it. Quoted commas make the bound conservative."""
    for line in lines:
        charge(allocation=(line.count(',') + 1) * 96)
        yield line


def csv_header_error(header: Sequence[str]) -> str | None:
    if len(header) > _CSV_MAX_COLUMNS:
        return 'csv_header_too_wide'
    if any(not column for column in header):
        return 'csv_blank_header'
    if len({column.casefold() for column in header}) != len(header):
        return 'csv_duplicate_header'
    if len(f'row: 1\ncolumns: {", ".join(header)}\n') >= MAX_SECTION_CHARS:
        return 'csv_header_render_too_large'
    return None


def render_csv_row(header: Sequence[str], row: Iterable[str], row_number: int) -> str:
    lines = [f'row: {row_number}']
    lines.extend(f'{column}: {value}' for column, value in zip(header, row, strict=True))
    return '\n'.join(lines)
