"""Rich-backed specialist renderers kept behind the terminal facade."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def rich_table(
    *,
    title: str,
    columns: Sequence[tuple[str, dict[str, Any]]],
    rows: Sequence[Sequence[str]],
):
    """Build a Rich table without exposing Rich imports to command modules."""
    from rich.table import Table

    table = Table(title=title, show_header=True, header_style='bold')
    for label, options in columns:
        table.add_column(label, **options)
    for row in rows:
        table.add_row(*row)
    return table


def escape_markup(value: object) -> str:
    """Escape operator-controlled text before embedding it in Rich markup."""
    from rich.markup import escape

    return escape(str(value))


__all__ = ['escape_markup', 'rich_table']
