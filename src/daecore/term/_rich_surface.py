"""Rich-backed specialist renderers kept behind the terminal facade."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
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


def live_loop(render: Callable[[], Any], *, refresh_sec: float) -> int:
    """Refresh one specialist renderable until the operator interrupts."""
    from rich.console import Console
    from rich.live import Live

    console = Console()
    try:
        with Live(
            render(),
            console=console,
            refresh_per_second=max(1.0, 1.0 / refresh_sec),
            screen=False,
            redirect_stdout=False,
            redirect_stderr=False,
        ) as live:
            while True:
                time.sleep(refresh_sec)
                live.update(render())
    except KeyboardInterrupt:
        return 0


__all__ = ['escape_markup', 'live_loop', 'rich_table']
