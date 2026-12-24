"""What the live row says is running at the moment a slow step begins."""
from __future__ import annotations

import sys


def row_now() -> str | None:
    """The work the live row names now, or ``None`` when no row would show."""
    from daecore.term import live_region

    row = live_region.row_of(sys.stdout)
    return row.top.event.label if row is not None and row.top is not None else None


def note_row(monkeypatch, owner, name: str, seen: list, *, returns=...) -> None:
    """Add ``(name, row)`` to ``seen`` each time ``owner.name`` is called, then run it or give ``returns``."""
    real = getattr(owner, name)

    def noted(*args, **kwargs):
        seen.append((name, row_now()))
        return real(*args, **kwargs) if returns is ... else returns

    monkeypatch.setattr(owner, name, noted)
