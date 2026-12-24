"""One piece of work in progress, and the rows that show it at every terminal width."""
from __future__ import annotations

import time

from daecore.term.capabilities import glyph, style, use_unicode
from daecore.term.events import ProgressEvent
from daecore.term.formatting import fmt_eta_coarse, fmt_secs, measured
from daecore.term.loader import LABEL_COLUMN, lead, working
from daecore.term.styled_text import with_elapsed, with_reason
from daecore.term.tables import bar_cells
from daecore.term.wrapping import visible_len, wrap_row

_HANG = ' ' * LABEL_COLUMN
_CELLS = 24


class Running:
    """One piece of work in progress. Its clock starts once; a ``passing`` one, a routine event, shows
    only until its flow or other work moves on. ``told`` is what the last line about it showed, on a
    terminal that gets lines."""

    def __init__(self, event: ProgressEvent, *, began: float | None = None, passing: bool = False) -> None:
        self.event = event
        self.began = time.monotonic() if began is None else began
        self.passing = passing
        self.told: tuple | None = None
        self._heard = self.began

    @property
    def words(self) -> tuple[str, str]:
        """Its label and detail: work that says the same is the same step."""
        return self.event.label, self.event.note

    @property
    def is_measured(self) -> bool:
        return self.event.done is not None

    def update(self, event: ProgressEvent) -> None:
        self.event, self._heard = event, time.monotonic()

    def left(self, now: float) -> str:
        """The time that remains, counted down since it was estimated."""
        return '' if self.event.left is None else fmt_eta_coarse(self.event.left - (now - self._heard))

    def rows(self, *, width: int, stream, mark: str = '') -> str:
        """The work as it stands now, with ``mark``, the loader's frame, before work that is not measured."""
        now = time.monotonic()
        elapsed = fmt_secs(max(0.0, now - self.began))
        event = self.event
        if not self.is_measured:
            body = with_reason(with_elapsed(working(event.label), elapsed, stream), event.note or None, stream)
            return wrap_row(body, width, prefix=lead(stream) + mark + ' ', hang=_HANG)
        body = with_elapsed(working(event.label), elapsed, stream)
        if event.total is None:
            rows = _count_rows(body, event, width=width, mark=mark, stream=stream)
        else:
            left = self.left(now)
            rows = _bar_rows(with_elapsed(body, f'{left} left' if left else '', stream), event, width=width, stream=stream)
        _trail(rows, (event.place, event.note), width, stream)
        return '\n'.join([*_heading(event.heading, width, stream), *rows])


def _bar_rows(body: str, event: ProgressEvent, *, width: int, stream) -> list[str]:
    """Measured work: its bar beside its words while both fit, and beneath them otherwise."""
    percent = f'{event.done * 100 // event.total if event.total else 0}%'
    meta = f'{measured(event.done, event.total, unit=event.unit)} {glyph("·", stream)} {percent}' if event.counts else percent
    room = width - LABEL_COLUMN
    edges = 0 if use_unicode(stream) else 2
    beside = room - visible_len(body) - len(meta) - 4 - edges
    cells = max(6, min(_CELLS, beside if beside >= 6 else room - len(meta) - 2 - edges))
    drawn = bar_cells(event.done, event.total, cells, stream=stream) + '  ' + style(meta, 'dim', stream=stream)
    return [_wrapped(row, width) for row in ([f'{body}  {drawn}'] if beside >= 6 else [body, drawn])]


def _count_rows(body: str, event: ProgressEvent, *, width: int, mark: str, stream) -> list[str]:
    """Work without a known total: the loader and what was counted so far."""
    body += style(f' {glyph("·", stream)} {event.done:,} {event.tally}', 'dim', stream=stream)
    prefix = ' ' * (LABEL_COLUMN - visible_len(mark) - 1) + mark + ' '
    return [wrap_row(body, width, prefix=prefix, hang=_HANG)]


def _wrapped(text: str, width: int) -> str:
    return wrap_row(text, width, prefix=_HANG, hang=_HANG)


def _trail(rows: list[str], texts, width: int, stream) -> None:
    """Continue the last row with each dim text while it fits, otherwise on a row of its own."""
    for text in filter(None, texts):
        if visible_len(rows[-1].split('\n')[-1]) + 2 + visible_len(text) <= width:
            rows[-1] += '  ' + style(text, 'dim', stream=stream)
        else:
            rows.append(_wrapped(style(text, 'dim', stream=stream), width))


def _heading(heading: tuple[str, str | None] | None, width: int, stream) -> list[str]:
    """What measured work is on, above its row: a bold title and its dim detail."""
    if heading is None:
        return []
    title, detail = heading
    line = '  ' + style(title, 'bold', stream=stream)
    if detail:
        line += style(f' {glyph("·", stream)} {detail}', 'dim', stream=stream)
    return [wrap_row(line, width, hang='  ')]
