"""One piece of work in progress, and the rows that show it at every terminal width.

Each part keeps its place while the work runs: the loader in the margin, the words, their time in whole seconds,
the bar, the count and the time left.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from daecore.term.capabilities import glyph, style, use_unicode
from daecore.term.events import ProgressEvent
from daecore.term.formatting import fmt_clock, fmt_eta_coarse, measured
from daecore.term.loader import LABEL_COLUMN, frame, lead, working
from daecore.term.styled_text import with_elapsed, with_reason
from daecore.term.tables import bar_cells
from daecore.term.taskbar import Taskbar
from daecore.term.wrapping import visible_len, wrap_row

_TEXT = ' ' * LABEL_COLUMN
_CONTINUED = _TEXT + '  '
# Room for the longest time beside the words, such as `` · 12m 04s``, and for the longest text after a count, such as
# `` ·  52% · ~20 min left``, so nothing moves as they change.
_CLOCK = 10
_AFTER_COUNT = 22
_CELLS, _FEWEST = 24, 10
_GLIDE = 0.4
"""Seconds a bar takes to reach a new count."""
_SILENCE = 10.0
"""Seconds without a new count after which a row says that nothing arrives."""


@dataclass(frozen=True)
class Canvas:
    """Where a row is drawn. ``mark`` is the loader's frame, on a row that is redrawn; a row without one stays as
    written. ``column`` is where the command's earlier bars started."""

    stream: object
    width: int
    mark: str = ''
    column: int = 0

    def dim(self, text: str) -> str:
        return style(text, 'dim', stream=self.stream)

    def row(self, text: str) -> str:
        """Text in the shared column. What does not fit continues two columns deeper."""
        return wrap_row(text, self.width, prefix=_TEXT, hang=_CONTINUED)

    def leading(self, text: str) -> str:
        """The row that carries the loader."""
        prefix = lead(self.stream) + self.mark + ' ' if self.mark else _TEXT
        return wrap_row(text, self.width, prefix=prefix, hang=_CONTINUED)

    def ending(self, text: str) -> str:
        """The end of a place too long for one row, because the end of a path says most."""
        room = self.width - LABEL_COLUMN
        if visible_len(text) <= room:
            return self.row(self.dim(text))
        cut = glyph('…', self.stream)
        start, room = len(text), room - visible_len(cut)
        while start and (room := room - visible_len(text[start - 1])) >= 0:
            start -= 1
        return self.row(self.dim(cut + text[start:]))


class Running:
    """One piece of work in progress. Its clock starts once; a ``passing`` one, a routine event, shows
    only until its flow or other work moves on. ``told`` is what the last line about it showed, on a
    terminal that gets lines, and ``step`` the command's numbered step that it is part of."""

    def __init__(self, event: ProgressEvent, *, began: float | None = None, passing: bool = False) -> None:
        self.event = event
        self.began = time.monotonic() if began is None else began
        self.passing = passing
        self.told: tuple | None = None
        self.step = event.step
        self._heard = self._counted = time.monotonic()
        self._from = event.reach

    @property
    def words(self) -> tuple[str, str]:
        """Its label and detail: work that says the same is the same step."""
        return self.event.label, self.event.note

    @property
    def is_measured(self) -> bool:
        return self.event.done is not None

    @property
    def column(self) -> int:
        """Where a bar or a count can start: after its words and room for their time."""
        return visible_len(working(self.event.label)) + _CLOCK

    def update(self, event: ProgressEvent) -> None:
        now = time.monotonic()
        if self.is_measured and event.reach != self.event.reach:
            self._from, self._counted = self._reached(now), now
        self.event, self._heard = event, now

    def _reached(self, now: float) -> float:
        """The count its bar shows: it glides to a new one, because work that ends in bursts would make it jump."""
        return self._from + (self.event.reach - self._from) * min(1.0, (now - self._counted) / _GLIDE)

    def _left(self, now: float) -> str:
        """The time that remains, counted down since it was estimated."""
        left = '' if self.event.left is None else fmt_eta_coarse(self.event.left - (now - self._heard))
        return f'{left} left' if left else ''

    def rows(self, canvas: Canvas, *, began: float | None = None) -> str:
        """The work as it stands now. ``began`` replaces its own start, on a screen that times the step around it."""
        now, event = time.monotonic(), self.event
        elapsed = fmt_clock(now - (self.began if began is None else began))
        words = with_elapsed(working(event.label), elapsed, canvas.stream)
        if self.is_measured:
            rows = self._measured(words, now, canvas)
        else:
            rows = [canvas.leading(self._unmeasured(words, canvas))]
        if event.heading is not None:
            title, detail = event.heading
            rows.insert(0, canvas.row(with_elapsed(style(title, 'bold', stream=canvas.stream), detail or '', canvas.stream)))
        if event.place:
            rows.append(canvas.ending(event.place))
        return '\n'.join(rows)

    def _unmeasured(self, words: str, canvas: Canvas) -> str:
        """Its words with the command's step and what it does now. The step is the first thing a narrow row gives up."""
        numbered = with_reason(with_elapsed(words, self.step, canvas.stream), self.event.note or None, canvas.stream)
        if visible_len(numbered) <= canvas.width - LABEL_COLUMN:
            return numbered
        return with_reason(words, self.event.note or None, canvas.stream)

    def _measured(self, words: str, now: float, canvas: Canvas) -> list[str]:
        """Its count beside its words, with a bar between them when the total is known. The bar starts where earlier
        ones did if it fits there, and takes a row of its own when it fits nowhere beside the words."""
        event = self.event
        if event.total is None:
            return [canvas.leading(_padded(words, self.column) + canvas.dim(f'{event.done:,} {event.tally}'))]
        full = measured(event.total, event.total, unit=event.unit)
        ends = 0 if use_unicode(canvas.stream) else 2
        after = visible_len(event.tally) + 1 if event.tally else _AFTER_COUNT
        room = canvas.width - LABEL_COLUMN - ends - 2 - len(full) - after
        columns = (max(canvas.column, self.column), self.column)
        start = next((column for column in columns if room - column - 2 >= _FEWEST), None)
        cells = max(6, min(_CELLS, room if start is None else room - start - 2))
        reached = self._reached(now) if canvas.mark else event.reach
        bar = bar_cells(reached, event.total, cells, stream=canvas.stream) + '  ' + canvas.dim(self._tail(full, now, canvas))
        if start is None:
            return [canvas.leading(words), canvas.row(bar)]
        return [canvas.leading(_padded(words, start) + bar)]

    def _tail(self, full: str, now: float, canvas: Canvas) -> str:
        """What follows the bar: the count, as wide as its last one, then what stops the work, what is counted, or the
        share and the time left."""
        event = self.event
        count = measured(event.done, event.total, unit=event.unit).rjust(len(full))
        stopped = self._stopped(now)
        if event.tally and not stopped:
            return f'{count} {event.tally}'
        share = f'{event.done * 100 // event.total if event.total else 0}%'
        rest = (stopped,) if stopped else (share.rjust(4), self._left(now))
        return f' {glyph("·", canvas.stream)} '.join(filter(None, (count, *rest)))

    def _stopped(self, now: float) -> str:
        """Why the count does not move. A download that is silent looks like a slow one otherwise."""
        silent = now - self._counted
        if self.event.note or not self.event.remote or silent < _SILENCE:
            return self.event.note
        return f'no data for {fmt_clock(silent)}'


def _padded(words: str, column: int) -> str:
    return words + ' ' * (column + 2 - visible_len(words))


class Redrawn:
    """The running row of one command, drawn again and again: the loader turns by the clock from ``since`` on, and
    every bar starts where the one with the longest words did. The terminal's tab and taskbar button follow it until
    :meth:`rest`."""

    def __init__(self, stream, *, since: float) -> None:
        self._s, self._since, self._column = stream, since, 0
        self._taskbar = Taskbar(stream)

    def rest(self) -> None:
        """Nothing runs now, or a question waits for its answer."""
        self._taskbar.clear()

    def draw(self, running: Running, width: int, *, began: float | None = None) -> str:
        self._taskbar.show(running.event)
        if running.event.total is not None:
            self._column = max(self._column, running.column)
        mark = style(frame(time.monotonic() - self._since, self._s), 'bold', stream=self._s)
        return running.rows(Canvas(self._s, width, mark, self._column), began=began)
