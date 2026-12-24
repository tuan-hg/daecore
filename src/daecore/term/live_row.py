"""The one row a stream shows while work runs, and how each kind of output shows it.

Work that starts goes on top of what already runs and comes off when it ends, so nested work borrows the
row and gives it back. A colour UTF-8 terminal redraws the row in place. An interactive terminal that cannot
gets one line for each step that passes its first second, and one for each further tenth of measured work.
Captured output gets nothing here: it receives only settled rows, unless the process that captures it draws them.
"""
from __future__ import annotations

import time
from contextlib import suppress

from daecore.term.capabilities import LiveDimensions, use_color, use_unicode
from daecore.term.events import ProgressEvent
from daecore.term.live_region import (
    _ROWS,
    _acquire_live,
    _release_live,
    _start_renderer,
    _stop_renderer,
    row_of,
)
from daecore.term.loader import Hold, appear_at, plain_line
from daecore.term.output import is_terminal
from daecore.term.relay import RelayDisplay, has_a_reader
from daecore.term.running import Canvas, Redrawn, Running
from daecore.term.safety import safe_text


class Silent:
    """Captured output, and a terminal whose screen another view owns."""

    def show(self, running: Running | None) -> None:
        """Nothing is drawn; the work's settled rows tell its result."""

    def changed(self) -> None:
        """Nothing is drawn."""

    def close(self) -> None:
        """Nothing is held."""


class _Lines:
    """An interactive terminal that cannot animate: every line written stays."""

    def __init__(self, stream) -> None:
        self._s = stream
        self._width = LiveDimensions(stream)
        self._running: Running | None = None
        self._hold: Hold | None = None
        self._last: str | None = None  # the last step that got its line

    def show(self, running: Running | None) -> None:
        if running is self._running or (running is not None and running.passing):
            return  # A line for a routine event would read as work still running.
        self._leave()
        self._running = running
        if running is not None and not running.is_measured and running.event.label != self._last:
            # Returning to a step after other work or output gives it a fresh second.
            self._tell_at(time.monotonic())

    def changed(self) -> None:
        """A bar gets a line for each tenth of its work, and a running count gets one."""
        running = self._running
        if running is None or not running.is_measured:
            return
        if running.told is not None:
            self._tell_progress(running)
        elif self._hold is None or self._hold.written:
            self._tell_at(running.began)

    def _tell_progress(self, running: Running) -> None:
        event = running.event
        if event.total and (event.done == event.total or self._frame(running) != running.told):
            self._s.write(self._line())
            self._s.flush()

    def _frame(self, running: Running) -> tuple:
        return running.event.tenth or 0, self._width.read()

    def _tell_at(self, since: float) -> None:
        self._hold = Hold(self._s, self._line, at=appear_at(since))
        self._hold.start()

    def _line(self) -> str:
        running = self._running
        if not running.is_measured:
            return plain_line(*running.words, self._s)
        running.told = self._frame(running)
        return running.rows(Canvas(self._s, self._width.read())) + '\n'

    def _leave(self) -> None:
        hold, self._hold = self._hold, None
        if hold is not None and hold.cancel():
            self._last = self._running.event.label

    def close(self) -> None:
        self._leave()
        self._running = None


class _Animated:
    """A colour UTF-8 terminal: one row, redrawn in place from ``since`` on."""

    def __init__(self, stream, since: float) -> None:
        self._s, self._since = stream, since
        self._row = Redrawn(stream, since=since)
        self._running: Running | None = None
        self.live = None

    def show(self, running: Running | None) -> None:
        self._running = running
        if running is None:
            self._clear()
        elif self.live is None:
            from daecore.term._console import live_row

            self.live = _start_renderer(self._s, live_row(self._s, self._drawn, self._signature))
        else:
            self.live.refresh()

    def changed(self) -> None:
        """The row redraws many times a second, so a new count needs no redraw of its own."""

    def _drawn(self, width: int) -> str:
        running = self._running
        return '' if running is None or time.monotonic() < self._since else self._row.draw(running, width)

    def _signature(self) -> tuple:
        """What a row taller than the terminal is written again for: another step, or a tenth of its work."""
        running = self._running
        if running is None:
            return ()
        return *running.words, running.event.tenth if running.event.total else running.event.done

    def _clear(self) -> None:
        live, self.live = self.live, None
        if live is not None:
            _stop_renderer(self._s, live)
        self._row.rest()

    def close(self) -> None:
        self._running = None
        try:
            self._clear()
        finally:
            _release_live(self._s)


def _display_for(stream, since: float):
    if not is_terminal(stream):
        return RelayDisplay(stream) if has_a_reader(stream) else Silent()
    if not (use_color(stream) and use_unicode(stream)):
        return _Lines(stream)
    return _Animated(stream, since) if _acquire_live(stream) else Silent()


class LiveRow:
    """The work in progress on one stream, newest on top, and the display that shows it."""

    def __init__(self, stream, *, began: float | None = None, display=None) -> None:
        self.stream = stream
        self._work: tuple[Running, ...] = ()
        self._pauses = 0
        since = appear_at(time.monotonic() if began is None else began)
        self._display = _display_for(stream, since) if display is None else display
        _ROWS[id(stream)] = self

    @property
    def work(self) -> tuple[Running, ...]:
        """Everything in progress, outermost first."""
        return self._work

    @property
    def top(self) -> Running | None:
        """The work the row shows."""
        return self._work[-1] if self._work else None

    def add(self, running: Running) -> None:
        """Show ``running`` above the work already in progress, until :meth:`remove`."""
        try:
            self._change([*self._settled(), running])
        except BaseException:
            # An interrupted start never reaches its owner's end, so it leaves nothing behind.
            with suppress(BaseException):
                self.remove(running)
            raise

    def remove(self, running: Running) -> None:
        self._change([item for item in self._settled() if item is not running])

    def swap(self, old: Running | None, new: Running) -> None:
        """Move one piece of work on to its next step, in place, or start with it."""
        if old is None:
            self.add(new)
        else:
            self._change([new if item is old else item for item in self._settled()])

    def mention(self, event: Running, *, above: Running | None) -> None:
        """Show a routine event just above its flow's own work and beneath anything nested in that."""
        work = self._settled()
        at = work.index(above) + 1 if above in work else 0
        self._change([*work[:at], event, *work[at:]])

    def _settled(self) -> list[Running]:
        """The work in progress. A routine event is over as soon as anything else changes."""
        return [running for running in self._work if not running.passing]

    def _change(self, work: list[Running]) -> None:
        self._work = tuple(work)
        self._draw()

    def update(self, running: Running, event: ProgressEvent) -> None:
        """Take a new count, note or place for ``running``."""
        running.update(event)
        if running is self.top and not self._pauses:
            self._display.changed()

    def _draw(self) -> None:
        shown = None if self._pauses else self.top
        if shown is not None:
            # Work inside a numbered step belongs to that step.
            shown.step = next((running.event.step for running in reversed(self._work) if running.event.step), '')
        try:
            self._display.show(shown)
        except Exception:  # noqa: BLE001 - a broken display never stops the work it shows
            with suppress(Exception):
                self._display.close()
            self._display = _Lines(self.stream)
            self._display.show(shown)

    def pause(self) -> None:
        """Leave the terminal to other output until :meth:`resume`."""
        self._pauses += 1
        try:
            self._draw()
        except BaseException:
            self.resume()
            raise

    def resume(self) -> None:
        self._pauses -= 1
        self._draw()

    def close(self) -> None:
        """End the row. Work that still runs above it shows nothing from now on."""
        if _ROWS.get(id(self.stream)) is self:
            del _ROWS[id(self.stream)]
        display, self._display = self._display, Silent()
        self._work = ()
        display.close()


class RowUse:
    """A stream's row for as long as one command or step uses it: the row already open there, or a new
    one that closes with it."""

    def __init__(self, stream, *, began: float | None = None) -> None:
        row = row_of(stream)
        self._own = row is None
        self.row: LiveRow = LiveRow(stream, began=began) if row is None else row

    def close(self) -> None:
        if self._own:
            self.row.close()


class Shown:
    """One piece of work on a row, from its start to its end."""

    def __init__(self, row: LiveRow, running: Running) -> None:
        self._row = row
        self.running = running

    def __enter__(self) -> Shown:
        self._row.add(self.running)
        return self

    def __exit__(self, *_error) -> None:
        self._row.remove(self.running)

    def become(self, label: str, detail: str | None = None, *, began: float | None = None) -> None:
        """Move on to the next step in the same row, timed from ``began`` when it belongs to the step before it. The
        same step again changes nothing, so its time keeps running."""
        following = unmeasured(label, detail, began=began or start_of(self.running, label))
        if following.words != self.running.words:
            before, self.running = self.running, following
            self._row.swap(before, following)

    def update(self, event: ProgressEvent) -> None:
        self._row.update(self.running, event)


def unmeasured(label: str, detail: str | None = None, *, step: str = '', **options) -> Running:
    """Work that is not measured, as the row shows it."""
    return Running(ProgressEvent(safe_text(label), note=safe_text(detail or ''), step=step), **options)


def start_of(before: Running | None, label: str) -> float | None:
    """When the step that ``before`` shows began, if ``label`` is still that step with something new to say. Its time
    then goes on."""
    return before.began if before is not None and before.event.label == safe_text(label) else None
