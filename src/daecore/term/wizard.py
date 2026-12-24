"""Full-screen progress rendering, kept behind the terminal facade."""
from __future__ import annotations

import re
from dataclasses import replace

from daecore.term._console import console_for
from daecore.term.capabilities import live_width
from daecore.term.events import ProgressEvent
from daecore.term.formatting import fmt_secs
from daecore.term.rendering import step_rows
from daecore.term.running import Redrawn, Running
from daecore.term.wrapping import visible_len

_STATUS = {'ok': 'ok', 'failed': 'fail', 'unfinished': 'warn'}


def literal_transcript_line(line):
    """Retain literal child data without lending it terminal controls."""
    from rich.ansi import AnsiDecoder

    # Preserve non-CR/LF separators before Rich can strip them; decode supported
    # styling and escape any remaining ESC, including incomplete sequences.
    literal = ''.join(char if char.isprintable() or char == '\x1b'
                      else char.encode('unicode_escape').decode('ascii') for char in line)
    return AnsiDecoder().decode_line(literal).plain.replace('\x1b', r'\x1b')


def key_hints(hints, width):
    """The footer's key hints as styled fragments: each key in bold, its
    action dim, pairs joined by a dot and kept whole as the footer reflows."""
    fragments, used = [], 0
    for key, action in hints:
        size = visible_len(key) + 1 + visible_len(action)
        if used and used + 3 + size > width:
            fragments.append(('', '\n'))
            used = 0
        elif used:
            fragments.append(('class:dim', ' · '))
            used += 3
        fragments += [('class:key', key), ('class:dim', ' ' + action)]
        used += size
    return fragments


def step_line(steps, current, width):
    """The header: the flow's name, with its steps beside it when the row
    holds both and beneath it on a narrower terminal. The current step is
    bold, finished steps plain and later ones dim."""
    name = 'Daecore setup'
    trail = []
    for index, step in enumerate(steps):
        if trail:
            trail.append(('class:dim', ' · '))
        trail.append(('class:step' if index == current else '' if index < current else 'class:dim', step))
    size = sum(visible_len(text) for _style, text in trail)
    gap = width - 2 - len(name) - size
    if gap >= 2:
        return [('class:brand', '  ' + name), ('', ' ' * gap), *trail, ('', '\n')]
    return [('class:brand', '  ' + name), ('', '\n  '), *trail, ('', '\n')]


# Open or leave the terminal's second screen, and show or hide its cursor.
_SCREEN_CODES = re.compile(r'\x1b\[\?(?:1049|25)[hl]')


class OwnScreen:
    """The terminal's second screen, held open while a command draws on it with more than one library.

    Each library opens and leaves that screen by itself, and in between the shell behind it would show through. Here
    their codes for it go nowhere: it opens once, without a cursor, and leaves once."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def __enter__(self) -> OwnScreen:
        self._stream.write('\x1b[?1049h\x1b[H\x1b[?25l')
        self._stream.flush()
        return self

    def __exit__(self, *_error) -> None:
        self._stream.write('\x1b[?25h\x1b[?1049l')
        self._stream.flush()

    def write(self, text: str) -> int:
        self._stream.write(_SCREEN_CODES.sub('', text))
        return len(text)

    def __getattr__(self, name: str):
        if name == 'buffer':
            # A library that finds the bytes beneath the text writes there, past this screen.
            raise AttributeError(name)
        return getattr(self._stream, name)


def progress_screen(stream, render):
    from rich.live import Live

    # Twenty repaints a second show each loader frame for the same time.
    return Live(console=console_for(stream, interactive=True), get_renderable=render,
                screen=True, refresh_per_second=20, redirect_stdout=False, redirect_stderr=False)


def finished_steps(completed, *, limit, stream):
    """The newest ``limit`` finished steps as every command shows them, after how many came before."""
    shown = completed[-limit:]
    rows = [f'    {len(completed) - len(shown)} earlier steps completed'] if len(shown) < len(completed) else []
    for label, result, seconds in shown:
        rows += step_rows(_STATUS.get(result.status, 'skip'), label, detail=result.note or None,
                          elapsed=fmt_secs(seconds) if seconds is not None else None, stream=stream)
    return rows


class StepRow:
    """The step in progress: what it does now in its own name's place, with a bar while that is measured, and beneath
    it the work inside that. The time is always the step's own."""

    def __init__(self, stream, *, since: float) -> None:
        self._stream, self._row = stream, Redrawn(stream, since=since)

    def draw(self, label: str, nested: tuple[Running, ...], *, began: float) -> str:
        return self._row.draw(_shown(label, nested), live_width(self._stream), began=began)

    def rest(self) -> None:
        """A page with a question took the screen, or setup ended."""
        self._row.rest()


def _shown(label: str, nested: tuple[Running, ...]) -> Running:
    if not nested:
        return Running(ProgressEvent(label))
    first, last = nested[0], nested[-1]
    if last is first or last.is_measured:
        return last
    return Running(replace(first.event, place=' — '.join(filter(None, last.words))))


def progress_frame(rows, *, place):
    """Setup's full screen while it works: its name and ``place``, then ``rows`` of terminal text, and how to stop it."""
    from rich.console import Group
    from rich.layout import Layout
    from rich.text import Text

    head = Text.assemble(('  Daecore setup', 'bold'), (f'   {place}' if place else '', 'dim'))
    layout = Layout()
    layout.split_column(Layout(Group(head, Text(''), Text.from_ansi('\n'.join(rows)))), Layout(
        Text.assemble('  ', ('ctrl-c', 'bold'), (' stops setup; finished steps are kept', 'dim')), size=3))
    return layout
