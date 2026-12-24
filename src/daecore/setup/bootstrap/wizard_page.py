"""One page of setup's wizard on the screen: its text, how it scrolls and what its keys do."""
from __future__ import annotations

import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING

from prompt_toolkit import application
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.output.defaults import create_output
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from daecore import term
from daecore.setup.bootstrap.types import InstallBack
from daecore.term.wizard import key_hints

if TYPE_CHECKING:
    from daecore.setup.bootstrap.wizard import Page

_GUTTER = 2
# Weight and dimming only, so the wizard follows the terminal's theme;
# colour stays on the caution mark.
_STYLES = {'brand': 'bold', 'title': 'bold', 'focus': 'bold', 'key': 'bold', 'step': 'bold',
           'mark': 'bold', 'dim': 'dim', 'warn': 'ansiyellow'}


class _Choice:
    """A row a person can select, with its note and the lines that always stand beneath it."""

    def __init__(self, key, label: str, note: str | None = None, checked: bool = False, extra=()) -> None:
        self.key, self.label, self.checked = key, label, checked
        self.note, self.extra = note or '', tuple(extra)

    def stands_beside(self, room: int) -> bool:
        """Whether ``room`` cells after the label hold the whole note."""
        return '\n' not in self.note and get_cwidth(self.note) <= room


class _QuietScrollbar(ScrollbarMargin):
    """The scrollbar keeps its column and is drawn only when the page
    scrolls, so the text never moves when it appears."""

    def __init__(self, needed: Callable[[], bool]) -> None:
        super().__init__(display_arrows=True)
        self._needed = needed

    def create_margin(self, window_render_info, width, height):
        return super().create_margin(window_render_info, width, height) if self._needed() else []


class _KeepsLastRow:
    """A terminal without its last row. A page that ends moves past the last row it has, and that would scroll the
    screen before the next page draws."""

    def __init__(self, output) -> None:
        self._output = output

    def get_size(self) -> Size:
        size = self._output.get_size()
        return Size(rows=max(1, size.rows - 1), columns=size.columns)

    def __getattr__(self, name: str):
        return getattr(self._output, name)


def _row_starts(line: str, width: int) -> list[int]:
    """The column where each drawn row of a line begins, in rendered cells."""
    starts, cells = [0], 0
    for column, char in enumerate(line):
        size = get_cwidth(char)
        if cells + size > width:
            # The window measures text *before* the cursor. Inside the wrapped
            # row, its first cell is not mistaken for the end of the row above.
            starts.append(column + 1)
            cells = 0
        cells += size
    return starts


class PageView:
    """A page as it stands on the screen: its text now, the choice in focus and how far it has scrolled."""

    def __init__(self, title: str, page: Page, choices=(), *, selected=None, remeasure=None, install=False) -> None:
        self.title, self.page = title, page
        self.choices = [_Choice(*choice) for choice in choices]
        self.selected = set(selected) if selected is not None else {c.key for c in self.choices if c.checked}
        self._remeasure, self._install = remeasure, install
        self._cursor, self._expanded = 0, False
        self._scroll: Point | None = None
        self._choice_lines: list[int] = []
        self._app: application.Application | None = None
        self._window: Window | None = None

    # The text.

    def _columns(self) -> int:
        return max(1, self._app.output.get_size().columns - 1)

    def _prose(self, text: str, indent: str = '') -> str:
        """Break sentences between words. A path or other long token has no
        space to break at and is left to the window."""
        room = max(20, self._columns() - _GUTTER - 2 - len(indent))
        return '\n'.join(indent + row for part in text.split('\n') for row in (
            textwrap.wrap(part, room, break_long_words=False, break_on_hyphens=False) or ['']))

    def _text(self) -> list[tuple[str, str]]:
        page = self.page
        out = [('class:title', self.title + '\n')]
        if page.lead:
            out.append(('class:dim', self._prose(page.lead) + '\n'))
        out += [('', '\n'), *self._facts(), *(('', self._prose(paragraph) + '\n\n') for paragraph in page.paragraphs),
                *self._warning()]
        out += self._choice_rows(sum(text.count('\n') for _style, text in out))
        out += [('class:dim', self._prose(note) + '\n') for note in page.notes]
        return out + self._details() if self._expanded else out

    def _facts(self) -> list[tuple[str, str]]:
        sections = self.page.sections
        width = max((len(label) for _heading, rows in sections for label, _value, _aside in rows), default=0) + 3
        out = []
        for heading, rows in sections:
            if heading:
                out.append(('class:title', heading + '\n\n'))
            for label, value, aside in rows:
                out += [('class:dim', '  ' + label.ljust(width)), *self._value(str(value), aside, 2 + width), ('', '\n')]
            out.append(('', '\n'))
        return out

    def _value(self, value: str, aside: str | None, column: int) -> list[tuple[str, str]]:
        """A row's value and what stands beside it, broken between words and continued in the value's column."""
        words = [('', word) for word in value.split(' ')]
        words += [('class:dim', word) for word in ('·', *aside.split(' '))] if aside else []
        room, used, out = max(20, self._columns() - _GUTTER - column), 0, []
        for style, word in words:
            size = get_cwidth(word)
            if used and used + 1 + size > room:
                out.append(('', '\n' + ' ' * column))
                used = 0
            elif out:
                out.append(('', ' '))
                used += 1
            out.append((style, word))
            used += size
        return out

    def _warning(self) -> list[tuple[str, str]]:
        if not self.page.warning:
            return []
        title, *lines = self.page.warning
        return [('class:warn', '  ▲ '), ('class:title', title + '\n'),
                *(('', self._prose(line, '    ') + '\n') for line in lines), ('', '\n')]

    def _choice_rows(self, line: int) -> list[tuple[str, str]]:
        """The choices, noting the line each starts on, from ``line`` on."""
        self._choice_lines, out = [], []
        width = max((len(choice.label) for choice in self.choices), default=0) + 3
        room = self._columns() - _GUTTER - len('› ● ') - width
        for index, choice in enumerate(self.choices):
            self._choice_lines.append(line)
            focused, marked = index == self._cursor, choice.key in self.selected
            beside = choice.note if choice.stands_beside(room) else ''
            beneath = [] if beside == choice.note else self._prose(choice.note, '      ').split('\n')
            beneath += ['      ' + row for row in choice.extra]
            out += [('class:focus', '› ' if focused else '  '),
                    ('class:mark', '● ') if marked else ('class:dim', '○ '),
                    ('class:focus' if focused else '', choice.label.ljust(width) if beside else choice.label),
                    ('class:dim', beside), ('', '\n'), *(('class:dim', row + '\n') for row in beneath)]
            line += 1 + len(beneath)
        return [*out, ('', '\n')] if self.choices else out

    def _details(self) -> list[tuple[str, str]]:
        out = [('', '\n')] if self.page.notes else []
        for block in self.page.details:
            heading, _newline, rest = block.partition('\n')
            out += [('class:title', heading + '\n'), ('', rest + '\n\n' if rest else '\n')]
        return out

    # Scrolling.

    def _position(self) -> Point:
        """Where the page scrolls to: the row a person moved to, or the choice in focus."""
        return self._scroll or Point(0, self._choice_lines[self._cursor] if self._choice_lines else 0)

    def _screen_rows(self) -> list[Point]:
        """Where each row the window draws begins, wrapped rows included."""
        width = max(1, self._columns() - _GUTTER)
        lines = ''.join(text for _style, text in self._text()).split('\n')
        return [Point(column, row) for row, line in enumerate(lines) for column in _row_starts(line, width)]

    def _taller(self) -> bool:
        """Whether the page holds more rows than the window shows, so it scrolls."""
        info = self._window.render_info
        return info is not None and len(self._screen_rows()) > info.window_height

    def _scroll_by(self, delta: int) -> None:
        """Move by drawn rows. Moving only by choice or logical line can leave the
        middle of an entry taller than the whole viewport unreachable."""
        positions, here = self._screen_rows(), self._position()
        index = max(i for i, point in enumerate(positions) if (point.y, point.x) <= (here.y, here.x))
        target = min(max(0, index + delta), len(positions) - 1)
        if positions[target].y != here.y:
            same_line = [i for i, point in enumerate(positions) if point.y == here.y]
            edge = same_line[-1] if delta > 0 else same_line[0]
            if edge != index:
                target = edge  # expose the wrapped tail before leaving its logical line
        self._scroll = positions[target]
        if self.choices:
            self._cursor = max((i for i, row in enumerate(self._choice_lines) if row <= self._scroll.y), default=0)

    # The keys.

    def _move(self, event) -> None:
        delta = -1 if event.key_sequence[0].key == 'up' else 1
        if self.choices:
            self._cursor = min(max(0, self._cursor + delta), len(self.choices) - 1)
            self._scroll = None
        else:
            self._scroll_by(delta)

    def _toggle(self, _event) -> None:
        if self.choices:
            self.selected ^= {self.choices[self._cursor].key}

    def _page_scroll(self, event) -> None:
        delta = -1 if event.key_sequence[0].key == 'pageup' else 1
        info = self._window.render_info
        self._scroll_by(delta * max(1, (info.window_height if info else 8) - 1))

    def _show_details(self, _event) -> None:
        self._expanded = bool(self.page.details) and not self._expanded

    def _measure_again(self, _event) -> None:
        if self._remeasure is not None:
            self.page = self._remeasure()

    def _bindings(self) -> KeyBindings:
        keys = KeyBindings()
        for names, action in ((('up', 'down'), self._move), ((' ',), self._toggle), (('d',), self._show_details),
                              (('pageup', 'pagedown'), self._page_scroll), (('r',), self._measure_again),
                              (('enter',), lambda event: event.app.exit()),
                              (('escape',), lambda event: event.app.exit(exception=InstallBack())),
                              (('c-c',), lambda event: event.app.exit(exception=KeyboardInterrupt()))):
            for name in names:
                keys.add(name)(action)
        return keys

    def _hints(self) -> list[tuple[str, str]]:
        shown = [('↑↓', 'move'), ('space', 'select')] if self.choices else []
        shown.append(('enter', 'set up' if self._install else 'continue'))
        if self._remeasure is not None:
            shown.append(('r', 'measure again'))
        if self.page.details:
            shown.append(('d', 'hide the files' if self._expanded else 'show every file'))
        if self._taller():
            shown.append(('pgup/pgdn', 'scroll'))
        return [*shown, ('esc', 'back'), ('ctrl-c', 'cancel')]

    def run(self, header, *, stream, input=None, output=None) -> None:
        """Show the page beneath ``header(columns)`` until a person goes on. Going back raises
        :class:`InstallBack`, and Ctrl-C ``KeyboardInterrupt``."""
        def indent(_line, _wrap):
            return [('', ' ' * _GUTTER)]

        # The cursor position only steers scrolling. The terminal's caret stays
        # hidden: the `›` mark and bold label are the one sign of focus, and a
        # caret would jump to the top whenever the page scrolls to reveal text.
        control = FormattedTextControl(self._text, focusable=True, show_cursor=False, get_cursor_position=self._position)
        self._window = Window(control, wrap_lines=True, get_line_prefix=indent,
                              right_margins=[_QuietScrollbar(self._taller)])
        layout = HSplit([
            Window(FormattedTextControl(lambda: header(self._columns())), dont_extend_height=True),
            self._window,
            Window(FormattedTextControl(lambda: key_hints(self._hints(), self._columns() - _GUTTER)),
                   wrap_lines=True, dont_extend_height=True, get_line_prefix=indent),
        ])
        self._app = application.Application(
            layout=Layout(layout, control), key_bindings=self._bindings(), full_screen=True,
            style=Style.from_dict(_STYLES if term.use_color(stream) else {}),
            input=input, output=_KeepsLastRow(output or create_output(stdout=stream)))
        self._app.run()
