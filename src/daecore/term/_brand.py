"""The Daecore logo, closing successful interactive setup and update and on the front door.

The logo is the 2026-09-20 mark traced into Braille at six rows, with the name
in bold and the version dim beside it, and the tagline dim beneath them when
asked. It is drawn only for a person at a terminal that shows Unicode: other
terminals and captured, piped and CI streams read the name and version as
plain text, and a closing receipt gives them the version and rows alone, so
machine output never acquires decoration.
"""
from __future__ import annotations

import sys

from daecore.term.capabilities import live_width
from daecore.term.output import emit_text, is_terminal
from daecore.term.tables import panel
from daecore.term.wrapping import visible_len, wrap_row

from .capabilities import glyph, style, use_unicode

TAGLINE = 'one memory for all your AI agents'

LOGO = (
    '⠀⠀⠀⠀⣠⣾⣷⣄⠀⠀⠀⠀',
    '⠀⠀⣠⣾⡿⠛⠛⢿⣷⣄⠀⠀',
    '⣀⣀⣀⠀⠀⣠⣄⠀⠙⣿⣷⣄',
    '⠙⢿⣿⣄⠀⠙⠋⠀⠀⠉⠉⠉',
    '⠀⠀⠙⢿⣷⣤⣤⣾⡿⠋⠀⠀',
    '⠀⠀⠀⠀⠙⢿⡿⠋⠀⠀⠀⠀',
)
# The name sits beside the logo's third row, and the tagline beside the fourth.
_NAME_ROW = 2


def _release_text(release: str, note: str | None, stream) -> str:
    return style(release + (f' {glyph("·", stream)} {note}' if note else ''), 'dim', stream=stream)


def logo_lines(release: str, *, note: str | None = None, tagline: bool = False, stream=None) -> list[str]:
    """The logo with ``Daecore`` and ``release`` beside it, indented like rows.

    Without an interactive terminal that shows Unicode the logo is left out
    and the name and version read as plain text. Words too long to sit beside
    their logo row on a narrow terminal follow beneath the logo instead."""
    s = stream if stream is not None else sys.stdout
    words = [style('Daecore', 'bold', stream=s) + ' ' + _release_text(release, note, s)]
    if tagline:
        words.append(style(TAGLINE, 'dim', stream=s))
    width = live_width(s)
    if not (is_terminal(s) and use_unicode(s)):
        return [wrap_row('  ' + text, width, hang='  ') for text in words]
    rows = ['  ' + row for row in LOGO]
    beneath = []
    for index, text in enumerate(words, start=_NAME_ROW):
        if visible_len(rows[index]) + 3 + visible_len(text) <= width:
            rows[index] += '   ' + text
        else:
            beneath.append(wrap_row('  ' + text, width, hang='  '))
    return [*rows, *beneath]


def brand_panel(release: str, rows=(), *, note: str | None = None, tagline: bool = False, stream=None) -> bool:
    """Close a successful flow: the logo with ``release`` beside it, then ``rows``.

    ``release`` is the version as screens show it, such as ``v0.3.1``, and
    ``note`` an optional dim remark beside it. Captured output gets the
    version as a plain row instead of the logo. Returns whether the logo was
    shown."""
    s = stream if stream is not None else sys.stdout
    interactive = is_terminal(s)
    if interactive:
        lines = logo_lines(release, note=note, tagline=tagline, stream=s)
    else:
        lines = ['  ' + style(release, 'bold', stream=s) + (f' {glyph("·", s)} {note}' if note else '')]
    emit_text(s, '\n' + '\n'.join(lines) + '\n')
    if rows:
        panel('', rows, stream=s)
    return interactive


__all__ = ['LOGO', 'TAGLINE', 'brand_panel', 'logo_lines']
