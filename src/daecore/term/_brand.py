"""The Daecore logo, which closes a successful setup or update and opens the front door.

It is the 2026-09-20 mark traced into Braille. A terminal leaves a gap between its rows; at five
rows those gaps fall on the mark's own openings, and one middle row is left for the words. Only a
person at a terminal that shows Unicode sees the logo. Other streams read the name and version as
text, and a captured receipt the version alone.
"""
from __future__ import annotations

import sys

from daecore.term.capabilities import live_width, style, use_unicode
from daecore.term.output import emit_text, is_terminal
from daecore.term.tables import panel
from daecore.term.wrapping import visible_len, wrap_row

LOGO = (
    '⠀⠀⠀⣠⣾⣷⣄⠀⠀⠀',
    '⠀⠠⠾⠿⠋⠙⢿⣷⣄⠀',
    '⢶⣶⣆⠀⢾⡷⠀⠹⠿⠷',
    '⠀⠙⢿⣷⣄⣠⣶⡶⠂⠀',
    '⠀⠀⠀⠙⢿⡿⠋⠀⠀⠀',
)


def logo_lines(release: str, *, stream=None) -> list[str]:
    """The logo with ``Daecore`` and ``release`` level with its centre, or beneath it on a
    terminal too narrow for both. Without Unicode or a terminal the words stand alone."""
    s = stream if stream is not None else sys.stdout
    words = style('Daecore', 'bold', stream=s) + ' ' + style(release, 'dim', stream=s)
    width = live_width(s)
    alone = wrap_row('  ' + words, width, hang='  ')
    if not (is_terminal(s) and use_unicode(s)):
        return [alone]
    rows = ['  ' + style(row, 'bold', stream=s) for row in LOGO]
    centre = len(rows) // 2
    beside = f'{rows[centre]}   {words}'
    if visible_len(beside) > width:
        return [*rows, alone]
    rows[centre] = beside
    return rows


def brand_panel(release: str, rows=(), *, stream=None) -> bool:
    """Close a successful flow: the logo with ``release``, such as ``v0.3.1``, then ``rows``.

    Captured output gets the version as a plain row. Returns whether the logo was shown."""
    s = stream if stream is not None else sys.stdout
    interactive = is_terminal(s)
    lines = logo_lines(release, stream=s) if interactive else ['  ' + style(release, 'bold', stream=s)]
    emit_text(s, '\n' + '\n'.join(lines) + '\n')
    if rows:
        panel('', rows, stream=s)
    return interactive


__all__ = ['LOGO', 'brand_panel', 'logo_lines']
