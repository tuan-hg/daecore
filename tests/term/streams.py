"""Shared stream fakes for term-tier tests.

One fake per degradation tier, so every suite (term unit tests, dispatch
boundary, verb shape tests) exercises the same three capability points:

  - ``ColorTTY``  — interactive + UTF-8: glyphs, ANSI (with FORCE_COLOR), live regions
  - ``PlainTTY``  — interactive, no UTF-8: ASCII glyphs, in-place refresh; color follows
    ``NO_COLOR`` and ``FORCE_COLOR`` as on a real terminal, so a test of its plain
    text sets ``NO_COLOR`` itself
  - ``Plain``     — captured/piped: ASCII, append-only, zero escape codes
  - ``Utf8Pipe``  — captured/piped UTF-8, what agents receive: glyphs, no escapes
"""
from __future__ import annotations

import io
import sys


class ColorTTY(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


class _SameTerminal(ColorTTY):
    """Another stream that writes to ``terminal``."""

    def __init__(self, terminal: ColorTTY) -> None:
        super().__init__()
        self._terminal = terminal

    def write(self, text: str) -> int:
        return self._terminal.write(text)


def one_terminal(monkeypatch) -> ColorTTY:
    """Make stdout and stderr two streams of one animated terminal, as they are for a person. Returns its screen."""
    screen = ColorTTY()
    for name, value in (('FORCE_COLOR', '1'), ('NO_COLOR', ''), ('COLUMNS', '100')):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, 'stdout', screen)
    monkeypatch.setattr(sys, 'stderr', _SameTerminal(screen))
    return screen


class PlainTTY(io.StringIO):
    encoding = None

    def isatty(self) -> bool:
        return True


class Plain(io.StringIO):
    encoding = None

    def isatty(self) -> bool:
        return False


class Utf8Pipe(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return False
