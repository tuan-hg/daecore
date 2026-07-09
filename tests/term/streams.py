"""Shared stream fakes for term-tier tests.

One fake per degradation tier, so every suite (term unit tests, dispatch
boundary, S7 verb shape tests) exercises the same three capability points:

  - ``ColorTTY``  — interactive + UTF-8: glyphs, ANSI (with FORCE_COLOR), live regions
  - ``PlainTTY``  — interactive, no UTF-8: ASCII glyphs, in-place refresh, no color
  - ``Plain``     — captured/piped: ASCII, append-only, zero escape codes
"""
from __future__ import annotations

import io


class ColorTTY(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


class PlainTTY(io.StringIO):
    encoding = None

    def isatty(self) -> bool:
        return True


class Plain(io.StringIO):
    encoding = None

    def isatty(self) -> bool:
        return False
