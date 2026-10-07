"""The header a whole Daecore-owned file opens with.

Setup writes a whole file's template marker and ownership line into the run of
whole-line comments the file opens with, after any `#!` line. That run is the
only place either is read: text the file quotes later, in a string, a block
comment or code, is never ownership or a marker, and every other character of
the file counts toward its content hash. A line ends wherever any language ends
one, including JavaScript's line and paragraph separators, so code cannot hide
on a comment's line. Leading byte-order marks are not part of the text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from daecore.sentinel.hashing import canonical_text
from daecore.sentinel.marker import VersionMarker, parse_marker
from daecore.sentinel.ownership import parse_ownership_line
from daecore.sentinel.types import SentinelKey


@dataclass(frozen=True)
class WholeFileHeader:
    """What a whole file's header says, and the text its content hash covers."""

    ownership: tuple[SentinelKey, str] | None
    marker: VersionMarker | None
    marker_present: bool
    marker_span: tuple[int, int] | None
    body: str


@lru_cache(maxsize=8)
def _marker_re(comment_prefix: str) -> re.Pattern[str]:
    escaped = re.escape(comment_prefix)
    return re.compile(rf'[ \t]*{escaped}[ \t]*daecore-setup-template:[ \t]*(?P<body>.+?)[ \t]*')


def read_header(text: str, *, comment_prefix: str) -> WholeFileHeader:
    """Read ``text`` (any line endings, any leading byte-order marks).

    ``marker_span`` locates the marker line, terminator included, in the
    canonical text; ``body`` is that text without it and without outer blank
    lines, which is what the installed-content hash covers.
    """
    text = canonical_text(text)
    ownership = marker = span = None
    position = 0
    for index, raw in enumerate(text.splitlines(keepends=True)):
        line = raw.splitlines()[0]
        start, position = position, position + len(raw)
        if index == 0 and line.startswith('#!'):
            continue
        if not line.strip().startswith(comment_prefix):
            break
        if ownership is None:
            ownership = parse_ownership_line(line, comment_prefix=comment_prefix)
        if span is None and (match := _marker_re(comment_prefix).fullmatch(line)):
            span = (start, position)
            marker = parse_marker(match.group('body'))
    body = text if span is None else text[:span[0]] + text[span[1]:]
    return WholeFileHeader(ownership=ownership, marker=marker, marker_present=span is not None,
                           marker_span=span, body=body.strip('\n'))


def parse_header_ownership(text: str, *, comment_prefix: str) -> tuple[SentinelKey, str] | None:
    """``(key, version)`` from a whole file's header, or None: a file without
    a well-formed ownership line there is not Daecore's."""
    return read_header(text, comment_prefix=comment_prefix).ownership


__all__ = ['WholeFileHeader', 'parse_header_ownership', 'read_header']
