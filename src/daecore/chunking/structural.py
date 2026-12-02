"""How an oversized unit continues across passages, and the frame-length check every stored passage passes.

A packer splits a unit that cannot fit one passage at the boundaries its continuation layout proposes, and repeats
the layout's frame (a table's header, a reopened fence) at each cut.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def validate_header_length(content: str, value: object = 0) -> int:
    """Require an exact character boundary within the text it describes."""
    if type(value) is not int or not 0 <= value <= len(content):
        raise ValueError('chunk header length must be an integer within its content')
    return value


_FENCE_LINE_RE = re.compile(
    r"(?P<container>[ \t]*(?:(?:>[ \t]?)+)?)(?P<marker>`{3,}|~{3,})(?P<rest>.*)$"
)
_FENCE_OPEN_RE = re.compile(r"(?P<container>[ \t]*(?:(?:>[ \t]?)+)?)(?P<marker>`{3,}|~{3,})")


@dataclass(frozen=True)
class ContinuationLayout:
    """Preferred ends in a located unit, and the source frame to repeat at a cut."""

    boundaries: tuple[tuple[int, ...], ...]
    header_end: int = 0
    opening: str = ''
    closer: str = ''
    closed: bool = False


def _closes_fence(line: str, marker: str, container_depth: int) -> bool:
    match = _FENCE_LINE_RE.match(line)
    return bool(match and match['marker'].startswith(marker) and not match['rest'].strip()
                and match['container'].count('>') == container_depth)


def continuation_layout(text: str, kind: str, suffix: str, *, cell_ends=(), fence_marker='',
                        body_start: int | None = None) -> ContinuationLayout:
    """Describe cuts for a block already identified by its reader. Offsets are local characters.

    A table's header is every line before the one holding ``body_start``, its first cell below the header row, so a
    Markdown header keeps its separator line; a table with no such cell is all header.
    """
    lines = tuple(m.end() for m in re.finditer('\n', text))
    if kind == 'table':
        header_end = text.rfind('\n', 0, body_start) + 1 if body_start is not None else len(text)
        return ContinuationLayout((lines, tuple(cell_ends)), header_end=header_end)
    if kind != 'code':
        sentences = tuple(m.end() for m in re.finditer(r'[.!?。！？．]+[^\S\n]*', text))
        words = tuple(m.end() for m in re.finditer(r'\s+', text))
        return ContinuationLayout((sentences, lines, words))

    first = text[:lines[0] - 1] if lines else text
    last = text.removesuffix('\n').rsplit('\n', 1)[-1]
    if fence_marker:
        # The reader identified the fence. Only interpret its authored opener
        # line to carry quote prefixes and replace list markers with their indent.
        container, marker, info = first.partition(fence_marker)
        if not marker:
            raise ValueError('reader fence marker is missing from its opener')
        container = re.sub(r'(?:[-+*]|\d+[.)])(?=[ \t])', lambda m: ' ' * len(m[0]), container)
        closer = container + marker
        first = closer + info
        closed = _closes_fence(last, marker, container.count('>'))
    elif suffix == '.org' and (org := re.match(r'([ \t]*)#\+begin_(src|export|example)\b', first, re.I)):
        closer = org[1] + '#+end_' + org[2]
        closed = last.strip().casefold() == closer.strip().casefold()
    elif suffix == '.adoc' and re.fullmatch(r'(?:-{4,}|\.{4,}|={4,}|/{4,}|\+{4,}|--)', first.rstrip()):
        closer = first.rstrip()
        closed = last.rstrip() == closer
    elif suffix == '.adoc' and first.startswith('```'):
        opener = _FENCE_OPEN_RE.match(first)
        closer = opener['container'] + opener['marker']
        closed = _closes_fence(last, opener['marker'], opener['container'].count('>'))
    else:
        return ContinuationLayout((lines,))
    return ContinuationLayout((lines,), opening=first, closer=closer,
                              closed=closed and bool(lines) and lines[0] < len(text))


__all__ = ["ContinuationLayout", "continuation_layout", "validate_header_length"]
