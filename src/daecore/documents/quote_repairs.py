"""What can repair a refused quote: what names one copy of a repeated one, and the part of a missing one that stands."""

from __future__ import annotations

import re
import time
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import cycle

from daecore.documents._quoted_words import Span, char_range, covering
from daecore.documents.outline import DocumentOutline, OutlineEntry
from daecore.documents.source_quotes import holds_quote
from daecore.documents.text import TextPositions

_SPACES = re.compile(r'\s+')


def _spaced(text: str) -> str:
    """Text with every run of whitespace as one space, since a quote may space its words differently."""
    return _SPACES.sub(' ', text)


@dataclass(frozen=True, slots=True)
class PlacedCopy:
    """One copy of a repeated quote, with the characters around it that a longer quote may take and the headings over it
    that hold no other copy, in their text or in a section under them, nearest first."""

    span: Span
    around: Span
    headings: tuple[OutlineEntry, ...] = ()


def placed_copies(outline: DocumentOutline, copies: Sequence[Span]) -> list[PlacedCopy]:
    positions = TextPositions(outline.text)
    placed = []
    for copy in copies:
        entry, cited = covering(outline, positions.char_to_byte(copy[0]), positions.char_to_byte(copy[1]))
        section = char_range(positions, entry, subtree=cited != 'section')
        placed.append((copy, _quotable(outline, copy, section), _upward(outline, entry)))
    held = Counter(entry.ordinal for _copy, _around, headings in placed for entry in headings)
    return [PlacedCopy(copy, around, tuple(entry for entry in headings if held[entry.ordinal] == 1))
            for copy, around, headings in placed]


def _quotable(outline: DocumentOutline, copy: Span, section: Span) -> Span:
    """The part of a section around a copy up to the nearest lines the file's decoder wrote, which no quote can hold."""
    written = outline.generated
    after = bisect_left(written, copy)
    first = max(section[0], written[after - 1][1]) if after else section[0]
    return first, min(section[1], written[after][0]) if after < len(written) else section[1]


def _upward(outline: DocumentOutline, entry: OutlineEntry) -> list[OutlineEntry]:
    """A heading and those above it, nearest first; none for text before the first heading."""
    headings = []
    while entry.ordinal:
        headings.append(entry)
        entry = outline.entries[entry.parent or 0]
    return headings


class WiderQuotes:
    """Whole lines around the copies of a repeated quote, at most ``most`` characters long."""

    def __init__(self, text: str, copies: Sequence[Span], *, most: int) -> None:
        self._text, self._most = text, most
        # Another copy can space the same words more widely.
        reach = 2 * most
        self._beside = {(start, end): (_spaced(text[max(0, start - reach):start]), _spaced(text[end:end + reach]))
                        for start, end in copies}

    def around(self, copy: Span, bounds: Span) -> str | None:
        """The fewest lines inside ``bounds`` that hold this copy and stand around no other; None when none do."""
        for start, end in self._windows(copy, *bounds):
            before, after = _spaced(self._text[start:copy[0]]).lstrip(), _spaced(self._text[copy[1]:end]).rstrip()
            if self._alone(copy, before, after):
                return _spaced(self._text[start:end]).strip()
        return None

    def _alone(self, copy: Span, before: str, after: str) -> bool:
        return not any(left.endswith(before) and right.startswith(after)
                       for other, (left, right) in self._beside.items() if other != copy)

    def _windows(self, copy: Span, first: int, last: int) -> Iterator[Span]:
        """The lines holding a copy, then with one more line before and after them in turn."""
        start = max(first, self._text.rfind('\n', first, copy[0]) + 1)
        end = self._line_end(copy[1], last)
        for before in cycle((True, False)):
            if end - start > self._most:
                return
            yield start, end
            if (start, end) == (first, last):
                return
            if before:
                start = self._line_before(start, first)
            else:
                end = self._line_after(end, last)

    def _line_end(self, at: int, last: int) -> int:
        end = self._text.find('\n', at, last)
        return last if end < 0 else end

    def _line_before(self, start: int, first: int) -> int:
        """Where the nearest line with words before ``start`` begins; ``first`` when none is left."""
        words = self._text[max(first, start - self._most - 1):start].rstrip()
        return max(first, start - self._most - 1) + words.rfind('\n') + 1 if words else first

    def _line_after(self, end: int, last: int) -> int:
        """Where the nearest line with words after ``end`` ends; ``last`` when none is left."""
        words = self._text[end:min(last, end + self._most + 1)].lstrip()
        return self._line_end(min(last, end + self._most + 1) - len(words), last) if words else last


def standing_part(text: str, quote: str, *, until: float) -> str | None:
    """The longest run of a missing quote's words that ``text`` does hold, when it makes up half of the quote or more and
    is found ``until`` that time on the performance clock."""
    held, words = _spaced(text), quote.split()
    best, end = '', 0
    for start in range(len(words)):
        end = max(end, start)
        while end < len(words) and _holds(held, ' '.join(words[start:end + 1])):
            end += 1
        if time.perf_counter() > until:
            return None
        best = max(best, ' '.join(words[start:end]), key=len)
    whole = ' '.join(words)
    return best if ' ' in best and best != whole and 2 * len(best) >= len(whole) else None


def _holds(text: str, words: str) -> bool:
    return words in text and holds_quote(text, words)


__all__ = ['PlacedCopy', 'WiderQuotes', 'placed_copies', 'standing_part']
