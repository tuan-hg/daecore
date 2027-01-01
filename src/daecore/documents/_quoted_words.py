"""Where quoted words lie in a document's text, and which section holds them."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Literal

from daecore.documents.outline import DocumentOutline, OutlineEntry
from daecore.documents.text import TextPositions

CitedScope = Literal['section', 'subtree', 'file']
Span = tuple[int, int]

CONTEXT_CHARS = 32
"""Characters of context kept before and after a quote."""

_WORD = re.compile(r'\S+')
# Matches sharing one line or heading never reach four places, so an ambiguity refusal, which runs under the
# writer lock, counts the matches past this many without keeping or placing them.
_PLACED_MATCHES_MAX = 64


def quote_spans(text: str, words: str, start: int = 0, end: int | None = None) -> Iterator[Span]:
    """Every character span of ``text[start:end]`` holding ``words``, overlapping ones included. The whitespace
    between words may differ, as in a re-wrapped paragraph."""
    tokens = _WORD.findall(words)
    if not tokens:
        return
    pattern, stop = re.compile(r'\s+'.join(re.escape(token) for token in tokens)), len(text) if end is None else end
    # A search that starts with the first word is many times faster than a look at every character.
    match = pattern.search(text, start, stop)
    while match is not None:
        yield match.span()
        match = pattern.search(text, match.start() + 1, stop)


def written_spans(outline: DocumentOutline, words: str, start: int = 0, end: int | None = None) -> Iterator[Span]:
    """``quote_spans`` without a match that touches a line the file's decoder wrote, whose words are not the file's."""
    spans = quote_spans(outline.text, words, start, end)
    written = outline.generated
    if not written:
        yield from spans
        return
    starts = [first for first, _last in written]
    for span in spans:
        # The lines are in order and apart, so only the last one starting before the match ends can touch it.
        before = bisect_left(starts, span[1]) - 1
        if before < 0 or written[before][1] <= span[0]:
            yield span


def touches(spans: Iterable[Span], span: Span) -> bool:
    """Whether a character span touches one of others, such as the lines a document's decoder wrote."""
    return any(start < span[1] and span[0] < end for start, end in spans)


def first_and_count(spans: Iterator[Span]) -> tuple[list[Span], int]:
    """The first spans an ambiguity refusal can place, and how many there are in all."""
    first = list(islice(spans, _PLACED_MATCHES_MAX))
    return first, len(first) + sum(1 for _ in spans)


def covered(text: str, span: Span, runs: list[Span]) -> bool:
    """Whether every character of a span other than whitespace lies on one of a passage's own runs, given as sorted
    character ranges: words between the runs, such as a copied table cell, are not the passage's."""
    at, end = span
    for run_start, run_end in runs:
        if run_end <= at:
            continue
        if text[at:min(run_start, end)].strip():
            return False
        at = max(at, run_end)
        if at >= end:
            return True
    return not text[at:end].strip()


def _holding(outline: DocumentOutline, byte_offset: int) -> OutlineEntry:
    """The outline entry whose own text holds a byte offset."""
    return outline.entries[bisect_right(outline.entries, byte_offset, key=lambda entry: entry.start) - 1]


def covering(outline: DocumentOutline, start: int, end: int) -> tuple[OutlineEntry, CitedScope]:
    """The smallest section, subtree or file containing a UTF-8 byte span."""
    entry = _holding(outline, start)
    if end <= entry.own_end:
        return entry, 'section'
    while end > entry.subtree_end:
        entry = outline.entries[entry.parent or 0]
    return entry, 'subtree' if entry.ordinal else 'file'


def scope_fingerprint(entry: OutlineEntry, cited: CitedScope) -> bytes:
    return entry.body_text_fingerprint if cited == 'section' else entry.subtree_fingerprint


def char_range(positions: TextPositions, entry: OutlineEntry, *, subtree: bool) -> Span:
    """The character range of an entry's own text, or of its subtree."""
    end_byte = entry.subtree_end if subtree else entry.own_end
    return positions.byte_to_char(entry.start), positions.byte_to_char(end_byte)


def byte_span_chars(positions: TextPositions, span: Span) -> Span | None:
    """UTF-8 byte offsets as a character range; None unless they bound whole characters of the text."""
    if span[0] > span[1]:
        return None
    try:
        return positions.byte_to_char(span[0]), positions.byte_to_char(span[1])
    except ValueError:
        return None


def quote_context(positions: TextPositions, scope: Span, span: Span) -> tuple[str | None, str | None]:
    """Up to CONTEXT_CHARS on each side of quoted words, within the characters of their own scope."""
    text = positions.text
    return (text[max(scope[0], span[0] - CONTEXT_CHARS):span[0]] or None,
            text[span[1]:min(scope[1], span[1] + CONTEXT_CHARS)] or None)


def named_places(outline: DocumentOutline, positions: TextPositions, found: list[Span]) -> str:
    """Where the first matches lie: the heading holding each, else its line."""
    places: list[str] = []
    line, counted = 1, 0
    for start, _ in found:
        entry = _holding(outline, positions.char_to_byte(start))
        if entry.ordinal:
            place = 'under ' + ' > '.join(entry.path)
        else:
            # Matches come in text order, so each stretch of text is counted once.
            line += outline.text.count('\n', counted, start)
            counted = start
            place = f'on line {line}'
        if place not in places:
            places.append(place)
        if len(places) > 3:
            break
    shown = places[:3]
    listed = shown[0] if len(shown) == 1 else ', '.join(shown[:-1]) + ' and ' + shown[-1]
    return listed + (' among others' if len(places) > 3 else '')


__all__ = [
    'CONTEXT_CHARS', 'CitedScope', 'Span', 'byte_span_chars', 'char_range', 'covered', 'covering', 'first_and_count',
    'named_places', 'quote_context', 'quote_spans', 'scope_fingerprint', 'touches', 'written_spans',
]
