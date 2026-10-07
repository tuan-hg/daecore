"""Compiled word predicates and literal identifiers over native indexed words.

Offsets are half-open Python string offsets. Generated framing is removed by
the reader before matching; this module never opens a store or loads a model.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import islice
from operator import itemgetter
from typing import Literal

from daecore.storage.index.lexical import tokenizer

MatchMode = Literal['all', 'any', 'phrase']


class QueryError(ValueError):
    """The complete query cannot be represented within the requested limits."""


@dataclass(frozen=True)
class QueryLimits:
    max_chars: int
    max_distinct_words: int = 32


@dataclass(frozen=True)
class QueryPart:
    text: str
    words: tuple[str, ...]
    identifier: bool

    @property
    def candidate_words(self) -> tuple[str, ...]:
        # Full Unicode case folding can change native word spellings (ß/ss,
        # ligatures, and newer Unicode case pairs). These words cannot safely
        # narrow a literal. Other components still narrow it, and confirmation
        # remains bounded even when no component is safe. Ordinary words keep
        # exactly the index's own equivalence, not Python's case folding.
        if not self.identifier:
            return self.words
        # Combining marks can fold into letters and change *adjacency*, not
        # just spelling (Greek ypogegrammeni -> iota). For a Unicode literal
        # even an ASCII-looking native token is not a safe narrowing key.
        if not self.text.isascii():
            return ()
        return tuple(word for word in self.words if word.isascii()
                     and not any(pair in word for pair in ('ss', 'ff', 'fi', 'fl', 'st')))


@dataclass(frozen=True)
class CompiledQuery:
    text: str
    mode: MatchMode
    parts: tuple[QueryPart, ...]

    @property
    def has_identifiers(self) -> bool:
        return any(part.identifier for part in self.parts)

    @property
    def candidate_groups(self) -> tuple[tuple[str, ...], ...]:
        """Conjunctions to union, or an empty conjunction for an unrestricted read."""
        if self.mode == 'any':
            return tuple(part.candidate_words for part in self.parts)
        return (tuple(dict.fromkeys(word for part in self.parts for word in part.candidate_words)),)


@dataclass(frozen=True, order=True)
class MatchSpan:
    start: int
    end: int


def _word_char(char: str) -> bool:
    return char.isalnum() or char == '_' or unicodedata.category(char).startswith('M')


# ASCII text has no combining marks, so its word characters are exactly these.
_ASCII_RUN = re.compile(r'[A-Za-z0-9_./-]+')
_ASCII_WORD = re.compile(r'[A-Za-z0-9_]')
_MULTIBYTE = re.compile(r'[^\x00-\x7f]')


def _segments(text: str):
    if text.isascii():
        # The same runs as below, found in C rather than one character at a time.
        for run in _ASCII_RUN.finditer(text):
            start, end = run.span()
            while end > start and text[end - 1] == '.':
                end -= 1
            if _ASCII_WORD.search(text, start, end):
                yield start, end
        return
    start = None
    for index in range(len(text) + 1):
        char = text[index] if index < len(text) else ''
        if char and (_word_char(char) or char in './-'):
            if start is None:
                start = index
        elif start is not None:
            end = index
            # Sentence punctuation does not extend an identifier. Slashes and
            # hyphens remain literal, including leading paths and option names.
            while end > start and text[end - 1] == '.':
                end -= 1
            if any(_word_char(c) for c in text[start:end]):
                yield start, end
            start = None


def _identifier(text: str) -> bool:
    return any(char in text for char in '_./-') or any(
        left.islower() and right.isupper() for left, right in zip(text, text[1:], strict=False))


def identifier_terms(text: str) -> tuple[str, ...]:
    """Identifiers in input order, without search limits or path filtering."""
    return tuple(dict.fromkeys(text[start:end] for start, end in _segments(text)
                               if _identifier(text[start:end])))


def compile_query(text: str, *, mode: MatchMode, limits: QueryLimits) -> CompiledQuery:
    if mode not in ('all', 'any', 'phrase'):
        raise QueryError('match must be all, any or phrase')
    if not isinstance(text, str) or not text.strip() or len(text) > limits.max_chars:
        raise QueryError(f'query must contain 1 to {limits.max_chars} characters')
    with TextMatcher() as matcher:
        parts = []
        words = matcher.tokens(text)
        identifiers = [(start, end) for start, end in _segments(text) if _identifier(text[start:end])]
        offset = 0
        for word, span in words:
            if span.start < offset:
                continue
            containing = next(((start, end) for start, end in identifiers
                               if start <= span.start and span.end <= end), None)
            if containing is not None:
                start, offset = containing
                parts.append(QueryPart(text[start:offset], tuple(value for value, hit in words
                                       if start <= hit.start and hit.end <= offset), True))
            else:
                parts.append(QueryPart(text[span.start:span.end], (word,), False))
    if not parts:
        raise QueryError('query must contain a word')
    if len({word for part in parts for word in part.words}) > limits.max_distinct_words:
        raise QueryError(f'query must contain at most {limits.max_distinct_words} distinct keywords')
    return CompiledQuery(text, mode, tuple(parts))


class TextMatcher:
    """One native tokenizer for a read; returned spans own no native resources."""

    def __init__(self, connection=None):
        self._owned = connection is None
        self._connection = sqlite3.connect(':memory:') if self._owned else connection
        try:
            self._tokenizer = tokenizer(self._connection)
        except BaseException:
            if self._owned:
                self._connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._tokenizer = None
        if self._owned:
            self._connection.close()

    def _words(self, text: str):
        """Native words with Python offsets; the tokenizer counts UTF-8 bytes."""
        native = self._tokenizer.tokens(text)
        if text.isascii():
            return native
        # A byte offset runs ahead of its character offset by the extra bytes of
        # every multibyte character ending at or before it. Prose is mostly
        # ASCII, so only those characters are visited.
        ends, extras = [], []
        extra = 0
        for found in _MULTIBYTE.finditer(text):
            extra += len(found.group().encode('utf-8')) - 1
            ends.append(found.end() + extra)
            extras.append(extra)

        def position(offset: int) -> int:
            before = bisect_right(ends, offset)
            return offset - extras[before - 1] if before else offset

        return [(word, position(start), position(end)) for word, start, end in native]

    def tokens(self, text: str) -> tuple[tuple[str, MatchSpan], ...]:
        return tuple((word, MatchSpan(start, end)) for word, start, end in self._words(text))

    def matches(self, query: CompiledQuery, body: str) -> bool:
        """Whether ``body`` satisfies ``query``, for a caller that needs no span.

        Ordinary words are confirmed by native tokens alone, so no offsets are
        mapped; identifiers and phrases need positions and take the full path.
        """
        if query.has_identifiers or query.mode == 'phrase':
            return self.first_span(query, body) is not None
        present = set(map(itemgetter(0), self._tokenizer.tokens(body)))
        found = (part.words[0] in present for part in query.parts)
        return any(found) if query.mode == 'any' else all(found)

    def first_span(self, query: CompiledQuery, body: str) -> MatchSpan | None:
        if query.has_identifiers:
            # Folding maps each character on its own, so a whole literal is also
            # a substring of the folded body: a body lacking a required literal
            # cannot match, and is refused before it is tokenized.
            folded = body.casefold()
            present = [part.text.casefold() in folded for part in query.parts if part.identifier]
            if query.mode == 'any':
                if not any(present) and all(part.identifier for part in query.parts):
                    return None
            elif not all(present):
                return None
        # Matching runs over the tokenizer's UTF-8 byte offsets; only the span
        # it returns is converted to string offsets.
        native = self._tokenizer.tokens(body)
        if not native:
            return None
        encoded = None if body.isascii() else body.encode('utf-8')
        literals: dict[str, list[tuple[int, int, MatchSpan]]] = {}
        if query.has_identifiers:
            wanted = {part.text.casefold() for part in query.parts if part.identifier}
            starts = list(map(itemgetter(1), native))
            ends = list(map(itemgetter(2), native))
            for start, end in _segments(body):
                literal = body[start:end].casefold()
                if literal not in wanted:
                    continue
                if encoded is not None:
                    start, end = len(body[:start].encode('utf-8')), len(body[:end].encode('utf-8'))
                # Native tokens need not cover leading separators or trailing
                # underscores. Find their interval within the complete identifier.
                first = bisect_left(starts, start)
                last = bisect_right(ends, end)
                if first < last:
                    literals.setdefault(literal, []).append((first, last, MatchSpan(start, end)))
        words = list(map(itemgetter(0), native))
        # Only a phrase needs every occurrence of a word; otherwise the first
        # one decides both membership and the earliest span.
        every = query.mode == 'phrase'
        occurrences = []
        for part in query.parts:
            if part.identifier:
                found = literals.get(part.text.casefold(), [])
            else:
                found = [(index, index + 1, MatchSpan(native[index][1], native[index][2]))
                         for index in islice(_indices(words, part.words[0]), None if every else 1)]
            occurrences.append(found)
        span = _first_occurrence(query.mode, occurrences)
        if span is None or encoded is None:
            return span
        return MatchSpan(len(encoded[:span.start].decode('utf-8')), len(encoded[:span.end].decode('utf-8')))


def _indices(words: list[str], target: str):
    """Every index of ``target`` in ``words``, in order."""
    index = -1
    while True:
        try:
            index = words.index(target, index + 1)
        except ValueError:
            return
        yield index


def _first_occurrence(mode: MatchMode, occurrences) -> MatchSpan | None:
    if mode == 'any':
        return min((span for found in occurrences for _, _, span in found), default=None)
    if not all(occurrences):
        return None
    if mode == 'all':
        return min(span for found in occurrences for _, _, span in found)
    # Match the entire phrase occurrence, rather than accepting a literal
    # elsewhere in a document that contains a punctuation-free phrase.
    for _, end, span in occurrences[0]:
        beginning = span.start
        for found in occurrences[1:]:
            following = next(((stop, hit) for start, stop, hit in found if start == end), None)
            if following is None:
                break
            end, span = following
        else:
            return MatchSpan(beginning, span.end)
    return None


def excerpt(body: str, span: MatchSpan | None, limit: int) -> tuple[str, bool]:
    """A bounded window centered on the first match, or the start without one."""
    if len(body) <= limit:
        return body, False
    center = (span.start + span.end) // 2 if span else 0
    start = min(max(0, center - limit // 2), len(body) - limit)
    return body[start:start + limit], True
