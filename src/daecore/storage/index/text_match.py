"""Compiled word predicates and literal identifiers over native indexed words.

Offsets are half-open Python string offsets. Generated framing is removed by
the reader before matching; this module never opens a store or loads a model.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from bisect import bisect_right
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


_MULTIBYTE = re.compile(r'[^\x00-\x7f]')


def _positions(text: str):
    """Map the tokenizer's UTF-8 byte offsets in non-ASCII ``text`` to string offsets."""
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

    return position


def _joins(char: str) -> bool:
    """Whether a character beside or between native words belongs to their identifier.

    Connectors join words. A letter, digit or combining mark the tokenizer
    drops still belongs to the word it touches.
    """
    return char in '_./-' or char.isalnum() or unicodedata.category(char).startswith('M')


def _runs(text: str, native):
    """Identifier-shaped runs: (start, end) string offsets, (low, high) byte offsets, then the
    first token and the token after the last.

    A run is whole native tokens with the characters between and beside them
    that join, less trailing sentence periods. Built from the words the index
    holds, whatever the tokenizer reads as one, it never ends inside an indexed
    word, so the query and every record cut identifiers alike.
    """
    position = None if text.isascii() else _positions(text)
    floor = first = first_low = first_start = last_high = last_end = 0
    begin = None

    def close(limit: int, stop: int):
        high = last_end
        while high < limit and _joins(text[high]):
            high += 1
        while high > last_end and text[high - 1] == '.':
            high -= 1
        return (begin, high, first_low - len(text[begin:first_start].encode('utf-8')),
                last_high + len(text[last_end:high].encode('utf-8')), first, stop)

    for index, (_, low, high) in enumerate(native):
        start, end = (low, high) if position is None else (position(low), position(high))
        if begin is not None:
            if all(map(_joins, text[last_end:start])):
                last_high, last_end = high, end
                continue
            run = close(start, index)
            floor = run[1]
            yield run
        begin = start
        while begin > floor and _joins(text[begin - 1]):
            begin -= 1
        first, first_low, first_start, last_high, last_end = index, low, start, high, end
    if begin is not None:
        yield close(len(text), len(native))


def _identifier(text: str) -> bool:
    # Capitalization never makes a term whole: `LongMemEval` must also find
    # `LongMemEval-S`, as `longmemeval` does.
    return any(char in text for char in '_./-')


def identifier_terms(text: str) -> tuple[str, ...]:
    """Identifiers in input order, without search limits or path filtering."""
    with TextMatcher() as matcher:
        runs = matcher.runs(text)
    return tuple(dict.fromkeys(text[start:end] for start, end in runs if _identifier(text[start:end])))


def compile_query(text: str, *, mode: MatchMode, limits: QueryLimits) -> CompiledQuery:
    if mode not in ('all', 'any', 'phrase'):
        raise QueryError('match must be all, any or phrase')
    if not isinstance(text, str) or not text.strip() or len(text) > limits.max_chars:
        raise QueryError(f'query must contain 1 to {limits.max_chars} characters')
    with TextMatcher() as matcher:
        parts = []
        words = matcher.tokens(text)
        identifiers = [(start, end) for start, end in matcher.runs(text) if _identifier(text[start:end])]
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
        position = _positions(text)
        return [(word, position(start), position(end)) for word, start, end in native]

    def runs(self, text: str) -> list[tuple[int, int]]:
        """Identifier-shaped runs of ``text`` as character offsets, made of whole native tokens."""
        return [(start, end) for start, end, *_ in _runs(text, self._tokenizer.tokens(text))]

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
        # it returns is converted to string offsets. Only a phrase needs every
        # occurrence of a part; otherwise its first decides both membership and
        # the earliest span.
        native = self._tokenizer.tokens(body)
        if not native:
            return None
        every = query.mode == 'phrase'
        if every and not query.has_identifiers:
            span = _word_phrase(query, native)
            if span is None:
                return None
            start, end = span
            if not body.isascii():
                encoded = body.encode('utf-8')
                start, end = len(encoded[:start].decode('utf-8')), len(encoded[:end].decode('utf-8'))
            return MatchSpan(start, end)
        literals = _literals(query, body, native, every=every) if query.has_identifiers else {}
        words = list(map(itemgetter(0), native))
        word_occurrences = {}
        occurrences = []
        for part in query.parts:
            if part.identifier:
                found = literals.get(part.text.casefold(), [])
            else:
                word = part.words[0]
                if word not in word_occurrences:
                    word_occurrences[word] = [(index, index + 1, native[index][1], native[index][2])
                                             for index in islice(_indices(words, word), None if every else 1)]
                found = word_occurrences[word]
            occurrences.append(found)
        span = _first_occurrence(query.mode, occurrences)
        if span is None:
            return None
        start, end = span
        if not body.isascii():
            encoded = body.encode('utf-8')
            start, end = len(encoded[:start].decode('utf-8')), len(encoded[:end].decode('utf-8'))
        return MatchSpan(start, end)


def _word_phrase(query, native):
    """KMP finds repeated-word phrases in linear time and query-sized memory."""
    pattern = [part.words[0] for part in query.parts]
    fallback = [0] * len(pattern)
    matched = 0
    for index in range(1, len(pattern)):
        while matched and pattern[index] != pattern[matched]:
            matched = fallback[matched - 1]
        if pattern[index] == pattern[matched]:
            matched += 1
        fallback[index] = matched
    matched = 0
    for index, (word, _start, end) in enumerate(native):
        while matched and word != pattern[matched]:
            matched = fallback[matched - 1]
        if word == pattern[matched]:
            matched += 1
        if matched == len(pattern):
            return native[index + 1 - matched][1], end
    return None


def _literals(query: CompiledQuery, body: str, native, *, every: bool) -> dict[str, list[tuple[int, int, int, int]]]:
    """Each wanted identifier's occurrences: first and stop token, then byte start and end."""
    wanted = {part.text.casefold() for part in query.parts if part.identifier}
    literals: dict[str, list[tuple[int, int, int, int]]] = {}
    for start, end, low, high, first, stop in _runs(body, native):
        literal = body[start:end].casefold()
        if literal not in wanted or (not every and literal in literals):
            continue
        literals.setdefault(literal, []).append((first, stop, low, high))
        if not every and len(literals) == len(wanted):
            break
    return literals


def _indices(words: list[str], target: str):
    """Every index of ``target`` in ``words``, in order."""
    index = -1
    while True:
        try:
            index = words.index(target, index + 1)
        except ValueError:
            return
        yield index


def _first_occurrence(mode: MatchMode, occurrences) -> tuple[int, int] | None:
    """The earliest matching byte span over each part's occurrences."""
    if mode == 'any':
        return min(((start, end) for found in occurrences for _, _, start, end in found), default=None)
    if not all(occurrences):
        return None
    if mode == 'all':
        return min((start, end) for found in occurrences for _, _, start, end in found)
    # Match the entire phrase occurrence, rather than accepting a literal
    # elsewhere in a document that contains a punctuation-free phrase. Each
    # later part is found by the token it must start at.
    following = []
    indexed = {}
    for found in occurrences[1:]:
        identity = id(found)
        if identity not in indexed:
            starting: dict[int, tuple[int, int]] = {}
            for first, stop, _, end in found:
                starting.setdefault(first, (stop, end))
            indexed[identity] = starting
        following.append(indexed[identity])
    for _, stop, start, end in occurrences[0]:
        for starting in following:
            step = starting.get(stop)
            if step is None:
                break
            stop, end = step
        else:
            return start, end
    return None


def excerpt(body: str, span: MatchSpan | None, limit: int) -> tuple[str, bool]:
    """A bounded window centered on the first match, or the start without one."""
    from daecore.documents.excerpts import word_window

    if len(body) <= limit:
        return body, False
    center = (span.start + span.end) // 2 if span else 0
    start = min(max(0, center - limit // 2), len(body) - limit)
    return word_window(body, start, start + limit, anchor=(span.start, span.end) if span else None), True
