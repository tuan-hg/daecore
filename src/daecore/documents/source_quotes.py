"""A quote of a source file: bound to the file when cited, and judged against the file as it is now."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from daecore.documents._quoted_words import Span, first_and_count, named_places, quote_spans
from daecore.documents.locators import CitationStatus, DocumentLocator, LocatorError, locate_words
from daecore.documents.outline import outline_document
from daecore.documents.replaced_words import (
    LINE_END,
    SOUGHT_MAX,
    replaced_words,
    taken_place,
    where_they_differ,
)
from daecore.documents.text import TextPositions


def _word(char: str) -> bool:
    return char.isalnum() or char == '_'


def _continues(edge: str, beside: str, beyond: str) -> bool:
    """Whether the characters beside a quote's edge carry its last word on."""
    if not _word(edge):
        return False
    return _word(beside) or beside == '-' and _word(beyond) or beside == '.' and edge.isdigit() and beyond.isdigit()


def _whole(text: str, span: Span) -> bool:
    start, end = span
    return not (start and _continues(text[start], text[start - 1], text[max(0, start - 2):start - 1])
                or _continues(text[end - 1], text[end:end + 1], text[end + 1:end + 2]))


def whole_spans(text: str, quote: str) -> Iterator[Span]:
    """Every copy of a quote that cuts no word at either end, so ``3`` is never found in ``30`` or ``3.5``, nor
    ``--dry-run`` in ``--dry-run-all``."""
    return (span for span in quote_spans(text, quote) if _whole(text, span))


def holds_quote(text: str, quote: str) -> bool:
    # Almost every quote stands exactly as it was stored, which a plain search answers many times faster.
    exact = text.find(quote)
    if exact >= 0 and _whole(text, (exact, exact + len(quote))):
        return True
    return next(whole_spans(text, quote), None) is not None


def locate_source_quote(
    text: str, quote: str, *, scope: str, path: str, renewing: DocumentLocator | None = None,
) -> DocumentLocator:
    """Bind a quote that stands exactly once in a source file's normalized text.

    ``renewing`` is the locator it was bound under. Once other words stand there the quote is refused, since a copy
    elsewhere in the file is not what was cited.
    """
    if renewing is not None and (words := read_source_quote(renewing, text).words) is not None:
        raise LocatorError('quote_not_found', (
            f'{words[1]!r} now stands in {path} where target_quote was cited; edit the citation to quote the words that '
            'support the claim now, the same ones if they only moved, or correct the memory'
        ))
    outline = outline_document(text, markdown=False)
    found, count = first_and_count(whole_spans(text, quote))
    if not count:
        raise LocatorError('quote_not_found', (
            f'target_quote does not occur in {path} as it is now; copy whole words from the file '
            '(spacing and line breaks may differ)'
        ))
    if count > 1:
        raise LocatorError('ambiguous_quote', (
            f'target_quote occurs {count} times in {path}, {named_places(outline, TextPositions(text), found)}; '
            'quote more of the surrounding code so it occurs once'
        ))
    return locate_words(outline, found[0], scope=scope, path=path)


@dataclass(frozen=True, slots=True)
class SourceReading:
    """What became of a source quote, and for changed words what they were and what stands there now."""

    status: CitationStatus
    words: tuple[str, str] | None = None


def _untouched(locator: DocumentLocator, text: str) -> bool:
    """Whether a quote stands between the very text stored beside it: the usual answer, from one plain search."""
    before, quote = locator.prefix or '', locator.quote or ''
    at = text.find(f'{before}{quote}{locator.suffix or ""}')
    return at >= 0 and _whole(text, (at + len(before), at + len(before) + len(quote)))


def read_source_quote(locator: DocumentLocator, text: str) -> SourceReading:
    """Judge a stored quote by its own words: text beside it changes nothing, and neither does a copy of it, unless
    other words now stand in the place that was cited."""
    quote = locator.quote or ''
    if _untouched(locator, text):
        return SourceReading('current')
    copies = list(islice(whole_spans(text, quote), SOUGHT_MAX + 1))
    if not copies:
        now = replaced_words(text, locator, (0, len(text)), LINE_END)
        return SourceReading('stale') if now is None else SourceReading('modified', _changed(quote, text, now))
    now = taken_place(text, locator, copies) if len(copies) <= SOUGHT_MAX else None
    words = None if now is None else _changed(quote, text, now)
    return SourceReading('current') if words is None else SourceReading('modified', words)


def _changed(quote: str, text: str, now: Span) -> tuple[str, str] | None:
    return where_they_differ(quote, text[slice(*now)])


__all__ = ['SourceReading', 'holds_quote', 'locate_source_quote', 'read_source_quote']
