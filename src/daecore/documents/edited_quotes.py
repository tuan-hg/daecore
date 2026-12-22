"""A document's quoted words after an edit: where they stand now, and what changed."""

from __future__ import annotations

from daecore.documents._quoted_words import Span, char_range, covering, quote_context, touches
from daecore.documents.locators import DocumentLocator, LocatorReading
from daecore.documents.outline import DocumentOutline, match_heading
from daecore.documents.replaced_words import SENTENCE_END, replaced_words, where_they_differ
from daecore.documents.text import TextPositions


def _region(locator: DocumentLocator, outline: DocumentOutline, positions: TextPositions) -> Span:
    """The characters of the section that held the quoted words, or of the whole document once no heading matches it."""
    entry = outline.entries[0] if locator.heading is None else match_heading(outline, locator.heading).entry
    if entry is None:
        return 0, len(outline.text)
    return char_range(positions, entry, subtree=locator.cited != 'section')


def read_edited_quote(locator: DocumentLocator, outline: DocumentOutline) -> LocatorReading | None:
    """Where the words that replaced a quote stand, once the document no longer holds it; None when nothing did, or the
    file's decoder wrote what stands there."""
    positions = TextPositions(outline.text)
    words = replaced_words(outline.text, locator, _region(locator, outline, positions), SENTENCE_END)
    if words is None or touches(outline.generated, words):
        return None
    span = positions.char_to_byte(words[0]), positions.char_to_byte(words[1])
    holder, _cited = covering(outline, *span)
    return LocatorReading('modified', holder.path or None, span, holder.ordinal)


def compare_quote(locator: DocumentLocator, outline: DocumentOutline, span: Span) -> tuple[str, str] | None:
    """What quoted words were when cited, and what stands at the byte ``span`` now, both cut to the part that differs.

    Words that still stand there are compared with the text beside them, then with the headings above them. None when
    only spacing differs.
    """
    positions, quote = TextPositions(outline.text), locator.quote or ''
    words = positions.byte_to_char(span[0]), positions.byte_to_char(span[1])
    stands = outline.text[slice(*words)]
    if stands.split() != quote.split():
        return where_they_differ(quote, stands)
    holder, cited = covering(outline, *span)
    before, after = quote_context(positions, char_range(positions, holder, subtree=cited != 'section'), words)
    return (where_they_differ(f'{locator.prefix or ""}{quote}{locator.suffix or ""}', f'{before or ""}{quote}{after or ""}')
            or where_they_differ(' > '.join(locator.heading.path if locator.heading else ()), ' > '.join(holder.path)))


__all__ = ['compare_quote', 'read_edited_quote']
