"""What stands now where quoted words stood, found by the text stored beside them."""

from __future__ import annotations

import re
from collections import Counter
from itertools import islice

from daecore.documents._quoted_words import CONTEXT_CHARS, Span, quote_spans
from daecore.documents.excerpts import bounded_prefix
from daecore.documents.locators import DocumentLocator

KEPT_SHARE = 0.5
"""The share of the quoted words a line or sentence must keep to replace them when only one neighbor still stands."""
COMPARED_CHARS = 200
"""Characters shown of quoted words, and of what stands there now."""

LINE_END = re.compile(r'\n')
SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\n\s*\n|\n(?=\s*[-*|#>]|\s*\d+\.)')
_WORD_PART = re.compile(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|[^\W\d_]+')


def _kept_share(quote: str, text: str) -> float:
    """The share of a quote's words that a text still holds, each part of a name weighing its length."""
    wanted, held = (Counter(part.lower() for part in _WORD_PART.findall(words)) for words in (quote, text))
    total = sum(len(part) * count for part, count in wanted.items())
    return sum(len(part) * min(count, held[part]) for part, count in wanted.items()) / total if total else 0.0


def _neighbor(text: str, stored: str | None, region: Span) -> Span | None:
    """The only copy in ``region`` of the text stored on one side of a quote."""
    copies = list(islice(quote_spans(text, stored or '', *region), 2))
    return copies[0] if len(copies) == 1 else None


def _at_edge(stored: str | None) -> bool:
    """Whether a quote was the first or last thing in its section or file on the side this text was stored for."""
    return stored is None or not stored.strip() and len(stored) < CONTEXT_CHARS


def replaced_words(text: str, locator: DocumentLocator, region: Span, ends: re.Pattern[str]) -> Span | None:
    """The characters that now stand where the quoted words stood in ``region``, the section or file that held them.

    Whatever stands between the quote's two neighbors replaced it. Beside one neighbor alone, the text up to the next of
    ``ends`` did when it keeps enough of the words. None when nothing stands there or the place cannot be told.
    """
    quote = locator.quote or ''
    before, after = _neighbor(text, locator.prefix, region), _neighbor(text, locator.suffix, region)
    start = before[1] if before else region[0] if _at_edge(locator.prefix) else None
    end = after[0] if after else region[1] if _at_edge(locator.suffix) else None
    if start is not None and end is not None and 0 <= end - start <= 4 * len(quote) + COMPARED_CHARS:
        return _trimmed(text, (start, end))
    if before is not None:
        beside = _after(text, before[1], ends)
    elif after is not None:
        beside = _before(text, after[0], ends)
    else:
        return None
    words = _trimmed(text, beside)
    return words if words is not None and _kept_share(quote, text[slice(*words)]) >= KEPT_SHARE else None


def _trimmed(text: str, span: Span) -> Span | None:
    """The span without the spacing around its words; None when it holds none."""
    words = text[slice(*span)]
    start = span[0] + len(words) - len(words.lstrip())
    return (start, start + len(words.strip())) if words.strip() else None


def _after(text: str, start: int, ends: re.Pattern[str]) -> Span:
    """From ``start`` to the end of the first line or sentence that holds words."""
    while start < len(text) and text[start].isspace():
        start += 1
    end = ends.search(text, start)
    return start, end.start() if end else len(text)


def _before(text: str, end: int, ends: re.Pattern[str]) -> Span:
    """The last line or sentence that holds words before ``end``."""
    while end and text[end - 1].isspace():
        end -= 1
    # Four thousand characters hold any quote with room to spare, so a long file is never scanned from its start.
    return max((match.end() for match in ends.finditer(text, max(0, end - 4000), end)), default=max(0, end - 4000)), end


def where_they_differ(was: str, now: str) -> tuple[str, str] | None:
    """Two texts with their spacing evened, cut to ``COMPARED_CHARS`` around the first difference; None without one."""
    was, now = ' '.join(was.split()), ' '.join(now.split())
    if was == now:
        return None
    if max(len(was), len(now)) <= COMPARED_CHARS:
        return was, now
    same = next((at for at, (one, other) in enumerate(zip(was, now, strict=False)) if one != other),
                min(len(was), len(now)))
    # Both texts are the same up to there, so they start at the same word.
    start = was.rfind(' ', 0, max(0, same - COMPARED_CHARS // 4)) + 1
    return bounded_prefix(was[start:], COMPARED_CHARS), bounded_prefix(now[start:], COMPARED_CHARS)


__all__ = ['COMPARED_CHARS', 'KEPT_SHARE', 'LINE_END', 'SENTENCE_END', 'replaced_words', 'where_they_differ']
