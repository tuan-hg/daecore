"""What stands now where quoted words stood, found by the text stored beside them."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from itertools import islice

from daecore.documents._quoted_words import CONTEXT_CHARS, Span, quote_spans, touches
from daecore.documents.excerpts import bounded_prefix
from daecore.documents.locators import DocumentLocator

KEPT_SHARE = 0.5
"""The share of the quoted words a line or sentence must keep to replace them when only one neighbor still stands."""
COMPARED_CHARS = 200
"""Characters shown of quoted words, and of what stands there now."""
SOUGHT_MAX = 100
"""Copies compared of a quote, or of the text beside it. A place among more of them is not told."""

LINE_END = re.compile(r'\n')
SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\n\s*\n|\n(?=\s*[-*|#>]|\s*\d+\.)')
_WORD_PART = re.compile(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|[^\W\d_]+')
_VALUE = re.compile(r'\d[\d._]*|\b(?:true|false)\b', re.IGNORECASE)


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
    if start is not None and end is not None and 0 <= end - start <= _reach(quote):
        return _trimmed(text, (start, end))
    if before is not None:
        beside = _after(text, before[1], ends)
    elif after is not None:
        beside = _before(text, after[0], ends)
    else:
        return None
    words = _trimmed(text, beside)
    return words if words is not None and _kept_share(quote, text[slice(*words)]) >= KEPT_SHARE else None


def _reach(quote: str) -> int:
    """The longest text that counts as having replaced a quote."""
    return 4 * len(quote) + COMPARED_CHARS


def taken_place(text: str, locator: DocumentLocator, copies: Sequence[Span]) -> Span | None:
    """The characters that took a source quote's place although its words still stand elsewhere, at ``copies``.

    They lie between the texts stored beside the quote. When one of those now stands several times, as in a copied
    block, its nearest copy counts only if nothing but a number, true or false changed: new code above an untouched line
    can look the same otherwise.
    """
    quote = locator.quote or ''
    starts = _standing(text, locator.prefix, copies, after=False)
    ends = _standing(text, locator.suffix, copies, after=True)
    place = _between(starts, ends)
    if place is None or place[1] - place[0] > _reach(quote):
        return None
    words = _trimmed(text, place)
    if words is None or touches(copies, words):
        return None
    alone = len(starts) == len(ends) == 1
    return words if alone or _shape(quote) == _shape(text[slice(*words)]) else None


def _between(starts: Sequence[int], ends: Sequence[int]) -> Span | None:
    """The place between two neighbors when one of them stands once, up to the nearest copy of the other."""
    if 1 not in (len(starts), len(ends)):
        return None
    pairs = [(start, end) for start in starts for end in ends if start <= end]
    return min(pairs, key=lambda pair: pair[1] - pair[0], default=None)


def _standing(text: str, stored: str | None, copies: Sequence[Span], *, after: bool) -> list[int]:
    """Where the text stored on one side of a quote stands as it did, each as the offset that faced the quote. Inside a
    copy of the quote it is the quote's own words."""
    if stored is None or _at_edge(stored):
        return [len(text) if after else 0]
    faces = _follows if after else _precedes
    found = (span for span in quote_spans(text, stored) if faces(text, stored, span) and not touches(copies, span))
    return [span[0] if after else span[1] for span in islice(found, SOUGHT_MAX)]


def _precedes(text: str, stored: str, span: Span) -> bool:
    """Whether the text stored before a quote still ends its line, if it did, and else still ends with a whole word."""
    if '\n' in stored[len(stored.rstrip()):]:
        line_end = text.find('\n', span[1])
        return not text[span[1]:line_end if line_end >= 0 else len(text)].strip()
    return not _joined(text, span[1])


def _follows(text: str, stored: str, span: Span) -> bool:
    """Whether the text stored after a quote still starts its line, if it did, and else still starts with a whole word."""
    if '\n' in stored[:len(stored) - len(stored.lstrip())]:
        return not text[text.rfind('\n', 0, span[0]) + 1:span[0]].strip()
    return not _joined(text, span[0])


def _joined(text: str, at: int) -> bool:
    """Whether one word runs across an offset."""
    return re.fullmatch(r'\w\w', text[max(0, at - 1):at + 1]) is not None


def _shape(words: str) -> str:
    """Words with every number, true and false made alike."""
    return ' '.join(_VALUE.sub('0', words).split())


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


__all__ = [
    'COMPARED_CHARS', 'KEPT_SHARE', 'LINE_END', 'SENTENCE_END', 'SOUGHT_MAX', 'replaced_words', 'taken_place',
    'where_they_differ',
]
