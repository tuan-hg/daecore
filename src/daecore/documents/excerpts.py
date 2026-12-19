"""Exact text slices that prefer whole words inside a caller's hard bound."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

# The characters of Chinese and Japanese, which put no spaces between words, as a regular expression class:
# the iteration mark and zero (々 to 〇), kana with its halfwidth forms, and ideographs. Korean spaces its words.
# The keyword index cuts words by them too, so a change here makes each index cut its stored text again.
UNSPACED = ('\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f'
            '\U00020000-\U000323af')
_UNSPACED = re.compile(f'[{UNSPACED}]')


def _attached(char: str) -> bool:
    """A mark belonging to the character before it: a combining mark or variation
    selector, or a halfwidth voicing mark."""
    return unicodedata.category(char).startswith('M') or char in '\uff9e\uff9f'


def _breaks_beside(char: str) -> bool:
    """Text may break beside any character of a language that puts no spaces between words."""
    return _UNSPACED.match(char) is not None and not _attached(char)


def _word_part(char: str) -> bool:
    # Keep combining marks and common identifier connectors with their words.
    return not _breaks_beside(char) and (
        char.isalnum() or char in "_./-'’" or unicodedata.category(char).startswith('M'))


def _inside_word(text: str, position: int) -> bool:
    # A mark is never cut from the character it belongs to.
    return 0 < position < len(text) and (
        _attached(text[position]) or _word_part(text[position - 1]) and _word_part(text[position]))


def whole_cut(text: str, end: int) -> int:
    """``end`` moved back so the cut never separates a character from a mark belonging to it."""
    while 0 < end < len(text) and _attached(text[end]):
        end -= 1
    return end


def _marks_end(text: str, end: int) -> int:
    """``end`` moved past the marks belonging to the character before it."""
    while end < len(text) and _attached(text[end]):
        end += 1
    return end


def _space_or_break(text: str, position: int) -> bool:
    """Whether a prefix may end at ``position``: beside whitespace, an ideograph or
    kana, and never before a mark belonging to the character before it."""
    if _attached(text[position]):
        return False
    return any(text[index].isspace() or _breaks_beside(text[index]) for index in (position - 1, position))


def _word_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    # A boundary is sought within a quarter of the window from each edge. Past
    # that, a long unbroken run such as a URL is cut at the edge itself, never
    # between a character and a mark belonging to it.
    reach = (end - start) // 4
    left, right = start, end
    while left < min(right, start + reach) and _inside_word(text, left):
        left += 1
    if _inside_word(text, left):
        left = start
        while left < right and _attached(text[left]):
            left += 1
    while right > max(left, end - reach) and _inside_word(text, right):
        right -= 1
    if _inside_word(text, right):
        right = end
        while right > left and _attached(text[right]):
            right -= 1
    if start:
        while left < right and text[left].isspace():
            left += 1
    if end < len(text):
        while right > left and text[right - 1].isspace():
            right -= 1
    return left, right


def word_window(text: str, start: int, end: int, *, anchor: tuple[int, int] | None = None) -> str:
    """An exact window on word boundaries, retaining its match when one fits.

    An unbroken word may exceed the allowance. If boundaries would discard
    the match, keep the original window; if they would discard all text, keep
    the bounded fragment, never cutting a character from its marks.
    """
    left, right = _word_bounds(text, start, end)
    # The match runs through the marks of its last character. When even that does not
    # fit, the marks win and the window may leave the match out (operator, 2026-10-21).
    first, last = (anchor[0], _marks_end(text, anchor[1])) if anchor is not None else (0, 0)
    width = end - start
    if anchor is not None and last - first <= width and not (left <= first and last <= right):
        # A match inside a compound can need its beginning just before the original
        # window, and one ending in marks its end just after it. Shift within the
        # allowance, never past the match.
        shifted = max(start, last - width)
        floor = max(0, last - width)
        while shifted > floor and _inside_word(text, shifted):
            shifted -= 1
        stop = min(len(text), shifted + width)
        left, right = _word_bounds(text, shifted, stop)
        if not (left <= first and last <= right):
            # Keep the whole match, never cutting a character from its marks.
            low, high = (start, end) if last <= end else (shifted, stop)
            while low < first and _attached(text[low]):
                low += 1
            return text[low:whole_cut(text, high)]
    if text[left:right].strip():
        return text[left:right]
    # Keep the bounded fragment, still never cutting a character from its marks, even when
    # nothing is left (operator, 2026-10-21).
    while start < end and _attached(text[start]):
        start += 1
    return text[start:whole_cut(text, end)]


def bounded_prefix(text: str, limit: int, *, size: Callable[[str], int] = len) -> str:
    """An exact prefix within a character or rendered-byte allowance."""
    if size(text) <= limit:
        return text
    low, high = 0, min(len(text), max(0, limit))
    while low < high:
        middle = (low + high + 1) // 2
        if size(text[:middle]) <= limit:
            low = middle
        else:
            high = middle - 1
    # Prefer a complete opening, ending beside whitespace or a Chinese or
    # Japanese character within the last quarter of what fits, measured as the
    # caller measures its bound. Without one, punctuation can still separate
    # words there, else the cut falls at the bound, so a long unbroken run such
    # as a URL is shown in part, not dropped.
    floor = _retreat_floor(text, low, size)
    end = low
    while floor < end < len(text) and not _space_or_break(text, end):
        end -= 1
    if 0 < end < len(text) and _space_or_break(text, end) and text[:end].strip():
        return text[:end].rstrip()
    end = low
    while floor < end and _inside_word(text, end):
        end -= 1
    if _inside_word(text, end):
        end = whole_cut(text, low)
    # A first character whose marks alone exceed the bound is left out whole, so the
    # prefix can be empty (operator, 2026-10-21).
    return text[:end].rstrip() or text[:whole_cut(text, low)]


def _retreat_floor(text: str, low: int, size: Callable[[str], int]) -> int:
    """The shortest prefix that keeps three quarters of what fits in ``text[:low]``."""
    fitted = size(text[:low])
    keep = fitted - fitted // 4
    first, last = 0, low
    while first < last:
        middle = (first + last) // 2
        if size(text[:middle]) >= keep:
            last = middle
        else:
            first = middle + 1
    return first


def unframed_text(text: str, header_length: int) -> str:
    """Shown words after a parser frame and the blank lines it leaves, keeping indentation.

    Text without a frame, such as an owned memory's body, is shown exactly.
    """
    return text[header_length:].lstrip('\r\n') if header_length > 0 else text
