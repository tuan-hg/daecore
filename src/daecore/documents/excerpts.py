"""Exact text slices that prefer whole words inside a caller's hard bound."""
from __future__ import annotations

import unicodedata
from collections.abc import Callable


def _word_part(char: str) -> bool:
    # Keep combining marks and common identifier connectors with their words.
    return char.isalnum() or char in "_./-'’" or unicodedata.category(char).startswith('M')


def _inside_word(text: str, position: int) -> bool:
    return 0 < position < len(text) and _word_part(text[position - 1]) and _word_part(text[position])


def _word_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left, right = start, end
    while left < right and _inside_word(text, left):
        left += 1
    while right > left and _inside_word(text, right):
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
    the match or all text, keep the original bounded fragment instead.
    """
    left, right = _word_bounds(text, start, end)
    if anchor is not None and anchor[1] - anchor[0] <= end - start and not (left <= anchor[0] and anchor[1] <= right):
        # A match inside a compound can need its beginning just before the
        # original window. Shift left within the allowance, never past the match.
        shifted = start
        floor = max(0, anchor[1] - (end - start))
        while shifted > floor and _inside_word(text, shifted):
            shifted -= 1
        left, right = _word_bounds(text, shifted, min(len(text), shifted + end - start))
        if not (left <= anchor[0] and anchor[1] <= right):
            return text[start:end]
    return text[left:right] if text[left:right].strip() else text[start:end]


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
    # Prefer a complete whitespace-delimited opening. For writing without
    # spaces, punctuation can still separate words inside that allowance.
    end = low
    if end < len(text) and not text[end].isspace():
        while end > 0 and not text[end - 1].isspace():
            end -= 1
    return text[:end].rstrip() or word_window(text, 0, low)


def unframed_text(text: str, header_length: int) -> str:
    """Shown words after a parser frame and leading blank lines; keep indentation."""
    return text[header_length:].lstrip('\r\n')
