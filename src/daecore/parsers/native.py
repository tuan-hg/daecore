"""Agent memory files cut into passages along their own headings.

An agent app's memory file is Markdown its owner edits freely: new task groups
are prepended, sections are renamed, a word changes. Each passage is the text
under one heading, framed by the heading lines above it as written, so it reads
on its own and an edit anywhere else in the file leaves it byte for byte as it
was. The file's front matter, title and description are the file's, not any
passage's, and no passage repeats them. Headings at levels 1 and 2 always start
a passage; a deeper heading starts one only inside a section too long to keep
whole, and a section still too long is cut between paragraphs, never inside a
fenced block or table that fits a passage of its own.

Each passage keeps where its own words lie in the normalized file text, as the
UTF-8 byte offsets the file's document outline uses, so a reader of the file
and a reader of the passage agree on its place without parsing either again.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import PurePath

from daecore.chunking.structural import MAX_SECTION_CHARS, AtomicSpan, atomic_at, atomic_spans
from daecore.documents._markdown import front_matter, front_matter_scalars
from daecore.documents.outline import DocumentOutline, OutlineEntry, outline_document
from daecore.documents.text import normalize_document_text
from daecore.input_budget import charge, parsing_budget

# Headings at this level or above always start a passage: a memory file's top-level groups and their sections.
BOUNDARY_LEVEL = 2
# A heading this long is text, not a label: it stays in its section's words instead of framing every passage below.
LONG_HEADING_CHARS = 500
# The least room a passage's own words get however long the headings above it are.
MIN_WORDS_CHARS = 1_000
_PARAGRAPH_BREAK = re.compile(r'\n[ \t]*\n')


@dataclass(frozen=True, slots=True)
class NativePassage:
    """One passage: the heading lines above it, outermost first and as written, and its own words."""

    headings: tuple[str, ...]
    words: str
    start: int  # UTF-8 byte offsets of ``words`` in the normalized file text
    end: int

    @property
    def frame(self) -> str:
        return '\n\n'.join(self.headings)

    @property
    def body(self) -> str:
        """The stored text: the headings above the passage, then its own words."""
        return f'{self.frame}\n\n{self.words}' if self.headings else self.words

    @property
    def header_length(self) -> int:
        """How many leading characters of ``body`` are its headings."""
        return len(self.frame) + 2 if self.headings else 0


@dataclass(frozen=True, slots=True)
class NativeFile:
    """A memory file as read: its normalized text and outline, its own title and description, and its passages."""

    text: str
    outline: DocumentOutline
    title: str
    description: str | None
    passages: tuple[NativePassage, ...]


def native_file(content: str, path: PurePath) -> NativeFile:
    """Cut one memory file's text into passages, within one file's parsing limits."""
    with parsing_budget(path):
        text = normalize_document_text(content)
        data = text.encode('utf-8')
        # The outline's Markdown parse holds the most at once, as on every other parser's path.
        charge(allocation=len(data) * 12)
        outline = outline_document(text, markdown=True)
        # One front-matter block: the outline leaves it out, no passage starts inside it, and its fields are the file's.
        block = front_matter(text)
        fields = _fields(block)
        head_end = len(text[:block.end()].encode('utf-8')) if block else 0
        first = next((entry for entry in outline.headings if entry.level == 1), None)
        title = (fields.get('title') or fields.get('name')
                 or (first.title if first is not None and first.title else None) or path.stem)
        passages = _Cutter(data, outline.headings).passages((), head_end, len(data), 0)
        return NativeFile(text, outline, title, fields.get('description'), tuple(passages))


def _fields(block: re.Match[str] | None) -> dict[str, str]:
    """The front matter's text fields that it declares once; none from a block that is not valid metadata."""
    if block is None:
        return {}
    found: dict[str, list[str | None]] = {}
    for key, value in front_matter_scalars(block.group(2), block.group(1)) or ():
        found.setdefault(key, []).append(value)
    return {key: values[0].strip() for key, values in found.items()
            if len(values) == 1 and values[0] is not None and values[0].strip()}


class _Cutter:
    def __init__(self, data: bytes, headings: tuple[OutlineEntry, ...]):
        self.data, self.headings = data, headings
        self.starts = [entry.start for entry in headings]

    def passages(self, headings: tuple[str, ...], start: int, end: int, floor: int) -> list[NativePassage]:
        """The passages of the text between ``start`` and ``end``, framed by ``headings``; its headings at
        ``floor`` and above already cut it."""
        inner = [entry for entry in self._within(start, end) if entry.level > floor]
        if inner:
            top = min(entry.level for entry in inner)
            if top <= BOUNDARY_LEVEL or self._oversize(headings, start, end):
                cuts = [entry for entry in inner if entry.level == top]
                found = self.passages(headings, start, cuts[0].start, top)
                for index, cut in enumerate(cuts):
                    stop = cuts[index + 1].start if index + 1 < len(cuts) else end
                    line = self._line(cut)
                    if len(line) > LONG_HEADING_CHARS:
                        found += self.passages(headings, cut.start, stop, top)
                    else:
                        found += self.passages((*headings, line), cut.heading_end, stop, top)
                return found
        return self._leaf(headings, start, end)

    def _within(self, start: int, end: int) -> tuple[OutlineEntry, ...]:
        """The headings that start in ``[start, end)``, found without reading the others."""
        first, last = bisect_left(self.starts, start), bisect_left(self.starts, end)
        charge(work=last - first + 1)
        return self.headings[first:last]

    def _text(self, start: int, end: int) -> str:
        return self.data[start:end].decode('utf-8')

    def _line(self, entry: OutlineEntry) -> str:
        """A heading as written, without its line ending."""
        return self._text(entry.start, entry.heading_end).rstrip('\n')

    def _oversize(self, headings: tuple[str, ...], start: int, end: int) -> bool:
        budget = _budget(headings)
        # A character takes at least one byte, so a range no longer in bytes fits.
        return end - start > budget and len(self._text(start, end).strip()) > budget

    def _holds_words(self, start: int, end: int) -> bool:
        """Whether the range holds more than heading lines: a heading with nothing under it is no passage, and
        neither is a section of deeper headings alone. A heading too long to frame anything is text."""
        position = start
        for entry in self._within(start, end):
            if len(self._line(entry)) > LONG_HEADING_CHARS:
                continue
            if self._text(position, entry.start).strip():
                return True
            position = entry.heading_end
        return bool(self._text(position, end).strip())

    def _leaf(self, headings: tuple[str, ...], start: int, end: int) -> list[NativePassage]:
        if not self._holds_words(start, end):
            return []
        text = self._text(start, end)
        found, char_at, byte_at = [], 0, start
        for first, last in _parts(text, _budget(headings)):
            # Character offsets within this text become byte offsets within the file, a piece at a time.
            byte_at += len(text[char_at:first].encode('utf-8'))
            words = text[first:last]
            size = len(words.encode('utf-8'))
            charge(objects=1)
            found.append(NativePassage(headings, words, byte_at, byte_at + size))
            char_at, byte_at = last, byte_at + size
        return found


def _budget(headings: tuple[str, ...]) -> int:
    frame = len('\n\n'.join(headings)) + 2 if headings else 0
    return max(MAX_SECTION_CHARS - frame, MIN_WORDS_CHARS)


def _parts(text: str, budget: int) -> list[tuple[int, int]]:
    """Exact pieces of ``text``, without its surrounding blank lines, each at most ``budget`` characters where
    whole paragraphs, then whole lines, allow; a fenced block or table is cut only when it alone is too long."""
    whole = _trimmed(text, 0, len(text))
    if whole is None:
        return []
    if whole[1] - whole[0] <= budget:
        return [whole]
    spans = atomic_spans(text)
    pieces = []
    for first, last in _paragraphs(text, spans):
        if last - first <= budget:
            pieces.append((first, last))
        else:
            pieces.extend(_lines(text, first, last, budget, spans))
    parts, current = [], None
    for first, last in pieces:
        if current is not None and last - current[0] <= budget:
            current = (current[0], last)
            continue
        if current is not None:
            parts.append(current)
        current = (first, last)
    if current is not None:
        parts.append(current)
    return [trimmed for first, last in parts if (trimmed := _trimmed(text, first, last)) is not None]


def _paragraphs(text: str, spans: list[AtomicSpan]) -> list[tuple[int, int]]:
    """The spans between blank lines that lie outside fenced blocks and tables."""
    found, start = [], 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        if atomic_at(match.end() - 1, spans) is not None:
            continue
        found.append((start, match.start()))
        start = match.end()
    found.append((start, len(text)))
    return [span for first, last in found if (span := _trimmed(text, first, last)) is not None]


def _lines(text: str, first: int, last: int, budget: int, spans: list[AtomicSpan]) -> list[tuple[int, int]]:
    """A paragraph longer than the budget, cut after whole lines, before a fenced block or table that fits a piece
    of its own rather than inside it, and a line longer than the budget at a space."""
    found, start = [], first
    while last - start > budget:
        window = text[start:start + budget]
        cut = window.rfind('\n')
        if cut > 0:
            # Inside a block that fits a piece of its own, cut at the line break before it instead, unless the block
            # opens this piece; pieces are joined again wherever they fit.
            block = atomic_at(start + cut, spans)
            if block is not None and block.end - block.start <= budget and block.start - 1 > start:
                cut = block.start - 1 - start
        else:
            cut = window.rfind(' ')
        cut = start + (cut if cut > 0 else budget)
        found.append((start, cut))
        start = cut
    found.append((start, last))
    return found


def _trimmed(text: str, first: int, last: int) -> tuple[int, int] | None:
    """The span without the blank lines before it or the whitespace after it. A piece that starts a line keeps the
    line's indentation, so an indented block reads as it does in the file; one cut inside a line starts at a word."""
    piece = text[first:last].rstrip()
    lead = len(piece) - len(piece.lstrip())
    if lead == len(piece):
        return None
    line = piece.rfind('\n', 0, lead) + 1
    if line == 0 and first > 0 and text[first - 1] != '\n':
        line = lead
    return first + line, first + len(piece)


__all__ = ['NativeFile', 'NativePassage', 'native_file']
