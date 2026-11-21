"""Agent memory files cut into passages along their own headings.

An agent app's memory file is Markdown its owner edits freely: new task groups
are prepended, sections are renamed, a word changes. Each passage is the text
under one heading, framed by the headings above it, so it reads on its own and
an edit anywhere else in the file leaves it byte for byte as it was. The file's
title and description are the file's, not any passage's, and no passage
repeats them. Headings at levels 1 and 2 always start a passage; a deeper
heading starts one only inside a section too long to keep whole, and a section
still too long is cut between paragraphs.

Each passage keeps where its own words lie in the normalized file text, as the
UTF-8 byte offsets the file's document outline uses, so a reader of the file
and a reader of the passage agree on its place without parsing either again.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePath

from daecore.chunking.structural import MAX_SECTION_CHARS
from daecore.documents._markdown import front_matter
from daecore.documents.outline import DocumentOutline, OutlineEntry, outline_document
from daecore.documents.text import normalize_document_text
from daecore.parsers._sections import _atomic_at, _atomic_spans, _frontmatter_field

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
    """Cut one memory file's text into passages."""
    text = normalize_document_text(content)
    outline = outline_document(text, markdown=True)
    data = text.encode('utf-8')
    block = front_matter(text)
    head_end = len(text[:block.end()].encode('utf-8')) if block else 0
    first = next((entry for entry in outline.headings if entry.level == 1), None)
    title = (_frontmatter_field(text, 'title') or _frontmatter_field(text, 'name')
             or (first.title if first is not None and first.title else None) or path.stem)
    passages = _Cutter(data, outline.headings).passages((), head_end, len(data), 0)
    return NativeFile(text, outline, title, _frontmatter_field(text, 'description'), tuple(passages))


class _Cutter:
    def __init__(self, data: bytes, headings: tuple[OutlineEntry, ...]):
        self.data, self.headings = data, headings

    def passages(self, headings: tuple[str, ...], start: int, end: int, floor: int) -> list[NativePassage]:
        """The passages of the text between ``start`` and ``end``, framed by ``headings``; its headings at
        ``floor`` and above already cut it."""
        inner = [entry for entry in self.headings if start <= entry.start < end and entry.level > floor]
        if inner:
            top = min(entry.level for entry in inner)
            if top <= BOUNDARY_LEVEL or len(self._text(start, end).strip()) > _budget(headings):
                cuts = [entry for entry in inner if entry.level == top]
                found = self.passages(headings, start, cuts[0].start, top)
                for index, cut in enumerate(cuts):
                    stop = cuts[index + 1].start if index + 1 < len(cuts) else end
                    line = self._text(cut.start, cut.heading_end).strip()
                    if len(line) > LONG_HEADING_CHARS:
                        found += self.passages(headings, cut.start, stop, top)
                    else:
                        found += self.passages((*headings, line), cut.heading_end, stop, top)
                return found
        return self._leaf(headings, start, end)

    def _text(self, start: int, end: int) -> str:
        return self.data[start:end].decode('utf-8')

    def _leaf(self, headings: tuple[str, ...], start: int, end: int) -> list[NativePassage]:
        text = self._text(start, end)
        found = []
        for first, last in _parts(text, _budget(headings)):
            words = text[first:last]
            # Character offsets within this text become byte offsets within the file.
            begin = start + len(text[:first].encode('utf-8'))
            found.append(NativePassage(headings, words, begin, begin + len(words.encode('utf-8'))))
        return found


def _budget(headings: tuple[str, ...]) -> int:
    frame = len('\n\n'.join(headings)) + 2 if headings else 0
    return max(MAX_SECTION_CHARS - frame, MIN_WORDS_CHARS)


def _parts(text: str, budget: int) -> list[tuple[int, int]]:
    """Exact pieces of ``text``, without its surrounding whitespace, each at most ``budget`` characters where
    whole paragraphs, then whole lines, allow; a fenced block or table is one paragraph."""
    whole = _trimmed(text, 0, len(text))
    if whole is None:
        return []
    if whole[1] - whole[0] <= budget:
        return [whole]
    pieces = []
    for first, last in _paragraphs(text):
        if last - first <= budget:
            pieces.append((first, last))
        else:
            pieces.extend(_lines(text, first, last, budget))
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


def _paragraphs(text: str) -> list[tuple[int, int]]:
    """The spans between blank lines that lie outside fenced blocks and tables."""
    spans = _atomic_spans(text)
    found, start = [], 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        if _atomic_at(match.end() - 1, spans) is not None:
            continue
        found.append((start, match.start()))
        start = match.end()
    found.append((start, len(text)))
    return [span for first, last in found if (span := _trimmed(text, first, last)) is not None]


def _lines(text: str, first: int, last: int, budget: int) -> list[tuple[int, int]]:
    """A paragraph longer than the budget, cut after whole lines, and a line longer than it at a space."""
    found, start = [], first
    while last - start > budget:
        window = text[start:start + budget]
        cut = window.rfind('\n')
        if cut <= 0:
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
