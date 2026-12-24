"""What a reader hands the builder, words, written links and named places, and the text they make."""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from daecore.documents.native import form

Link = tuple[str, str, str]  # ('link', text, target)
Anchor = tuple[str, str]  # ('anchor', name)
Piece = str | Link | Anchor

# What document text cannot hold: NUL, and half a character, such as a damaged PDF font map gives.
_UNWRITABLE = re.compile(r'[\x00\ud800-\udfff]')


@dataclass(frozen=True, slots=True)
class Cell:
    """One authored table cell, before its row and column are worked out."""

    pieces: Sequence[Piece]
    rows: int = 1
    columns: int = 1


@dataclass(frozen=True, slots=True)
class Written:
    """The text pieces make, and where their links and named places lie in it."""

    text: str
    links: list[tuple[int, int, str]]
    anchors: list[tuple[int, str]]


def visible(text: str) -> str:
    """Text without soft hyphens, which show only where a line breaks and would split a word in the search index, and
    without U+FFFE, PDFium's mark where it rejoins a word broken at a line end."""
    return text.replace('\u00ad', '').replace('\ufffe', '')


def has_words(pieces: Iterable[Piece]) -> bool:
    return any(visible(piece if isinstance(piece, str) else piece[1] if piece[0] == 'link' else '').strip()
               for piece in pieces)


def linked(pieces: Iterable[Piece], target: str) -> list[Piece]:
    """Pieces inside a link to ``target``: each run of words between links of their own links to it, a link of its
    own keeps its words and target, and an anchor never splits a run: one with words after it in its run lands where
    the run starts, and one with none, such as the name of a link that follows, lands where the run ends."""
    out: list[Piece] = []
    run: list[Piece] = []
    for piece in pieces:
        if isinstance(piece, str) or piece[0] == 'anchor':
            run.append(piece)
        else:
            out.extend([*_linked_run(run, target), piece])
            run = []
    return [*out, *_linked_run(run, target)]


def _linked_run(run: list[Piece], target: str) -> list[Piece]:
    """Words and anchors as the anchors with words after them, one link of all the words, and the other anchors."""
    last = max((index for index, piece in enumerate(run) if isinstance(piece, str) and piece.strip()), default=-1)
    words = [piece for piece in run if isinstance(piece, str)]
    before = [piece for piece in run[:last + 1] if not isinstance(piece, str)]
    after = [piece for piece in run[last + 1:] if not isinstance(piece, str)]
    return [*before, *([('link', ''.join(words), target)] if words else []), *after]


class PieceWriter:
    """Write pieces as text the document can hold, counting the characters it replaced."""

    def __init__(self, stand_in: str | None = None):
        # A character the decoder put where its input held a NUL its parser cannot keep: it counts as that NUL.
        self._stand_in = stand_in
        self.replaced = 0

    def name(self, written: str) -> str | None:
        """An anchor's name within its bound, or None for one that cannot be kept."""
        name = self._restored(written)
        return name[:form.NAME_CHARS] if form.usable_name(name) else None

    def write(self, pieces: Iterable[Piece], *, single_line: bool) -> Written:
        parts: list[str] = []
        links: list[tuple[int, int, str]] = []
        anchors: list[tuple[int, str]] = []
        length = 0
        for piece in pieces:
            if not isinstance(piece, str) and piece[0] == 'anchor':
                if name := self.name(piece[1]):
                    anchors.append((length, name))
                continue
            text = self._clean(piece if isinstance(piece, str) else piece[1], single_line)
            if not isinstance(piece, str) and self._links(text, target := self._restored(piece[2])):
                links.append((length, length + len(text), target))
            parts.append(text)
            length += len(text)
        return _trimmed(''.join(parts), links, anchors)

    @staticmethod
    def _links(text: str, target: str) -> bool:
        return bool(text.strip()) and form.usable_target(target)

    def _restored(self, text: str) -> str:
        """The text with each stand-in back as the NUL it stands for."""
        return text.replace(self._stand_in, '\x00') if self._stand_in and text else text

    def _clean(self, text: str, single_line: bool) -> str:
        """The visible text with normalized line ends, and U+FFFD, counted, for each character it cannot hold."""
        text = visible(self._restored(text))
        text, replaced = _UNWRITABLE.subn('\ufffd', text.replace('\r\n', '\n').replace('\r', '\n'))
        self.replaced += replaced
        return re.sub(r'\s+', ' ', text) if single_line else text


def _trimmed(joined: str, links, anchors) -> Written:
    """The text without the space around it. A link keeps only the words it covers, never the space around them."""
    text = joined.strip()
    left = len(joined) - len(joined.lstrip())
    kept = []
    for start, end, target in links:
        words = joined[start:end]
        at = start + len(words) - len(words.lstrip()) - left
        kept.append((at, at + len(words.strip()), target))
    return Written(text, kept, [(min(max(0, offset - left), len(text)), name) for offset, name in anchors])
