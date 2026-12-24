"""Turn a web page's main region into units in document order.

No CSS is evaluated and no script runs; external resources and local file references are only written links, never
inputs.
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from daecore.document_extraction.readers.page_elements import (
    APART,
    BLOCKS,
    HEADINGS,
    is_entered,
    is_hidden,
    is_left_out,
    is_structural,
    is_walked,
    tag_of,
)
from daecore.document_extraction.readers.page_tables import table_rows
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Piece

# What a browser leaves out of a link address: the spaces and control characters around it, and every tab and line
# break inside it, such as an editor's wrapping of a long address.
_AROUND_ADDRESS = ''.join(map(chr, range(0x21)))
_INSIDE_ADDRESS = re.compile('[\t\n\r]')


def page_address(href: str) -> str:
    return _INSIDE_ADDRESS.sub('', href.strip(_AROUND_ADDRESS))


class PageWalk:
    def __init__(self, builder: NativeBuilder, base: str, region):
        self._builder = builder
        self._base = base
        self._region = region
        self._reading = False
        # Elements are numbered over the whole page, so a block keeps its place when the page marks a region.
        self._ordinal = 0
        # The targets of the links around the blocks being read, innermost last: a page may wrap whole blocks,
        # such as a card's heading and summary, in one link.
        self._around: list[str] = []

    def walk(self, element) -> None:
        """Number each element the walk meets in the page, and read those of the main region."""
        if not is_walked(element):
            return
        self._ordinal += 1
        if self._reading:
            self._read(element)
        elif element is self._region:
            self._read_region(element)
        elif is_entered(element):
            # Outside the region an element is only numbered, on the way to the region.
            for child in element:
                if is_structural(child):
                    self.walk(child)

    def _read_region(self, region) -> None:
        # A link around the region, such as a card around an article, links its blocks as one inside it would.
        links = reversed(list(region.iterancestors('a')))
        self._around = [target for link in links if (target := self._target(link))]
        self._reading = True
        self._read(region)
        self._reading = False
        self._around = []

    def _read(self, element) -> None:
        tag = tag_of(element)
        if tag in HEADINGS:
            if not self._builder.heading(self._linked(self._inline(element)), int(tag[1]), self._location()):
                self._name(element)
        elif tag == 'table':
            self._read_table(element)
        elif not is_entered(element):
            self._builder.block(BLOCKS[tag], self._linked(self._inline(element)), self._location())
        else:
            self._read_children(element)

    def _read_children(self, element) -> None:
        """An element read for its structure: its own loose words as paragraphs between the blocks inside it."""
        self._name(element)
        target = self._target(element)
        if target is not None:
            self._around.append(target)
        loose: list[Piece] = [element.text or '']
        for child in element:
            if is_structural(child):
                self._builder.block('paragraph', self._linked(loose), self._location())
                self.walk(child)
                loose = []
            else:
                loose.extend(self._inline(child))
            loose.append(child.tail or '')
        self._builder.block('paragraph', self._linked(loose), self._location())
        if target is not None:
            self._around.pop()

    def _read_table(self, table) -> None:
        location = self._location()
        self._name(table)
        # A caption is read before the table's rows, where a page writes it.
        for caption in table:
            if tag_of(caption) == 'caption' and not is_hidden(caption):
                self._builder.block('paragraph', self._linked(self._inline(caption)), location)
        rows = table_rows(table, lambda cell: self._linked(self._inline(cell)), self._names)
        if not self._builder.table(rows, location):
            for piece in (piece for row in rows for cell in row for piece in cell.pieces):
                if not isinstance(piece, str) and piece[0] == 'anchor':
                    self._builder.anchor(piece[1])

    def _location(self) -> dict:
        return {'block': max(1, self._ordinal)}

    def _target(self, element) -> str | None:
        """A link element's target, resolved against the page's base; None when it has none it can resolve."""
        if tag_of(element) != 'a' or element.get('href') is None:
            return None
        href = page_address(element.get('href')) or '#'
        try:
            return urljoin(self._base, href) if self._base else href
        except ValueError:
            self._builder.omit('HTML_invalid_link_targets', measure='links')
            return None

    def _inline(self, element) -> list[Piece]:
        """An element's words, links and names on one level."""
        if not tag_of(element) or is_left_out(element):
            return []
        if tag_of(element) == 'br':
            return ['\n']
        inner: list[Piece] = [element.text or '']
        for child in element:
            inner.extend(self._inline(child))
            inner.append(child.tail or '')
        target = self._target(element)
        if target is not None:
            return [*self._names(element), *wrapped(inner, target)]
        pieces = [*self._names(element), *inner]
        return ['\n', *pieces, '\n'] if tag_of(element) in APART else pieces

    def _linked(self, pieces: list[Piece]) -> list[Piece]:
        """A block's pieces inside a link that wraps whole blocks: its words link to that target, and a link of its
        own keeps its own target."""
        return wrapped(pieces, self._around[-1]) if self._around else pieces

    @staticmethod
    def _names(element) -> list[Piece]:
        names = [element.get('id'), element.get('name') if tag_of(element) == 'a' else None]
        return [('anchor', name) for name in dict.fromkeys(names) if name]

    def _name(self, element) -> None:
        for _kind, name in self._names(element):
            self._builder.anchor(name)


def wrapped(pieces: list[Piece], target: str) -> list[Piece]:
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
