"""The current text of Word paragraphs as pieces: words, written links and bookmarks."""
from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial

from daecore.document_extraction.readers.office_package import Link
from daecore.document_extraction.readers.office_xml import EQUATIONS, R
from daecore.document_extraction.readers.symbol_fonts import symbol, typed
from daecore.document_extraction.readers.word_styles import Style, WordStyles
from daecore.document_extraction.readers.word_xml import W, final_children
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Piece, has_words, linked

_CHARACTERS = {W + 'tab': '\t', W + 'ptab': '\t', W + 'br': '\n', W + 'cr': '\n', W + 'noBreakHyphen': '-'}
# Content no unit holds, and the reason its omission is noted under.
_OMITTED = {**dict.fromkeys((W + 'drawing', W + 'pict', W + 'object'), 'Word_drawings_textboxes_and_objects'),
            **dict.fromkeys(EQUATIONS, 'Word_equations')}
# They hold no text, but a paragraph's tab stops look like tabs.
_PROPERTIES = frozenset({W + 'pPr', W + 'rPr'})


class WordText:
    """Reads the text of one part of the document, whose links its hyperlinks name."""

    def __init__(self, builder: NativeBuilder, links: Mapping[str, Link], styles: WordStyles):
        self._builder = builder
        self._links = links
        self._styles = styles
        self._paragraph_style = Style()
        # Where the block being read lies, for the notes of what it leaves out.
        self.location: dict = {}
        self._readers = {
            W + 't': _words,
            W + 'sym': _symbol,
            W + 'bookmarkStart': lambda element: [('anchor', element.get(W + 'name', ''))],
            W + 'instrText': self._instruction,
            W + 'fldSimple': self._simple_field,
            W + 'p': self._paragraph,
            W + 'r': self._run,
            W + 'hyperlink': self._hyperlink,
            W + 'ruby': self._ruby,
        }

    def pieces(self, element) -> list[Piece]:
        tag = element.tag
        if (read := self._readers.get(tag)) is not None:
            return read(element)
        if tag in _CHARACTERS:
            return [_CHARACTERS[tag]]
        if tag in _OMITTED:
            self._builder.omit(_OMITTED[tag], self.location, measure='elements')
            return []
        return [] if tag in _PROPERTIES else self._children(element)

    def _children(self, element) -> list[Piece]:
        return [piece for child in final_children(element) for piece in self.pieces(child)]

    def _paragraph(self, paragraph) -> list[Piece]:
        # A paragraph's style can hide its runs.
        self._paragraph_style = self._styles.of_paragraph(paragraph)
        return self._children(paragraph)

    def _run(self, run) -> list[Piece]:
        if not self._styles.hides(run, self._paragraph_style):
            return self._children(run)
        hidden = sum(len(node.text or '') for node in run.iter(W + 't'))
        if hidden:
            self._builder.omit('Word_hidden_text', self.location, extent=hidden, measure='characters')
        return []

    def _ruby(self, element) -> list[Piece]:
        """A word with its reading printed above it: the reading follows the word in parentheses."""
        word, reading = ([piece for part in element.iterchildren(W + name) for piece in self._children(part)]
                         for name in ('rubyBase', 'rt'))
        return [*word, '(', *reading, ')'] if has_words(reading) else word

    def _instruction(self, element) -> list[Piece]:
        self._note_field(element.text)
        return []

    def _simple_field(self, element) -> list[Piece]:
        self._note_field(element.get(W + 'instr'))
        return self._children(element)

    def _note_field(self, instruction: str | None) -> None:
        if instruction and re.search(r'\bHYPERLINK\b', instruction, re.I):
            self._builder.omit('Word_field_hyperlinks', self.location, measure='links')

    def _hyperlink(self, element) -> list[Piece]:
        pieces = self._children(element)
        target = self._target(element)
        return linked(pieces, target) if target else pieces

    def _target(self, hyperlink) -> str | None:
        link = self._links.get(hyperlink.get(R + 'id'))
        anchor = hyperlink.get(W + 'anchor')
        base = link.target if link is not None and link.external else ''
        return f'{base}#{anchor}' if anchor else base


def _words(element) -> list[Piece]:
    return [typed(element.text or '', partial(_symbol_font, element))]


def _symbol_font(element) -> str | None:
    """The font of the run some text lies in, as Word takes it for characters of the private area."""
    run = next(element.iterancestors(W + 'r'), None)
    fonts = None if run is None else run.find(f'{W}rPr/{W}rFonts')
    return None if fonts is None else fonts.get(W + 'hAnsi') or fonts.get(W + 'ascii')


def _symbol(element) -> list[Piece]:
    """A character that the file names by its font and code."""
    try:
        code = int(element.get(W + 'char', ''), 16)
    except ValueError:
        code = 0
    return [symbol(element.get(W + 'font'), code)]
