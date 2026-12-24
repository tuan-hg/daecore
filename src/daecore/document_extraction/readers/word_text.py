"""The current text of Word paragraphs as pieces: words, written links and bookmarks."""
from __future__ import annotations

import re

from daecore.document_extraction.readers.word_styles import WordStyles
from daecore.document_extraction.readers.word_xml import W, final_children
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Piece

_M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_CHARACTERS = {W + 'tab': '\t', W + 'br': '\n', W + 'cr': '\n'}
# Content no unit holds, and the reason its omission is noted under.
_OMITTED = {**dict.fromkeys((W + 'drawing', W + 'pict', W + 'object'), 'Word_drawings_textboxes_and_objects'),
            **dict.fromkeys((_M + 'oMath', _M + 'oMathPara'), 'Word_equations')}
# Properties and marks, which hold no text of the document.
_UNREAD = frozenset(W + name for name in ('del', 'moveFrom', 'commentReference', 'pPr', 'rPr', 'tblPr', 'tcPr', 'trPr',
                                          'sdtPr'))


class WordText:
    """Reads the text of one part of the document, whose relationships its links name."""

    def __init__(self, builder: NativeBuilder, part, styles: WordStyles):
        self._builder = builder
        self._part = part
        self._styles = styles
        self._paragraph_style: str | None = None
        # Where the block being read lies, for the notes of what it leaves out.
        self.location: dict = {}
        self._readers = {
            W + 't': lambda element: [element.text or ''],
            W + 'bookmarkStart': lambda element: [('anchor', element.get(W + 'name', ''))],
            W + 'instrText': self._instruction,
            W + 'fldSimple': self._simple_field,
            W + 'p': self._paragraph,
            W + 'r': self._run,
            W + 'hyperlink': self._hyperlink,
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
        return [] if tag in _UNREAD else self._children(element)

    def _children(self, element) -> list[Piece]:
        return [piece for child in final_children(element) for piece in self.pieces(child)]

    def _paragraph(self, paragraph) -> list[Piece]:
        # A paragraph's style can hide its runs.
        outer = self._paragraph_style
        self._paragraph_style = self._styles.of_paragraph(paragraph)
        try:
            return self._children(paragraph)
        finally:
            self._paragraph_style = outer

    def _run(self, run) -> list[Piece]:
        if not self._styles.hides(run, self._paragraph_style):
            return self._children(run)
        hidden = sum(len(node.text or '') for node in run.iter(W + 't'))
        if hidden:
            self._builder.omit('Word_hidden_text', self.location, extent=hidden, measure='characters')
        return []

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
        if not target:
            return pieces
        words = ''.join(piece for piece in pieces if isinstance(piece, str))
        return [*(piece for piece in pieces if not isinstance(piece, str)), ('link', words, target)]

    def _target(self, hyperlink) -> str | None:
        relation = self._part.rels.get(hyperlink.get(_R + 'id'))
        anchor = hyperlink.get(W + 'anchor')
        base = relation.target_ref if relation is not None and relation.is_external else ''
        return f'{base}#{anchor}' if anchor else base
