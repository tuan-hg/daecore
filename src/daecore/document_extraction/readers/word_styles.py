"""What a Word document's styles say of the text that names them."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from daecore.document_extraction.limits import NESTING
from daecore.document_extraction.readers.office_xml import is_on
from daecore.document_extraction.readers.word_xml import W

_VANISH = f'{W}rPr/{W}vanish'
_OUTLINE = f'{W}pPr/{W}outlineLvl'
# Word counts from 0, and its 9 is body text.
_HEADING_LEVELS = {str(level - 1): level for level in range(1, 10)}


@dataclass(frozen=True, slots=True)
class Style:
    """A style's name, whether it hides the text that takes it, and the level of the heading it makes of it, or 0."""

    name: str = ''
    hides: bool = False
    level: int = 0


class WordStyles:
    """The style each paragraph takes, the heading that makes of it, and whether Word hides a run's text."""

    def __init__(self, root):
        styles = list(root.iter(W + 'style'))
        # The first of two styles with one id counts, and the last of two defaults.
        self._elements = {(_kind(style), style.get(W + 'styleId')): style for style in reversed(styles)}
        # A document names few of its styles, but asks for one at every paragraph and run.
        self._style = cache(lambda key: _read(self._elements[key], self._elements))
        self._default = next((_read(style, self._elements) for style in reversed(styles)
                              if _kind(style) == 'paragraph' and is_on(style.get(W + 'default'))), Style())
        self._hidden_by_default = _says(root, f'{W}docDefaults/{W}rPrDefault/{_VANISH}') or False

    def of_paragraph(self, paragraph) -> Style:
        """The paragraph style a paragraph names, else the document's default."""
        return self._named(paragraph.find(f'{W}pPr/{W}pStyle'), 'paragraph', self._default)

    def heading_level(self, paragraph) -> int:
        """The level of the heading a paragraph is, or 0. Its own outline level counts before its style's, unless the
        style's name already makes it a heading."""
        style = self.of_paragraph(paragraph)
        own = None if _named_level(style.name) else _outline_level(paragraph)
        return style.level if own is None else own

    def hides(self, run, paragraph_style: Style) -> bool:
        """Whether Word's ``vanish`` setting hides a run's text. The run's own setting decides, else the document's
        defaults if they hide it. Its two styles cancel each other out when both hide it (ISO 29500-1, 17.7.3)."""
        says = _says(run, _VANISH)
        if says is not None:
            return says
        character_style = self._named(run.find(f'{W}rPr/{W}rStyle'), 'character', Style())
        return self._hidden_by_default or character_style.hides != paragraph_style.hides

    def _named(self, reference, kind: str, otherwise: Style) -> Style:
        key = None if reference is None else (kind, reference.get(W + 'val'))
        return self._style(key) if key in self._elements else otherwise


def _kind(style) -> str:
    return style.get(W + 'type', 'paragraph')


def _name(style) -> str:
    name = style.find(W + 'name')
    return '' if name is None else name.get(W + 'val', '')


def _read(style, elements: dict) -> Style:
    """A style as it is once the styles it is based on fill in what it does not say; the nearest one counts."""
    lineage = list(_lineage(style, elements))
    hides = (_says(each, _VANISH) for each in lineage)
    levels = (_named_level(_name(each)) or _outline_level(each) for each in lineage)
    return Style(_name(style), next((says for says in hides if says is not None), False),
                 next((level for level in levels if level is not None), 0))


def _lineage(style, elements: dict) -> Iterator:
    for _step in range(NESTING):  # two styles can be based on each other
        if style is None:
            return
        yield style
        based = style.find(W + 'basedOn')
        style = None if based is None else elements.get((_kind(style), based.get(W + 'val')))


def _named_level(name: str) -> int | None:
    """The level a name gives by itself: Google Docs writes no outline level, and Word gives a title none."""
    heading = re.fullmatch(r'Heading ([1-9])', name, re.I)
    if heading:
        return int(heading[1])
    return 1 if name == 'Title' else None


def _outline_level(element) -> int | None:
    """What a paragraph or a style says of its outline level: a heading's, 0 for body text, or None."""
    outline = element.find(_OUTLINE)
    return None if outline is None else _HEADING_LEVELS.get(outline.get(W + 'val'), 0)


def _says(element, path: str) -> bool | None:
    vanish = element.find(path)
    return None if vanish is None else is_on(vanish.get(W + 'val', 'true'))
