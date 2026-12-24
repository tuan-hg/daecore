"""The words of a slide's shapes, and the addresses and slides their links open."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import partial

from daecore.document_extraction.readers.office_package import Link
from daecore.document_extraction.readers.office_xml import ALTERNATE_CONTENT, EQUATIONS, R, forms
from daecore.document_extraction.readers.symbol_fonts import typed
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Piece

A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
_JUMP = 'ppaction://hlinkshowjump?jump='


def shown_children(element) -> Iterator:
    """An element's children, with content in several forms read in its newest, which alone holds the words beside an
    equation."""
    for child in element:
        if child.tag == ALTERNATE_CONTENT:
            yield from shown_children(forms(child)[0])
        else:
            yield child


@dataclass(frozen=True, slots=True)
class Place:
    """A slide's number in its deck, and each slide's number by its part's name, for the links between slides."""

    number: int
    count: int
    numbers: Mapping[str, int]

    def jump(self, action: str) -> int | None:
        """The slide an action such as ``nextslide`` opens, when the deck has it."""
        number = {'firstslide': 1, 'lastslide': self.count, 'nextslide': self.number + 1,
                  'previousslide': self.number - 1}.get(action.removeprefix(_JUMP), 0)
        return number if action.startswith(_JUMP) and 1 <= number <= self.count else None


class SlideText:
    """Reads the text of a slide or of its notes, whose part's links its runs and shapes name."""

    def __init__(self, builder: NativeBuilder, links: Mapping[str, Link], place: Place):
        self._builder = builder
        self._links = links
        self._place = place
        self._location = {'slide': place.number}

    def pieces(self, body) -> list[Piece]:
        """The paragraphs of a text body, one line each; none for a shape without one."""
        pieces: list[Piece] = []
        for paragraph in () if body is None else body.iterchildren(A + 'p'):
            pieces.extend(piece for child in shown_children(paragraph) for piece in self._pieces(child))
            pieces.append('\n')
        return pieces

    def _pieces(self, element) -> list[Piece]:
        if element.tag in {A + 'r', A + 'fld'}:
            return [self._run(element)]
        if element.tag == A + 'br':
            return ['\n']
        if any(node.tag in EQUATIONS for node in element.iter()):
            self._builder.omit('PowerPoint_equations', self._location, measure='elements')
        return []

    def _run(self, run) -> Piece:
        text = run.findtext(A + 't') or ''
        properties = run.find(A + 'rPr')
        if properties is None:
            return text
        text = typed(text, partial(_symbol_font, properties))
        target = self.target(properties)
        return ('link', text, target) if target else text

    def target(self, properties) -> str | None:
        """The address or slide a click on a run or shape opens. An action that no link can show is noted."""
        click = properties.find(A + 'hlinkClick')
        target = None if click is None else self._opened(click)
        if click is not None and target is None:
            self._builder.omit('PowerPoint_unsupported_link_actions', self._location, measure='links')
        if properties.find(A + 'hlinkHover') is not None:
            self._builder.omit('PowerPoint_hover_actions', self._location, measure='links')
        return target

    def _opened(self, click) -> str | None:
        action = click.get('action', '')
        link = self._links.get(click.get(R + 'id'))
        if link is not None and link.external:
            return None if action else link.target
        number = self._place.jump(action)
        if link is not None and action in {'', 'ppaction://hlinksldjump'}:
            number = self._place.numbers.get(link.target)
        return None if number is None else f'#slide-{number}'


def _symbol_font(properties) -> str | None:
    """The font a run names for its symbols, else for all its text."""
    fonts = (properties.find(A + kind) for kind in ('sym', 'latin'))
    return next((font.get('typeface') for font in fonts if font is not None), None)
