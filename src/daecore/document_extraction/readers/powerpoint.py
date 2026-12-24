"""A PowerPoint file's slides as native units: each under a generated heading, its speaker notes last.

Text follows the stored order of the shapes, and table cells keep their spans.
"""
from __future__ import annotations

from collections.abc import Iterator

from daecore.document_extraction.limits import PPTX_SLIDES, ExtractionLimit
from daecore.document_extraction.readers.office_package import OfficePackage, Part
from daecore.document_extraction.readers.office_xml import R, is_on, positive
from daecore.document_extraction.readers.slide_text import A, Place, SlideText, shown_children
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Cell, Piece, has_words

_P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
_SHAPES = f'{_P}cSld/{_P}spTree'
_TABLE = f'{A}graphic/{A}graphicData/{A}tbl'
_NO_TEXT = frozenset(_P + name for name in ('pic', 'graphicFrame', 'cxnSp', 'contentPart'))


def read(data: bytes) -> NativeBuilder:
    package = OfficePackage(data, '.pptx')
    main = package.main
    slides = [main.links[slide.get(R + 'id')].target for slide in main.root.iterfind(f'{_P}sldIdLst/{_P}sldId')]
    if len(slides) > PPTX_SLIDES:
        raise ExtractionLimit(f'PowerPoint slide limit exceeded ({PPTX_SLIDES:,} slides)')
    builder = NativeBuilder('pptx')
    numbers = {name: number for number, name in enumerate(slides, 1)}
    for number, name in enumerate(slides, 1):
        slide = package.part(name)
        notes = next((part for _kind, part in package.linked(slide, {'notesSlide'})), None)
        _SlideReader(builder, Place(number, len(slides), numbers)).read(slide, notes)
    for reason in sorted(package.omissions):
        builder.omit(reason)
    return builder


class _SlideReader:
    def __init__(self, builder: NativeBuilder, place: Place):
        self._builder = builder
        self._place = place
        self._location = {'slide': place.number}

    def read(self, slide: Part, notes_page: Part | None) -> None:
        content = list(self._shapes(slide.root.find(_SHAPES), SlideText(self._builder, slide.links, self._place)))
        notes = [] if notes_page is None else self._notes(notes_page)
        if not has_words(notes) and not any(_shows_words(kind, value) for kind, value in content):
            self._builder.omit('slides_without_text', self._location, extent=1, measure='slides')
            return
        self._builder.heading(f'Slide {self._place.number}', 1, self._location, role='slide')
        for kind, value in content:
            if kind == 'table':
                self._builder.table(value, self._location)
            else:
                self._builder.block('paragraph', value, self._location, role='links' if kind == 'link' else None)
        if has_words(notes):
            self._builder.block('paragraph', ['Speaker notes:'], self._location, role='label')
            self._builder.block('note', notes, self._location)

    def _notes(self, page: Part) -> list[Piece]:
        """The speaker notes: the text of the notes page's body, not of its header, footer or slide picture."""
        for shape in shown_children(page.root.find(_SHAPES)):
            place = shape.find(f'{_P}nvSpPr/{_P}nvPr/{_P}ph')
            if place is not None and place.get('type') == 'body':
                return SlideText(self._builder, page.links, self._place).pieces(shape.find(_P + 'txBody'))
        return []

    def _shapes(self, group, text: SlideText) -> Iterator[tuple[str, list]]:
        """What each shape holds, a group's shapes in its place: a block of text, a table, or the link it opens."""
        for shape in shown_children(group):
            if shape.tag == _P + 'grpSp':
                yield from self._shapes(shape, text)
            elif shape.tag == _P + 'sp':
                yield 'block', text.pieces(shape.find(_P + 'txBody'))
            elif (table := shape.find(_TABLE)) is not None:
                yield 'table', _rows(table, text)
            elif shape.tag in _NO_TEXT:
                self._builder.omit('PowerPoint_images_charts_and_other_objects', self._location, measure='elements')
            else:
                continue
            properties = shape.find(f'*/{_P}cNvPr')
            if properties is not None and (target := text.target(properties)):
                yield 'link', ['Link: ', ('link', target, target)]


def _rows(table, text: SlideText) -> list[list[Cell]]:
    """A table's authored cells: those a merged cell covers are marked, and hold nothing shown."""
    return [[Cell(text.pieces(cell.find(A + 'txBody')), positive(cell.get('rowSpan')), positive(cell.get('gridSpan')))
             for cell in row.iterchildren(A + 'tc') if not (is_on(cell.get('hMerge')) or is_on(cell.get('vMerge')))]
            for row in table.iterchildren(A + 'tr')]


def _shows_words(kind: str, value: list) -> bool:
    return any(has_words(cell.pieces) for row in value for cell in row) if kind == 'table' else has_words(value)
