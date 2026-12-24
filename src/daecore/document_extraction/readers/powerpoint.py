"""A PowerPoint file's slides as native units: each under a generated heading, its speaker notes last.

Text follows the stored order of the shapes, and table cells keep their spans.
"""
from __future__ import annotations

import io
from collections.abc import Iterator

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from daecore.document_extraction.limits import PPTX_SLIDES, ExtractionLimit
from daecore.document_extraction.readers.office_package import check_package
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Cell, Piece, has_words

_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
_M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
_P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_JUMP = 'ppaction://hlinkshowjump?jump='


def read(data: bytes) -> NativeBuilder:
    omissions = check_package(data, '.pptx')
    slides = Presentation(io.BytesIO(data)).slides
    if len(slides) > PPTX_SLIDES:
        raise ExtractionLimit(f'PowerPoint slide limit exceeded ({PPTX_SLIDES:,} slides)')
    builder = NativeBuilder('pptx')
    for reason in sorted(omissions):
        builder.omit(reason)
    reader = _SlideReader(builder, slides)
    for number, slide in enumerate(slides, 1):
        reader.read(number, slide)
    return builder


class _SlideReader:
    def __init__(self, builder: NativeBuilder, slides):
        self._builder = builder
        self._count = len(slides)
        # Each slide's number by its part's name, for the links between slides.
        self._numbers = {str(slide.part.partname): number for number, slide in enumerate(slides, 1)}
        self._number = 0
        self._location: dict = {}

    def read(self, number: int, slide) -> None:
        self._number = number
        self._location = {'slide': number}
        content = list(self._shapes(slide.shapes))
        notes = self._notes(slide)
        if notes is None and not any(_shows_words(kind, value) for kind, value in content):
            self._builder.omit('slides_without_text', self._location, extent=1, measure='slides')
            return
        self._builder.heading(f'Slide {number}', 1, self._location, role='slide')
        for kind, value in content:
            if kind == 'table':
                self._builder.table(value, self._location)
            else:
                self._builder.block('paragraph', value, self._location, role='links' if kind == 'link' else None)
        if notes is not None:
            self._builder.block('paragraph', ['Speaker notes:'], self._location, role='label')
            self._builder.block('note', notes, self._location)

    def _notes(self, slide) -> list[Piece] | None:
        frame = slide.notes_slide.notes_text_frame if slide.has_notes_slide else None
        return self._text(frame) if frame is not None and frame.text.strip() else None

    def _shapes(self, group) -> Iterator[tuple[str, list]]:
        """What each shape holds, a group's shapes in its place: a block of text, a table, or a link it carries."""
        for shape in group:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from self._shapes(shape.shapes)
            elif shape.has_text_frame:
                yield 'block', self._text(shape.text_frame)
            elif shape.has_table:
                yield 'table', self._table(shape.table)
            else:
                self._builder.omit('PowerPoint_images_charts_and_other_objects', self._location, measure='elements')
            yield from self._shape_link(shape)

    def _shape_link(self, shape) -> Iterator[tuple[str, list]]:
        properties = next(shape.element.iter(_P + 'cNvPr'), None)
        if properties is None:
            return
        target = self._target(shape.part, properties.find(_A + 'hlinkClick'))
        if target:
            yield 'link', ['Link: ', ('link', target, target)]
        self._note_hover(properties)

    def _table(self, table) -> list[list[Cell]]:
        return [[Cell(self._text(cell.text_frame), cell.span_height if cell.is_merge_origin else 1,
                      cell.span_width if cell.is_merge_origin else 1)
                 for cell in row.cells if not cell.is_spanned]
                for row in table.rows]

    def _text(self, frame) -> list[Piece]:
        pieces: list[Piece] = []
        for index, paragraph in enumerate(frame.paragraphs):
            if index:
                pieces.append('\n')
            runs = iter(paragraph.runs)
            for child in paragraph._p:
                if child.tag == _A + 'r':
                    pieces.append(self._run(frame.part, child, next(runs).text))
                else:
                    pieces.extend(self._beside_runs(child))
        return pieces

    def _run(self, part, run, text: str) -> Piece:
        properties = run.find(_A + 'rPr')
        if properties is None:
            return text
        target = self._target(part, properties.find(_A + 'hlinkClick'))
        self._note_hover(properties)
        return ('link', text, target) if target else text

    def _beside_runs(self, element) -> list[Piece]:
        """A paragraph's child other than a run: a line break, a field's text, or an equation left out."""
        if element.tag == _A + 'br':
            return ['\n']
        if element.tag == _A + 'fld':
            return [node.text or '' for node in element.iter(_A + 't')]
        if any(node.tag in {_M + 'oMath', _M + 'oMathPara'} for node in element.iter()):
            self._builder.omit('PowerPoint_equations', self._location, measure='elements')
        return []

    def _note_hover(self, properties) -> None:
        if properties.find(_A + 'hlinkHover') is not None:
            self._builder.omit('PowerPoint_hover_actions', self._location, measure='links')

    def _target(self, part, click) -> str:
        """The address or slide a click opens; empty for none, and for an action no link can show."""
        if click is None:
            return ''
        action = click.get('action', '')
        relation = part.rels.get(click.get(_R + 'id'))
        if relation is not None and relation.is_external and not action:
            return relation.target_ref
        number = self._jump_number(action) or self._related_number(relation, action)
        if number is None:
            self._builder.omit('PowerPoint_unsupported_link_actions', self._location, measure='links')
            return ''
        return f'#slide-{number}'

    def _related_number(self, relation, action: str) -> int | None:
        if relation is None or relation.is_external or action not in {'', 'ppaction://hlinksldjump'}:
            return None
        return self._numbers.get(str(relation.target_part.partname))

    def _jump_number(self, action: str) -> int | None:
        """The slide an action such as ``nextslide`` names, when the deck has it."""
        number = {'firstslide': 1, 'lastslide': self._count, 'nextslide': self._number + 1,
                  'previousslide': self._number - 1}.get(action.removeprefix(_JUMP)) if action.startswith(_JUMP) else None
        return number if number is not None and 1 <= number <= self._count else None


def _shows_words(kind: str, value: list) -> bool:
    return any(has_words(cell.pieces) for row in value for cell in row) if kind == 'table' else has_words(value)
