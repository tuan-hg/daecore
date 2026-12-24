"""A Word file's current text as native units.

Headings come from their paragraph styles, and a header or footer reads after the body under a generated heading.
Table cells keep their spans; text hidden by Word's own setting is left out with a note.
"""
from __future__ import annotations

import io
import re

from docx import Document
from docx.text.paragraph import Paragraph

from daecore.document_extraction.readers.office_package import check_package, checked_xml
from daecore.document_extraction.readers.word_styles import WordStyles
from daecore.document_extraction.readers.word_tables import table_rows
from daecore.document_extraction.readers.word_text import WordText
from daecore.document_extraction.readers.word_xml import W, final_children
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.form import PART_CHARS
from daecore.documents.native.pieces import has_words


def read(data: bytes) -> NativeBuilder:
    omissions = check_package(data, '.docx')
    document = Document(io.BytesIO(data))
    builder = NativeBuilder('docx')
    for reason in sorted(omissions):
        builder.omit(reason)
    others = _other_parts(document.part)
    _note_footnotes(builder, others)
    styles = WordStyles(document.styles.element)
    _PartReader(document, builder, document.part, styles, None).read(document.element.body)
    counts: dict[str, int] = {}
    for kind, part in others:
        if kind in {'header', 'footer'}:
            counts[kind] = counts.get(kind, 0) + 1
            label = kind.title() if counts[kind] == 1 else f'{kind.title()} {counts[kind]}'
            _PartReader(document, builder, part, styles, label).read(part.element)
    return builder


def _other_parts(main) -> list[tuple[str, object]]:
    """The headers, footers and notes parts the document names, each once."""
    seen = {str(main.partname)}
    parts = []
    for relation in main.rels.values():
        kind = relation.reltype.rsplit('/', 1)[-1]
        if relation.is_external or kind not in {'header', 'footer', 'footnotes', 'endnotes'}:
            continue
        part = relation.target_part
        if str(part.partname) not in seen:
            seen.add(str(part.partname))
            parts.append((kind, part))
    return parts


def _note_footnotes(builder: NativeBuilder, parts) -> None:
    for kind, part in parts:
        if kind in {'footnotes', 'endnotes'} and (written := _written_notes(part, kind)):
            builder.omit('Word_footnotes_and_endnotes', extent=written, measure='elements')


def _written_notes(part, kind: str) -> int:
    """How many notes a footnotes or endnotes part holds that someone wrote. Word saves its separator lines in such
    a part, typed, even when the document has no note; a written note has no type, or the type ``normal``.

    The package check reads only parts named ``.xml``, so this part is parsed here with the same limits."""
    root = checked_xml(part.blob)
    tag = W + kind.removesuffix('s')
    return sum(1 for note in root if note.tag == tag and note.get(W + 'type', 'normal') == 'normal')


def _shown_part(partname: str) -> str:
    """A part's name as its places show it: its path in the package, any control character percent-encoded as its
    UTF-8 bytes, and a longer name cut to the parent's bound with a ``~`` that keeps a ``..`` step from forming."""
    name = re.sub(r'[\x00-\x1f\x7f-\x9f]',
                  lambda match: ''.join(f'%{byte:02X}' for byte in match.group().encode()), partname.lstrip('/'))
    return name if len(name) <= PART_CHARS else name[:PART_CHARS - 1] + '~'


class _PartReader:
    """Reads the blocks of the body, or of one header or footer, which opens with a generated heading once it
    shows words."""

    def __init__(self, document, builder: NativeBuilder, part, styles: WordStyles, label: str | None):
        self._document = document
        self._builder = builder
        self._name = _shown_part(str(part.partname))
        self._text = WordText(builder, part, styles)
        self._pending_label = label

    def read(self, root) -> None:
        ordinal = 0
        for block in final_children(root):
            read = {W + 'p': self._read_paragraph, W + 'tbl': self._read_table}.get(block.tag)
            if read is not None:
                ordinal += 1
                self._text.location = {'part': self._name, 'block': ordinal}
                read(block)
            elif block.tag == W + 'bookmarkStart':
                self._builder.anchor(block.get(W + 'name', ''))
            elif block.tag == W + 'altChunk':
                self._builder.omit('Word_embedded_content', {'part': self._name}, measure='elements')

    def _show_label(self, has_text: bool) -> None:
        if self._pending_label is not None and has_text:
            self._builder.heading(self._pending_label, 1, {'part': self._name, 'block': 1}, role='part')
            self._pending_label = None

    def _read_table(self, table) -> None:
        rows = table_rows(table, self._text.pieces)
        self._show_label(any(has_words(cell.pieces) for row in rows for cell in row))
        self._builder.table(rows, self._text.location)

    def _read_paragraph(self, block) -> None:
        pieces = self._text.pieces(block)
        self._show_label(has_words(pieces))
        location = self._text.location
        style = Paragraph(block, self._document).style
        name = style.name if style is not None else ''
        level = _heading_level(name)
        if level is not None and self._builder.heading(pieces, level, location):
            return
        if block.find(f'{W}pPr/{W}numPr') is None and not name.startswith('List'):
            self._builder.block('paragraph', pieces, location)
        elif self._builder.block('list item', pieces, location):
            self._builder.omit('Word_automatic_list_numbering', measure='elements')


def _heading_level(style: str) -> int | None:
    heading = re.fullmatch(r'Heading ([1-9])', style, re.I)
    if heading:
        return int(heading[1])
    return 1 if style == 'Title' else None
