"""Read one captured Markdown document into source-located blocks, before passage packing."""
from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from markdown_it.token import Token

from daecore.documents._markdown import front_matter, front_matter_scalars, table_cell_ranges
from daecore.documents.model import (
    DocumentUnit,
    ReaderAnchor,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    Section,
    SourceLocation,
    TableCell,
)
from daecore.documents.outline import DocumentOutline, parse_markdown_outline
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.text import TextPositions
from daecore.time_utils import leading_instant


def _sections(outline: DocumentOutline, positions: TextPositions) -> tuple[Section, ...]:
    char = positions.byte_to_char
    return tuple(Section(TextRange('document', char(h.start), char(h.heading_end)), h.title, h.level,
                         h.parent - 1 if h.parent else None, char(h.own_end), char(h.subtree_end))
                 for h in outline.headings)


def _anchors(outline: DocumentOutline, positions: TextPositions) -> tuple[ReaderAnchor, ...]:
    # Stored structural slugs live on entries. Loose and explicit destinations live on anchors.
    char = positions.byte_to_char
    anchors = [ReaderAnchor(h.slug, char(h.start), h.ordinal - 1) for h in outline.headings if h.slug]
    anchors.extend(ReaderAnchor(a.name, char(a.offset), a.entry - 1 if a.entry else None, a.kind)
                   for a in outline.anchors)
    return tuple(sorted(anchors, key=lambda a: (a.offset, a.kind, a.name)))


def _table_cells(tokens: Iterator[Token], positions: TextPositions) -> tuple[TableCell, ...]:
    cells = []
    row = 0
    for token in tokens:
        if token.type == 'table_close':
            break
        if token.type != 'tr_open':
            continue
        start = token.meta['row_start']
        end = positions.line_char(token.map[1])
        line = positions.text[start:end].removesuffix('\n')
        for column, (lo, hi) in enumerate(table_cell_ranges(line, start)):
            spelling = positions.text[lo:hi]
            lo += len(spelling) - len(spelling.lstrip())
            hi = max(lo, hi - (len(spelling) - len(spelling.rstrip())))
            cells.append(TableCell(TextRange('document', lo, hi), row, column))
        row += 1
    return tuple(cells)


def _units(tokens: Sequence[Token], positions: TextPositions, sections: tuple[Section, ...], front):
    units = []
    notes = []
    if front and front.group(2).strip():
        end = front.end()
        lines = positions.text.count('\n', 0, end) + int(positions.text[end - 1] != '\n')
        units.append(DocumentUnit('front matter', TextRange('document', 0, end), SourceLocation((0, lines))))

    by_start = {section.span.start: section for section in sections}
    items = []
    previous_item = None
    stream = iter(tokens)
    for token in stream:
        if token.type == 'list_item_open':
            items.append(token)
            continue
        if token.type == 'list_item_close':
            items.pop()
            continue
        if token.type not in ('paragraph_open', 'heading_open', 'html_block', 'definition',
                              'fence', 'code_block', 'table_open', 'unparsed_block'):
            continue

        first, last = token.map
        start, end = positions.line_char(first), positions.line_char(last)
        span = TextRange('document', start, end)
        if token.type == 'unparsed_block':
            notes.append(ReaderNote('recovered', 'Markdown nesting limit reached', SourceLocation((first, last)),
                                    last - first, 'lines', span))
        level, cells, item = None, (), None
        if token.type == 'table_open':
            kind, cells = 'table', _table_cells(stream, positions)
        elif token.type in ('fence', 'code_block'):
            kind = 'code'
        elif token.type == 'heading_open' and start in by_start:
            kind, level = 'heading', by_start[start].level
        elif items:
            kind, item = 'list item', items[-1]
            if item is previous_item:
                # Several paragraphs can belong to one loose item. A nested item or code block breaks the run.
                previous = units.pop()
                span = TextRange('document', previous.span.start, end)
                first = previous.location.lines[0]
        else:
            kind = 'paragraph'
        units.append(DocumentUnit(kind, span, SourceLocation((first, last)), level=level, cells=cells))
        previous_item = item
    return tuple(units), tuple(notes)


def _metadata(front, options, stem, sections):
    fields = {}
    if front:
        for key, value in front_matter_scalars(front.group(2), front.group(1), text_only=False) or ():
            if value and value.strip() and '\n' not in value and '\r' not in value:
                fields.setdefault(key, value.strip())

    def field(option, default=None):
        key = options.get(option, default)
        return fields.get(key) if isinstance(key, str) else None

    title = field('title_field', 'title')
    if not title and options.get('doc_title_from_first_h1', True):
        title = next((s.title for s in sections if s.level == 1 and s.title), None)
    if not title and options.get('title_from_filename', True):
        title = stem
    description = field('lead_field')
    lead = f'{title} — {description}' if title and description and title != description else title or description

    stated = field('date_field', 'date')
    date_prefix = r'\d{4}-\d{2}-\d{2}'
    day = None
    if stated and re.match(date_prefix, stated):
        day = (leading_instant(stated) or stated)[:10]
    elif options.get('date_from_filename', True) and re.match(date_prefix, stem):
        day = stem[:10]
    return title, lead, day


def read_markdown(raw: bytes, filename: str | Path, options: Mapping[str, object] | None = None) -> ReaderResult:
    """Read captured bytes. The filename supplies metadata fallbacks and is never opened."""
    document = DocumentText.from_bytes(raw)
    positions = document.positions
    outline, tokens = parse_markdown_outline(positions)
    sections = _sections(outline, positions)
    front = front_matter(document.text)
    units, notes = _units(tokens, positions, sections, front)
    title, lead, day = _metadata(front, options or {}, Path(filename).stem, sections)
    char = positions.byte_to_char
    links = tuple(ReaderLink(TextRange('document', char(link.start), char(link.end)), link.form, link.kind,
                             link.target_kind, link.target, link.fragment, link.section) for link in outline.links)
    return ReaderResult(document, 'markdown', units, sections, links, notes,
                        disposition='parsed' if units else 'empty', title=title, lead=lead, date=day,
                        anchors=_anchors(outline, positions))
