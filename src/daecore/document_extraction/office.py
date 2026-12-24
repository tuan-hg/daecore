"""Bounded Office containers and the current text of Word and PowerPoint files, as native units.

Word headings come from their paragraph styles, and a header or footer reads after the body under a generated
heading. A PowerPoint slide reads under a generated heading, its speaker notes last. Table cells keep their spans;
text hidden by Word's own setting is left out with a note.
"""
from __future__ import annotations

import io
import posixpath
import re
import zipfile

from daecore.document_extraction.limits import (
    NESTING,
    PACKAGE_PARTS,
    PPTX_SLIDES,
    XML_BYTES,
    ZIP_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.document_extraction.providers import check_tree
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.form import PART_CHARS
from daecore.documents.native.pieces import Cell

_W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
_M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
_CONTENT_TYPES = {
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
}


def _checked_xml(content: bytes):
    """One package part's XML, parsed within the part limits: no DTD, no entities, no Strict Open XML."""
    from lxml import etree

    if len(content) > XML_BYTES:
        raise ExtractionLimit(f'Office XML expanded size limit exceeded ({XML_BYTES >> 20} MiB)')
    try:
        tree = etree.fromstring(content, etree.XMLParser(
            resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False,
        ))
    except etree.XMLSyntaxError as exc:
        if any('Excessive depth' in error.message or 'Resource limit exceeded' in error.message
               for error in exc.error_log):
            raise ExtractionLimit('Office XML parser resource limit exceeded') from exc
        raise
    if tree.getroottree().docinfo.doctype:
        raise ExtractionRefused('Office_DTD_or_entities', 'malformed')
    check_tree(tree)
    if isinstance(tree.tag, str) and tree.tag.startswith('{http://purl.oclc.org/ooxml/'):
        raise ExtractionRefused('strict_OpenXML')
    return tree


def check_package(data: bytes, suffix: str) -> set[str]:
    """Check the container before the Office library loads any of its parts."""
    if data.startswith(bytes.fromhex('d0cf11e0a1b11ae1')):
        raise ExtractionRefused('encrypted_or_legacy_Office')
    if not data.startswith(b'PK\x03\x04') or suffix not in _CONTENT_TYPES:
        raise ExtractionRefused('format_mismatch', 'malformed')
    omissions: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        members = package.infolist()
        if len(members) > PACKAGE_PARTS or sum(item.file_size for item in members) > ZIP_BYTES:
            raise ExtractionLimit(f'Office expanded size or part count limit exceeded '
                                  f'({ZIP_BYTES >> 20} MiB, {PACKAGE_PARTS:,} parts)')
        names: set[str] = set()
        relationships: dict[str, list[str]] = {}
        types: set[str] = set()
        relationship_count = 0
        for item in members:
            name = item.filename
            if (name.startswith('/') or '\\' in name or '\x00' in name
                    or '..' in name.split('/') or name in names):
                raise ExtractionRefused('unsafe_Office_part_path', 'malformed')
            names.add(name)
            if item.flag_bits & 1:
                raise ExtractionRefused('password_protected')
            if name.lower().endswith('vbaproject.bin'):
                raise ExtractionRefused('macro_enabled_Office')
            if not name.endswith(('.xml', '.rels')):
                if '/embeddings/' in name or '/media/' in name:
                    omissions.add('Office_images_and_embedded_objects')
                continue
            if item.file_size > XML_BYTES:
                raise ExtractionLimit(f'Office XML part size limit exceeded ({XML_BYTES >> 20} MiB)')
            with package.open(item) as source:
                tree = _checked_xml(source.read(XML_BYTES + 1))
            if name == '[Content_Types].xml':
                types.update(element.get('ContentType', '') for element in tree)
            if name.endswith('.rels'):
                base = posixpath.dirname(name).removesuffix('/_rels')
                if name == '_rels/.rels':
                    base = ''
                    owner = ''
                else:
                    owner = posixpath.join(base, posixpath.basename(name).removesuffix('.rels'))
                targets = relationships.setdefault(owner, [])
                for relation in tree:
                    relationship_count += 1
                    if relationship_count > PACKAGE_PARTS:
                        raise ExtractionLimit(f'Office relationship limit exceeded ({PACKAGE_PARTS:,} relationships)')
                    if relation.get('TargetMode') == 'External':
                        if not relation.get('Type', '').endswith('/hyperlink'):
                            omissions.add('Office_external_resources')
                        continue
                    target = relation.get('Target', '')
                    if '\\' in target or '\x00' in target or ':' in target:
                        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
                    resolved = posixpath.normpath(posixpath.join(base, target.lstrip('/'))
                                                 if not target.startswith('/') else target.lstrip('/'))
                    if resolved == '..' or resolved.startswith('../'):
                        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
                    targets.append(resolved)
        if _CONTENT_TYPES[suffix] not in types:
            raise ExtractionRefused('unsupported_Office_variant')
        # Package parts may be shared. Cycles are valid in some Office graphs
        # (slide/notes backreferences); visit each part once and bound depth.
        visited: set[str] = set()
        pending = [('', 0)]
        while pending:
            owner, depth = pending.pop()
            if depth > NESTING:
                raise ExtractionLimit(f'Office relationship depth limit exceeded ({NESTING} levels)')
            if owner in visited:
                continue
            visited.add(owner)
            for target in relationships.get(owner, ()):
                if target not in names:
                    raise ExtractionRefused('missing_Office_part', 'malformed')
                pending.append((target, depth + 1))
    return omissions


def _final_children(element):
    for child in element:
        if child.tag in {_W + 'del', _W + 'moveFrom'}:
            continue
        if child.tag in {_W + 'ins', _W + 'moveTo', _W + 'sdt', _W + 'sdtContent', _W + 'customXml'}:
            yield from _final_children(child)
        else:
            yield child


def _on(value: str | None) -> bool:
    return value is not None and value.lower() not in {'0', 'false', 'off'}


class _Styles:
    """Whether Word hides a run's text with its ``vanish`` setting: as the run's own properties set it, else its
    character style, else its paragraph's style, each through the styles it is based on, else the document's
    defaults. The first that says decides; Word's switching of a setting both styles give is not followed."""

    def __init__(self, document):
        styles = list(document.styles.element.iter(_W + 'style'))
        self._styles = {style.get(_W + 'styleId'): style for style in styles}
        # A paragraph that names no style takes the document's default paragraph style.
        self.paragraph = next((style.get(_W + 'styleId') for style in styles
                               if style.get(_W + 'type') == 'paragraph' and _on(style.get(_W + 'default'))), None)
        default = document.styles.element.find(f'{_W}docDefaults/{_W}rPrDefault/{_W}rPr/{_W}vanish')
        self._default = default is not None and _on(default.get(_W + 'val', 'true'))

    def _says(self, style_id: str | None) -> bool | None:
        seen = set()
        while style_id and style_id not in seen:
            seen.add(style_id)
            style = self._styles.get(style_id)
            if style is None:
                return None
            vanish = style.find(f'{_W}rPr/{_W}vanish')
            if vanish is not None:
                return _on(vanish.get(_W + 'val', 'true'))
            based = style.find(_W + 'basedOn')
            style_id = None if based is None else based.get(_W + 'val')
        return None

    def hidden(self, run, paragraph_style: str | None) -> bool:
        vanish = run.find(f'{_W}rPr/{_W}vanish')
        if vanish is not None:
            return _on(vanish.get(_W + 'val', 'true'))
        character = run.find(f'{_W}rPr/{_W}rStyle')
        for says in (self._says(None if character is None else character.get(_W + 'val')),
                     self._says(paragraph_style)):
            if says is not None:
                return says
        return self._default


class _Word:
    """The current text of one Word part as pieces: text, written links and bookmarks."""

    def __init__(self, builder: NativeBuilder, part, styles: _Styles):
        self.builder = builder
        self.part = part
        self.styles = styles
        self.paragraph_style: str | None = None
        self.location: dict = {}

    def pieces(self, element) -> list:
        tag = element.tag
        if tag == _W + 'bookmarkStart':
            return [('anchor', element.get(_W + 'name', ''))]
        if tag in {_W + 'instrText', _W + 'fldSimple'}:
            instruction = element.text if tag == _W + 'instrText' else element.get(_W + 'instr')
            if instruction and re.search(r'\bHYPERLINK\b', instruction, re.I):
                self.builder.omit('Word_field_hyperlinks', self.location, measure='links')
        if tag in {_W + name for name in ('del', 'moveFrom', 'instrText', 'commentReference',
                                          'pPr', 'rPr', 'tblPr', 'tcPr', 'trPr', 'sdtPr')}:
            return []
        if tag in {_W + 'drawing', _W + 'pict', _W + 'object'}:
            self.builder.omit('Word_drawings_textboxes_and_objects', self.location, measure='elements')
            return []
        if tag in {_M + 'oMath', _M + 'oMathPara'}:
            self.builder.omit('Word_equations', self.location, measure='elements')
            return []
        if tag == _W + 't':
            return [element.text or '']
        if tag == _W + 'tab':
            return ['\t']
        if tag in {_W + 'br', _W + 'cr'}:
            return ['\n']
        if tag == _W + 'p':
            # A paragraph's style can hide its runs.
            outer = self.paragraph_style
            style = element.find(f'{_W}pPr/{_W}pStyle')
            self.paragraph_style = self.styles.paragraph if style is None else style.get(_W + 'val')
            try:
                return [piece for child in _final_children(element) for piece in self.pieces(child)]
            finally:
                self.paragraph_style = outer
        if tag == _W + 'r' and self.styles.hidden(element, self.paragraph_style):
            hidden = sum(len(node.text or '') for node in element.iter(_W + 't'))
            if hidden:
                self.builder.omit('Word_hidden_text', self.location, extent=hidden, measure='characters')
            return []
        pieces = [piece for child in _final_children(element) for piece in self.pieces(child)]
        if tag == _W + 'hyperlink':
            target = None
            relation = self.part.rels.get(element.get(_R + 'id'))
            if relation is not None and relation.is_external:
                target = relation.target_ref
                if element.get(_W + 'anchor'):
                    target += '#' + element.get(_W + 'anchor')
            elif element.get(_W + 'anchor'):
                target = '#' + element.get(_W + 'anchor')
            if target:
                words = ''.join(piece for piece in pieces if isinstance(piece, str))
                return [*(piece for piece in pieces if not isinstance(piece, str)), ('link', words, target)]
        return pieces

    def table(self, table) -> list[list[Cell]]:
        """Rows of authored cells. A cell that continues a vertical merge is covered by the cell that starts it."""
        rows = []
        for row in _final_children(table):
            if row.tag != _W + 'tr' or row.find(_W + 'trPr/' + _W + 'del') is not None:
                continue
            # A row can leave out its first grid columns; its cells start after them.
            skipped = row.find(f'{_W}trPr/{_W}gridBefore')
            column = 0 if skipped is None else _positive(skipped.get(_W + 'val'))
            cells: list = [(0, column, 'before', [])] if column else []
            for cell in _final_children(row):
                if cell.tag != _W + 'tc' or cell.find(_W + 'tcPr/' + _W + 'cellDel') is not None:
                    continue
                span = cell.find(_W + 'tcPr/' + _W + 'gridSpan')
                width = _positive(span.get(_W + 'val') if span is not None else None)
                merge = cell.find(_W + 'tcPr/' + _W + 'vMerge')
                state = None if merge is None else merge.get(_W + 'val', 'continue')
                cells.append((column, width, state, self.cell(cell)))
                column += width
            rows.append(cells)
        authored = []
        for r, cells in enumerate(rows):
            kept = []
            for column, width, state, pieces in cells:
                if state == 'continue':
                    continue
                if state == 'before':
                    kept.append(Cell([], 1, width))
                    continue
                height = 1
                if state == 'restart':
                    while r + height < len(rows) and any(
                            c == column and s == 'continue' for c, _w, s, _p in rows[r + height]):
                        height += 1
                kept.append(Cell(pieces, height, width))
            authored.append(kept)
        return authored

    def cell(self, cell) -> list:
        """A cell's paragraphs, and the cells of a table inside it, apart by `` / ``; an empty one adds nothing."""
        parts: list[list] = []
        for child in _final_children(cell):
            if child.tag == _W + 'tbl':
                parts.extend(inner.pieces for row in self.table(child) for inner in row)
            elif child.tag == _W + 'p':
                parts.append(self.pieces(child))
        pieces: list = []
        for part in parts:
            if not _has_words(part):
                pieces.extend(piece for piece in part if not isinstance(piece, str) and piece[0] == 'anchor')
                continue
            if any(isinstance(piece, str) or piece[0] == 'link' for piece in pieces):
                pieces.append(' / ')
            pieces.extend(part)
        return pieces


def _positive(value) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def docx(data: bytes, omissions: set[str]) -> NativeBuilder:
    from docx import Document

    document = Document(io.BytesIO(data))
    builder = NativeBuilder('docx')
    for reason in sorted(omissions):
        builder.omit(reason)
    parts = [(document.part, document.element.body, None)]
    seen = {str(document.part.partname)}
    for relation in document.part.rels.values():
        kind = relation.reltype.rsplit('/', 1)[-1]
        if not relation.is_external and kind in {'header', 'footer'}:
            part = relation.target_part
            if str(part.partname) not in seen:
                seen.add(str(part.partname))
                parts.append((part, part.element, kind.title()))
        elif not relation.is_external and kind in {'footnotes', 'endnotes'}:
            part = relation.target_part
            if str(part.partname) not in seen:
                seen.add(str(part.partname))
                if written := _written_notes(part, kind):
                    builder.omit('Word_footnotes_and_endnotes', extent=written, measure='elements')
    labels: dict[str, int] = {}
    styles = _Styles(document)
    for part, root, label in parts:
        if label is not None:
            labels[label] = labels.get(label, 0) + 1
            label = label if labels[label] == 1 else f'{label} {labels[label]}'
        _word_part(document, builder, part, root, label, styles)
    return builder


def _written_notes(part, kind: str) -> int:
    """How many notes a footnotes or endnotes part holds that someone wrote. Word saves its separator lines in such
    a part, typed, even when the document has no note; a written note has no type, or the type ``normal``.

    The package check reads only parts named ``.xml``, so this part is parsed here with the same limits."""
    root = _checked_xml(part.blob)
    tag = _W + kind.removesuffix('s')
    return sum(1 for note in root if note.tag == tag and note.get(_W + 'type', 'normal') == 'normal')


def _shown_part(partname: str) -> str:
    """A part's name as its places show it: its path in the package, any control character percent-encoded as its
    UTF-8 bytes, and a longer name cut to the parent's bound with a ``~`` that keeps a ``..`` step from forming."""
    name = re.sub(r'[\x00-\x1f\x7f-\x9f]',
                  lambda match: ''.join(f'%{byte:02X}' for byte in match.group().encode()), partname.lstrip('/'))
    return name if len(name) <= PART_CHARS else name[:PART_CHARS - 1] + '~'


def _word_part(document, builder: NativeBuilder, part, root, label: str | None, styles: _Styles) -> None:
    from docx.text.paragraph import Paragraph

    name = _shown_part(str(part.partname))
    word = _Word(builder, part, styles)
    pending = label

    def shown(words: bool) -> None:
        # A header or footer reads after the body, under a generated heading naming the part, once the part
        # shows words.
        nonlocal pending
        if pending is not None and words:
            builder.heading(pending, 1, {'part': name, 'block': 1}, role='part')
            pending = None

    ordinal = 0
    for block in _final_children(root):
        if block.tag == _W + 'bookmarkStart':
            builder.anchor(block.get(_W + 'name', ''))
            continue
        if block.tag not in {_W + 'p', _W + 'tbl'}:
            if block.tag == _W + 'altChunk':
                builder.omit('Word_embedded_content', {'part': name}, measure='elements')
            continue
        ordinal += 1
        word.location = {'part': name, 'block': ordinal}
        if block.tag == _W + 'tbl':
            rows = word.table(block)
            shown(any(_has_words(cell.pieces) for row in rows for cell in row))
            builder.table(rows, word.location)
            continue
        pieces = word.pieces(block)
        shown(_has_words(pieces))
        paragraph = Paragraph(block, document)
        style = paragraph.style.name if paragraph.style is not None else ''
        heading = re.fullmatch(r'Heading ([1-9])', style, re.I)
        if heading or style == 'Title':
            if builder.heading(pieces, int(heading[1]) if heading else 1, word.location):
                continue
        if block.find(_W + 'pPr/' + _W + 'numPr') is not None or style.startswith('List'):
            if builder.block('list item', pieces, word.location):
                builder.omit('Word_automatic_list_numbering', measure='elements')
            continue
        builder.block('paragraph', pieces, word.location)


def pptx(data: bytes, omissions: set[str]) -> NativeBuilder:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    presentation = Presentation(io.BytesIO(data))
    if len(presentation.slides) > PPTX_SLIDES:
        raise ExtractionLimit(f'PowerPoint slide limit exceeded ({PPTX_SLIDES:,} slides)')
    builder = NativeBuilder('pptx')
    for reason in sorted(omissions):
        builder.omit(reason)
    slide_numbers = {str(slide.part.partname): number for number, slide in enumerate(presentation.slides, 1)}
    ordinal = 0
    location: dict = {}

    def link_target(part, element):
        if element is None:
            return ''
        action = element.get('action', '')
        relation = part.rels.get(element.get(_R + 'id'))
        if relation is not None and action in {'', 'ppaction://hlinksldjump'}:
            if relation.is_external and not action:
                return relation.target_ref
            if not relation.is_external:
                number = slide_numbers.get(str(relation.target_part.partname))
                if number is not None:
                    return f'#slide-{number}'
        if action.startswith('ppaction://hlinkshowjump?jump='):
            number = {'firstslide': 1, 'lastslide': len(presentation.slides),
                      'nextslide': ordinal + 1, 'previousslide': ordinal - 1}.get(action.split('=', 1)[1])
            if number is not None and 1 <= number <= len(presentation.slides):
                return f'#slide-{number}'
        builder.omit('PowerPoint_unsupported_link_actions', location, measure='links')
        return ''

    def text_frame(frame) -> list:
        pieces: list = []
        for index, paragraph in enumerate(frame.paragraphs):
            if index:
                pieces.append('\n')
            runs = iter(paragraph.runs)
            for child in paragraph._p:
                if child.tag == _A + 'r':
                    run = next(runs)
                    target = link_target(frame.part, child.find(_A + 'rPr/' + _A + 'hlinkClick'))
                    pieces.append(('link', run.text, target) if target else run.text)
                    if child.find(_A + 'rPr/' + _A + 'hlinkHover') is not None:
                        builder.omit('PowerPoint_hover_actions', location, measure='links')
                elif child.tag == _A + 'br':
                    pieces.append('\n')
                elif child.tag == _A + 'fld':
                    pieces.extend(node.text or '' for node in child.iter(_A + 't'))
                elif any(node.tag in {_M + 'oMath', _M + 'oMathPara'} for node in child.iter()):
                    builder.omit('PowerPoint_equations', location, measure='elements')
        return pieces

    def table_rows(table) -> list[list[Cell]]:
        rows = []
        for row in table.rows:
            rows.append([Cell(text_frame(cell.text_frame), cell.span_height if cell.is_merge_origin else 1,
                              cell.span_width if cell.is_merge_origin else 1)
                         for cell in row.cells if not cell.is_spanned])
        return rows

    def shapes(group, written: list) -> None:
        for shape in group:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                shapes(shape.shapes, written)
            elif shape.has_text_frame:
                written.append(('block', text_frame(shape.text_frame)))
            elif shape.has_table:
                written.append(('table', table_rows(shape.table)))
            else:
                builder.omit('PowerPoint_images_charts_and_other_objects', location, measure='elements')
            properties = next(shape.element.iter('{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr'),
                              None)
            if properties is not None:
                target = link_target(shape.part, properties.find(_A + 'hlinkClick'))
                if target:
                    written.append(('link', ['Link: ', ('link', target, target)]))
                if properties.find(_A + 'hlinkHover') is not None:
                    builder.omit('PowerPoint_hover_actions', location, measure='links')

    for ordinal, slide in enumerate(presentation.slides, 1):
        location = {'slide': ordinal}
        written: list = []
        shapes(slide.shapes, written)
        notes = None
        if slide.has_notes_slide:
            frame = slide.notes_slide.notes_text_frame
            if frame is not None and frame.text.strip():
                notes = text_frame(frame)
        has_text = notes is not None or any(
            _has_words(value) if kind != 'table' else any(_has_words(c.pieces) for row in value for c in row)
            for kind, value in written)
        if not has_text:
            builder.omit('slides_without_text', location, extent=1, measure='slides')
            continue
        builder.heading(f'Slide {ordinal}', 1, location, role='slide')
        for kind, value in written:
            if kind == 'table':
                builder.table(value, location)
            else:
                builder.block('paragraph', value, location, role='links' if kind == 'link' else None)
        if notes is not None:
            builder.block('paragraph', ['Speaker notes:'], location, role='label')
            builder.block('note', notes, location)
    return builder


def _has_words(pieces) -> bool:
    return any((piece if isinstance(piece, str) else piece[1] if piece[0] == 'link' else '').strip()
               for piece in pieces)


def office(data: bytes, suffix: str) -> NativeBuilder:
    omissions = check_package(data, suffix)
    return docx(data, omissions) if suffix == '.docx' else pptx(data, omissions)
