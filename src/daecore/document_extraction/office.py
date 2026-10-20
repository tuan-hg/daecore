"""Bounded Office containers and current Word/PowerPoint text."""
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
from daecore.document_extraction.providers import Projection, anchor, check_tree, link, literal

_W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
_M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
_CONTENT_TYPES = {
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
}


def check_package(data: bytes, suffix: str) -> set[str]:
    """Check the container before the Office library loads any of its parts."""
    from lxml import etree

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
                content = source.read(XML_BYTES + 1)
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


def _word_text(element, part, omissions: set[str]) -> str:
    if element.tag == _W + 'bookmarkStart':
        return anchor(element.get(_W + 'name', ''))
    if element.tag in {_W + 'instrText', _W + 'fldSimple'}:
        instruction = element.text if element.tag == _W + 'instrText' else element.get(_W + 'instr')
        if instruction and re.search(r'\bHYPERLINK\b', instruction, re.I):
            omissions.add('Word_field_hyperlinks')
    if element.tag in {_W + name for name in ('del', 'moveFrom', 'instrText', 'commentReference',
                                             'pPr', 'rPr', 'tblPr', 'tcPr', 'trPr', 'sdtPr')}:
        return ''
    if element.tag in {_W + 'drawing', _W + 'pict', _W + 'object'}:
        omissions.add('Word_drawings_textboxes_and_objects')
        return ''
    if element.tag in {_M + 'oMath', _M + 'oMathPara'}:
        omissions.add('Word_equations')
        return ''
    if element.tag == _W + 't':
        return literal(element.text or '')
    if element.tag == _W + 'tab':
        return '\t'
    if element.tag in {_W + 'br', _W + 'cr'}:
        return '\n'
    text = ''.join(_word_text(child, part, omissions) for child in _final_children(element))
    if element.tag == _W + 'hyperlink':
        relation = part.rels.get(element.get(_R + 'id'))
        if relation is not None and relation.is_external:
            target = relation.target_ref
            if element.get(_W + 'anchor'):
                target += '#' + element.get(_W + 'anchor')
            return link(text, target)
        if element.get(_W + 'anchor'):
            return link(text, '#' + element.get(_W + 'anchor'))
    return text


def docx(data: bytes, omissions: set[str]) -> dict:
    from docx import Document

    document = Document(io.BytesIO(data))
    projection = Projection('docx', 'python-docx', 'lxml')
    projection.omissions.update(omissions)
    parts = [(document.part, document.element.body, 'Section')]
    seen = {str(document.part.partname)}
    for relation in document.part.rels.values():
        if not relation.is_external and relation.reltype.rsplit('/', 1)[-1] in {'header', 'footer'}:
            part = relation.target_part
            if str(part.partname) not in seen:
                seen.add(str(part.partname))
                parts.append((part, part.element, relation.reltype.rsplit('/', 1)[-1].title()))
        elif relation.reltype.rsplit('/', 1)[-1] in {'footnotes', 'endnotes'}:
            projection.omissions.add('Word_footnotes_and_endnotes')
    for part, root, part_label in parts:
        _word_part(document, projection, part, root, part_label)
    return projection.finish()


def _word_part(document, projection, part, root, part_label):
    from docx.text.paragraph import Paragraph

    blocks: list[str] = []
    title = part_label
    start = 1
    ordinal = 0
    section = len(projection.sections)

    def flush(end):
        nonlocal blocks, section
        pending = []
        while blocks and not re.sub(r'<a id="[^"]*"></a>', '', blocks[-1]).strip():
            pending.insert(0, blocks.pop())
        if blocks:
            section += 1
            label = f'{part_label} {section}' + (f' — {title}' if title != part_label else '')
            projection.add(label, '\n\n'.join(blocks),
                           {'part': str(part.partname).lstrip('/'), 'block_start': start,
                            'block_end': end})
        blocks = pending

    def table_text(table):
        rows = []
        for row in _final_children(table):
            if row.tag != _W + 'tr' or row.find(_W + 'trPr/' + _W + 'del') is not None:
                continue
            cells = []
            for cell in _final_children(row):
                if cell.tag == _W + 'tc' and cell.find(_W + 'tcPr/' + _W + 'cellDel') is None:
                    texts = [table_text(child) if child.tag == _W + 'tbl'
                             else _word_text(child, part, projection.omissions)
                             for child in _final_children(cell)
                             if child.tag in {_W + 'p', _W + 'tbl'}]
                    cells.append(' / '.join(texts).replace('\n', ' '))
            if cells:
                rows.append('| ' + ' | '.join(cells) + ' |')
        return '\n'.join(rows)

    for block in _final_children(root):
        if block.tag == _W + 'bookmarkStart':
            blocks.append(anchor(block.get(_W + 'name', '')))
            continue
        if block.tag not in {_W + 'p', _W + 'tbl'}:
            if block.tag == _W + 'altChunk':
                projection.omissions.add('Word_embedded_content')
            continue
        ordinal += 1
        if block.tag == _W + 'tbl':
            blocks.append(table_text(block))
            continue
        text = _word_text(block, part, projection.omissions).strip()
        if not text:
            continue
        paragraph = Paragraph(block, document)
        style = paragraph.style.name if paragraph.style is not None else ''
        if re.fullmatch(r'Heading [1-9]', style, re.I) or style == 'Title':
            flush(ordinal - 1)
            title, start = text, ordinal
        if block.find(_W + 'pPr/' + _W + 'numPr') is not None or style.startswith('List'):
            text = '- ' + text
            projection.omissions.add('Word_automatic_list_numbering')
        blocks.append(text)
    flush(ordinal)


def pptx(data: bytes, omissions: set[str]) -> dict:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    presentation = Presentation(io.BytesIO(data))
    if len(presentation.slides) > PPTX_SLIDES:
        raise ExtractionLimit(f'PowerPoint slide limit exceeded ({PPTX_SLIDES:,} slides)')
    projection = Projection('pptx', 'python-pptx', 'lxml')
    projection.omissions.update(omissions)
    slide_numbers = {str(slide.part.partname): number for number, slide in enumerate(presentation.slides, 1)}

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
        projection.omissions.add('PowerPoint_unsupported_link_actions')
        return ''

    def text_frame(frame):
        paragraphs = []
        for paragraph in frame.paragraphs:
            runs = iter(paragraph.runs)
            text = []
            for child in paragraph._p:
                if child.tag == _A + 'r':
                    run = next(runs)
                    target = link_target(frame.part, child.find(_A + 'rPr/' + _A + 'hlinkClick'))
                    text.append(link(literal(run.text), target))
                    if child.find(_A + 'rPr/' + _A + 'hlinkHover') is not None:
                        projection.omissions.add('PowerPoint_hover_actions')
                elif child.tag == _A + 'br':
                    text.append('\n')
                elif child.tag == _A + 'fld':
                    text.extend(literal(node.text or '') for node in child.iter(_A + 't'))
                elif any(node.tag in {_M + 'oMath', _M + 'oMathPara'} for node in child.iter()):
                    projection.omissions.add('PowerPoint_equations')
            paragraphs.append(''.join(text))
        return '\n'.join(paragraphs)

    def shapes_text(shapes):
        texts = []
        for shape in shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                texts.extend(shapes_text(shape.shapes))
            elif shape.has_text_frame:
                texts.append(text_frame(shape.text_frame))
            elif shape.has_table:
                texts.append('\n'.join(
                    '| ' + ' | '.join(text_frame(cell.text_frame).replace('\n', ' ')
                                     for cell in row.cells) + ' |'
                    for row in shape.table.rows))
            else:
                projection.omissions.add('PowerPoint_images_charts_and_other_objects')
            properties = next(shape.element.iter('{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr'), None)
            if properties is not None:
                target = link_target(shape.part, properties.find(_A + 'hlinkClick'))
                if target:
                    texts.append('Link: ' + link(literal(target), target))
                if properties.find(_A + 'hlinkHover') is not None:
                    projection.omissions.add('PowerPoint_hover_actions')
        return [text for text in texts if text.strip()]

    for ordinal, slide in enumerate(presentation.slides, 1):
        texts = shapes_text(slide.shapes)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None and notes.text.strip():
                texts.append('Speaker notes:\n' + text_frame(notes))
        if not texts:
            projection.omissions.add('slides_without_text')
            projection.omitted_locations.setdefault('slides', []).append(ordinal)
        projection.add(f'Slide {ordinal}', '\n\n'.join(texts), {'slide': ordinal})
    return projection.finish()


def office(data: bytes, suffix: str) -> dict:
    omissions = check_package(data, suffix)
    return docx(data, omissions) if suffix == '.docx' else pptx(data, omissions)
