"""Deterministic PDF and HTML text projections; no rendering or resource fetching."""
from __future__ import annotations

import io
import re
from functools import cache
from html import escape
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urljoin

from daecore.document_extraction.limits import (
    NESTING,
    PACKAGE_PARTS,
    PDF_PAGES,
    TEXT_BYTES,
    XML_BYTES,
    XML_NODES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.text_decoding import decode_text


def literal(text: str) -> str:
    """Escape authored inline syntax before adding generated Markdown structure."""
    return re.sub(r'([\\`*_<>\[\]{}&|~#])', r'\\\1', text)


def prose(text: str) -> str:
    """Keep authored text from creating extra projection headings or fences."""
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '\ufffd')
    text = re.sub(r'(?m)^([ \t]*)(#{1,6}(?=\s)|[-+=](?=[-+= \t]*$)|[-+](?=\s))', r'\1\\\2', text)
    return re.sub(r'(?m)^([ \t]*\d+)([.)])(?=\s)', r'\1\\\2', text).strip()


def link(text: str, target: str) -> str:
    """Wrap an already escaped label; never fetch or interpret the target."""
    if not target or any(char in target for char in '\r\n\x00'):
        return text
    destination = target.replace(' ', '%20').replace('<', '%3C').replace('>', '%3E').replace('&', '&amp;')
    return f'[{text}](<{destination}>)'


def anchor(name: str) -> str:
    """An inert authored fragment target, with no raw markup or newlines."""
    value = escape(name, quote=True).replace('\n', '&#10;').replace('\r', '&#13;').replace('\t', '&#9;')
    return f'<a id="{value}"></a>' if name else ''


# The packages each format's decoder reads with. With the decoder's class and contract they name the decoder, so
# a new version of one re-reads that format's documents and nothing else.
_PACKAGES = {'pdf': ('pypdf',), 'html': ('lxml',), 'docx': ('python-docx', 'lxml'), 'pptx': ('python-pptx', 'lxml')}


def document_format(suffix: str) -> str:
    """The decoder format of a native document's file suffix."""
    return 'html' if suffix.lower() == '.htm' else suffix.lower().removeprefix('.')


@cache
def decoder_identity(format: str) -> dict:
    """The decoder a document of this format is read with, known before any read.

    Its class, contract and the version of each package it reads with; a package that is not installed has
    none, so installing it changes the identity.
    """
    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {'class': 'native_text', 'contract': 1, 'provider': {name: installed(name) for name in _PACKAGES[format]}}


class Projection:
    """One current projection and the source location of each synthetic section."""

    def __init__(self, format: str):
        self.format = format
        self.provider = dict(decoder_identity(format)['provider'])
        self.parts: list[str] = []
        self.sections: list[dict] = []
        self.omissions: set[str] = set()
        self.omitted_locations: dict[str, list[int]] = {}
        self.bytes = 0

    def add(self, label: str, text: str, location: dict) -> None:
        from daecore.documents.outline import outline_document

        text = prose(text)
        if not text:
            return
        label = ' '.join(label.split())
        rendered = f'## {label}\n\n{text}\n\n'
        self.bytes += len(rendered.encode('utf-8'))
        if self.bytes > TEXT_BYTES or len(self.sections) >= PACKAGE_PARTS:
            raise ExtractionLimit(f'extracted document text or section limit exceeded '
                                  f'({TEXT_BYTES >> 20} MiB, {PACKAGE_PARTS:,} sections)')
        self.parts.append(rendered)
        heading = outline_document(f'## {label}\n', markdown=True, heading_attributes=False).entries[1].title
        self.sections.append({'heading': heading, 'projection_heading': label, 'location': location})

    def finish(self) -> dict:
        text = ''.join(self.parts)
        return {
            'text': text,
            'extraction': {'format': self.format, **decoder_identity(self.format), 'provider': self.provider,
                           'sections': self.sections,
                           'omissions': sorted(self.omissions), 'omitted_locations': self.omitted_locations},
            'disposition': 'parsed' if text else 'empty',
            'reason': ('extracted_with_omissions' if self.omissions else 'native_text_extracted')
                      if text else 'no_indexable_content',
        }


def check_tree(root) -> None:
    """Bound XML/HTML tree size and depth before format-specific traversal."""
    count = 0
    pending = [(root, 1)]
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > XML_NODES or depth > NESTING:
            raise ExtractionLimit(f'document XML node or nesting limit exceeded ({XML_NODES:,} nodes, {NESTING} levels)')
        pending.extend((child, depth + 1) for child in node)


def pdf(data: bytes) -> dict:
    from pypdf import PdfReader

    if not data.lstrip().startswith(b'%PDF-'):
        raise ExtractionRefused('format_mismatch', 'malformed')
    reader = PdfReader(io.BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise ExtractionRefused('password_protected')
    if len(reader.pages) > PDF_PAGES:
        raise ExtractionLimit(f'PDF page limit exceeded ({PDF_PAGES:,} pages)')
    projection = Projection('pdf')
    annotation_count = 0
    for ordinal, page in enumerate(reader.pages, 1):
        contents = page.get_contents()
        if contents is not None and len(contents.get_data()) > XML_BYTES:
            raise ExtractionLimit(f'PDF decoded page stream limit exceeded ({XML_BYTES >> 20} MiB)')
        if contents is not None and any(operator in {b'Do', b'm', b'l', b'c', b're', b'sh'}
                                        for _operands, operator in contents.operations):
            projection.omissions.add('PDF_images_and_drawings')
        text = page.extract_text()
        if not text.strip():
            projection.omissions.add('pages_without_text')
            projection.omitted_locations.setdefault('pages', []).append(ordinal)
        links = []
        annotations = page.get('/Annots')
        for reference in annotations.get_object() if annotations is not None else ():
            annotation_count += 1
            if annotation_count > PACKAGE_PARTS:
                raise ExtractionLimit(f'PDF annotation limit exceeded ({PACKAGE_PARTS:,} annotations)')
            annotation = reference.get_object()
            if annotation.get('/Subtype') != '/Link':
                projection.omissions.add('PDF_annotations')
                continue
            target = _pdf_link_target(reader, annotation)
            if target:
                links.append(link(literal(target), target))
            else:
                projection.omissions.add('PDF_unsupported_link_actions')
        body = literal(text)
        if text.strip() and links:
            body += '\n\nLinks: ' + ' · '.join(links)
        projection.add(f'Page {ordinal}', body, {'page': ordinal, 'block': 1})
    result = projection.finish()
    if not result['text']:
        result.update(disposition='unsupported', reason='no_text_layer')
    return result


def _pdf_link_target(reader, annotation) -> str | None:
    action = annotation.get('/A')
    action = action.get_object() if action is not None else {}
    if action.get('/S') == '/URI':
        target = action.get('/URI')
        uri = reader.root_object.get('/URI')
        base = uri.get_object().get('/Base', '') if uri is not None else ''
        return urljoin(str(base), target) if isinstance(target, str) else None
    if action and action.get('/S') != '/GoTo':
        return None  # Launch, JavaScript and remote-document actions are never followed.
    destination = action.get('/D') if action else annotation.get('/Dest')
    if destination is not None:
        destination = destination.get_object()
    if isinstance(destination, str):
        named = reader.named_destinations.get(destination)
        page = reader.get_destination_page_number(named) if named is not None else None
    elif isinstance(destination, list) and destination:
        target = destination[0].get_object()
        page = reader.get_page_number(target) if getattr(target, 'indirect_reference', None) is not None else None
    else:
        page = None
    return f'#page-{page + 1}' if page is not None and page >= 0 else None


_HTML_SKIP = {'script', 'style', 'template', 'iframe', 'object', 'embed', 'svg', 'canvas', 'input'}
_HTML_BLOCKS = {'p', 'li', 'pre', 'blockquote', 'dt', 'dd', 'td', 'th'}
_HTML_CONTAINERS = {'html', 'body', 'head', 'div', 'section', 'article', 'header', 'footer',
                    'nav', 'main', 'aside', 'ul', 'ol', 'dl', 'table'}


def _tag(element) -> str:
    return element.tag.lower() if isinstance(element.tag, str) else ''


def _hidden(element) -> bool:
    style = re.sub(r'\s', '', element.get('style', '')).lower()
    return ('hidden' in element.attrib or element.get('aria-hidden', '').lower() == 'true'
            or 'display:none' in style or 'visibility:hidden' in style)


def _anchors(element) -> str:
    """Keep authored fragment targets as inert, escaped projection anchors."""
    names = [element.get('id')]
    if _tag(element) == 'a':
        names.append(element.get('name'))
    return ''.join(anchor(name) for name in dict.fromkeys(names) if name)


def html(data: bytes) -> dict:
    from lxml import etree

    unicode_bom = data.startswith((b'\xff\xfe', b'\xfe\xff'))
    head = decode_text(data[:32768], final=len(data) <= 32768).text
    if not re.search(r'<(?:!doctype\s+html|html|head|body|article|main|section|h[1-6]|p|div|table)\b', head, re.I):
        raise ExtractionRefused('format_mismatch', 'malformed')
    encoding = None
    declared = re.search(r'<meta\b[^>]*charset\s*=|<\?xml[^>]*encoding\s*=', head, re.I)
    if not unicode_bom and not declared:
        try:
            data.decode('utf-8')
            encoding = 'utf-8'
        except UnicodeDecodeError:
            pass  # The HTML parser handles declared and legacy encodings.
    # libxml's HTML4 parser reports valid HTML5 elements as unknown tags.
    # Accept those diagnostics only; resource or syntax errors still refuse
    # the result rather than indexing a silently truncated recovered tree.
    parser = etree.HTMLParser(encoding=encoding, no_network=True, recover=True, huge_tree=False, remove_comments=True)
    root = etree.fromstring(data, parser)
    if any('Excessive depth' in error.message or 'Resource limit exceeded' in error.message
           for error in parser.error_log):
        raise ExtractionLimit('HTML parser resource limit exceeded')
    if root is None or any(error.level >= 2 and error.type_name != 'HTML_UNKNOWN_TAG' for error in parser.error_log):
        raise ExtractionRefused('malformed_HTML', 'malformed')
    check_tree(root)
    projection = Projection('html')
    base = next((element.get('href') for element in root.iter('base') if element.get('href') is not None), '')
    for element in root.iter():
        tag = _tag(element)
        if tag in _HTML_SKIP or tag == 'img' or _hidden(element):
            projection.omissions.add('HTML_nontext_or_hidden_content')
    # No CSS evaluation or script execution takes place. External resources
    # and local file references are only written links, never parser inputs.

    def inline(element) -> str:
        tag = _tag(element)
        if not tag or tag in _HTML_SKIP or tag == 'img' or _hidden(element):
            return ''
        if tag == 'br':
            return '\n'
        text = literal(element.text or '') + ''.join(inline(child) + literal(child.tail or '') for child in element)
        if tag == 'a' and element.get('href') is not None:
            target = element.get('href')
            try:
                text = link(text, urljoin(base, target) if base else target or '#')
            except ValueError:
                projection.omissions.add('HTML_invalid_link_targets')
        text = _anchors(element) + text
        return '\n' + text + '\n' if tag in _HTML_BLOCKS | {'ul', 'ol', 'div', 'tr'} else text

    blocks: list[str] = []
    heading = 'Document'
    start = 1
    ordinal = 0
    section = 0

    def flush(end: int) -> None:
        nonlocal blocks, section
        pending = []
        while blocks and not re.sub(r'<a id="[^"]*"></a>', '', blocks[-1]).strip():
            pending.insert(0, blocks.pop())
        if blocks:
            section += 1
            projection.add(f'Section {section} — {heading}', '\n\n'.join(blocks),
                           {'element_start': start, 'element_end': end})
        blocks = pending

    def walk(element) -> None:
        nonlocal heading, start, ordinal
        tag = _tag(element)
        if not tag or tag in _HTML_SKIP or tag in {'head', 'img'} or _hidden(element):
            return
        ordinal += 1
        if re.fullmatch('h[1-6]', tag):
            flush(ordinal - 1)
            heading, start = inline(element).strip() or 'Untitled section', ordinal
            # Preserve a heading-only document as text too.
            blocks.append(heading)
        elif tag == 'table':
            rows = [_anchors(element)]
            for row in element.iter('tr'):
                if _hidden(row) or any(_hidden(parent) for parent in row.iterancestors()):
                    continue
                if next((parent for parent in row.iterancestors() if _tag(parent) == 'table'), None) is not element:
                    continue
                cells = [inline(cell).strip().replace('\n', ' ')
                         for cell in row if _tag(cell) in {'td', 'th'}]
                if cells:
                    rows.append(_anchors(row) + '| ' + ' | '.join(cells) + ' |')
            blocks.append('\n'.join(rows))
        elif tag in _HTML_BLOCKS:
            text = inline(element).strip()
            if text:
                blocks.append(('- ' if tag == 'li' else '') + text)
        else:
            inline_text = [_anchors(element), literal(element.text or '')]
            for child in element:
                child_tag = _tag(child)
                if child_tag in _HTML_BLOCKS | _HTML_CONTAINERS or re.fullmatch('h[1-6]', child_tag):
                    if ''.join(inline_text).strip():
                        blocks.append(''.join(inline_text).strip())
                    walk(child)
                    inline_text = []
                else:
                    inline_text.append(inline(child))
                inline_text.append(literal(child.tail or ''))
            if ''.join(inline_text).strip():
                blocks.append(''.join(inline_text).strip())
    walk(root)
    flush(ordinal)
    return projection.finish()
