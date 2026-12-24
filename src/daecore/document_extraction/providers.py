"""Deterministic PDF and HTML readers in the decoder; no rendering or resource fetching.

Each returns its document in the native form of ``daecore.documents.native``: literal text in units, a generated
heading per PDF page, the page's headings, lists and tables for HTML, written links and anchors, and the notes that
account for what was left out or read past.
"""
from __future__ import annotations

import codecs
import ctypes
import re
import sys
from contextlib import ExitStack, closing
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urljoin, urlsplit

from daecore.document_extraction.limits import (
    NESTING,
    PACKAGE_PARTS,
    PDF_PAGES,
    XML_NODES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.document_formats import READER_PACKAGES
from daecore.documents.native.builder import NativeBuilder
from daecore.documents.native.pieces import Cell
from daecore.text_decoding import decode_text


def document_format(suffix: str) -> str:
    """The decoder format of a native document's file suffix."""
    return 'html' if suffix.lower() == '.htm' else suffix.lower().removeprefix('.')


@cache
def decoder_identity(format: str) -> dict:
    """The decoder a document of this format is read with, known before any read.

    Its class, contract and the version of each package it reads with; a package that is not installed has
    none, so installing it changes the identity. Contract 2 returns units instead of a Markdown projection.
    """
    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {'class': 'native_text', 'contract': 2, 'provider': {name: installed(name) for name in READER_PACKAGES[format]}}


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


@cache
def pdfium_reader():
    """Initialize the process-wide font policy before opening any document, including the warm-up."""
    import platform

    # The binding asks platform.system() solely to select a BSD workaround. In a Windows
    # AppContainer that Python lookup can open NUL and launch cmd.exe to query the OS version.
    # Supply the known system name during this single-threaded decoder import only.
    system = platform.system
    if sys.platform == 'win32':
        platform.system = lambda: 'Windows'
    try:
        import pypdfium2
    except OSError as error:
        # A native library that the loader cannot open is an installation fault.
        raise ImportError('PDFium library unavailable') from error
    finally:
        if sys.platform == 'win32':
            platform.system = system

    pypdfium2.raw.FPDF_SetSystemFontInfo(None)
    return pypdfium2


def _pdf_text(text):
    return text.replace('\u00ad', '').replace('\ufffe', '')


def pdf(data: bytes) -> NativeBuilder:
    """Read literal page text and link annotations without rendering, opening links or using system fonts."""
    if data.find(b'%PDF-', 0, 1024 + len(b'%PDF-') - 1) < 0:
        raise ExtractionRefused('format_mismatch', 'malformed')
    library = pdfium_reader()
    raw = library.raw
    # The convenience bytes constructor treats a valid zero-page document as a load failure.
    # Open the memory once and keep data alive until its owning document closes.
    handle = raw.FPDF_LoadMemDocument64(data, len(data), None)
    if not handle:
        error = raw.FPDF_GetLastError()
        if error in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY):
            raise ExtractionRefused('password_protected')
        raise library.PdfiumError('could not open PDF', err_code=error)
    try:
        document = library.PdfDocument(handle)
    except BaseException:
        raw.FPDF_CloseDocument(handle)
        raise
    with closing(document), ExitStack() as resources:
        builder = NativeBuilder('pdf')
        if raw.FPDF_GetSecurityHandlerRevision(document) >= 0:
            raise ExtractionRefused('password_protected')
        if len(document) > PDF_PAGES:
            raise ExtractionLimit(f'PDF page limit exceeded ({PDF_PAGES:,} pages)')
        if not raw.FPDF_DocumentHasValidCrossReferenceTable(document):
            builder.recover('PDF_damaged_structure')
        annotations = 0
        has_text_layer = False

        @cache
        def uri_context():
            without_base = resources.enter_context(closing(library.PdfDocument.new()))
            return without_base, _pdf_base(raw, document, without_base)

        for index in range(len(document)):
            location = {'page': index + 1}
            with closing(document[index]) as page:
                count = raw.FPDFPage_GetAnnotCount(page)
                if count < 0:
                    raise library.PdfiumError('could not enumerate page annotations')
                annotations += count
                if annotations > PACKAGE_PARTS:
                    raise ExtractionLimit(f'PDF annotation limit exceeded ({PACKAGE_PARTS:,} annotations)')
                targets = _pdf_links(raw, document, uri_context, page, count, builder, location)
                with closing(page.get_textpage()) as textpage:
                    # Let NativeBuilder count and replace any broken UTF-16 code units in a font map.
                    text = textpage.get_text_range(errors='surrogatepass')
            text = _pdf_text(text).replace('\r\n', '\n').replace('\r', '\n')
            if text.strip():
                has_text_layer = True
            else:
                builder.omit('pages_without_text', location, extent=1, measure='pages')
                if not targets:
                    continue
            builder.heading(f'Page {index + 1}', 1, location, role='page')
            for paragraph in re.split(r'\n[ \t]*\n', text):
                builder.block('paragraph', [paragraph], location)
            if targets:
                pieces: list = ['Links: ']
                for n, target in enumerate(targets):
                    if n:
                        pieces.append(' · ')
                    pieces.append(('link', _pdf_text(target), target))
                builder.block('paragraph', pieces, location, role='links')
    if not has_text_layer:
        raise ExtractionRefused('no_text_layer')
    return builder


def _pdf_links(raw, document, uri_context, page, count, builder, location):
    targets = []
    for i in range(count):
        annotation = raw.FPDFPage_GetAnnot(page, i)
        try:
            if not annotation or raw.FPDFAnnot_GetSubtype(annotation) != raw.FPDF_ANNOT_LINK:
                builder.omit('PDF_annotations', location, extent=1, measure='annotations')
                continue
            try:
                target = _pdf_link_target(raw, document, uri_context, raw.FPDFAnnot_GetLink(annotation))
            except ValueError:
                builder.omit('PDF_invalid_link_targets', location, extent=1, measure='links')
                continue
            if target:
                targets.append(target)
            else:
                builder.omit('PDF_unsupported_link_actions', location, extent=1, measure='links')
        finally:
            if annotation:
                raw.FPDFPage_CloseAnnot(annotation)
    return targets


# What a browser leaves out of a link address: the spaces and control characters around it, and every tab and line
# break inside it, such as an editor's wrapping of a long address.
_AROUND_ADDRESS = ''.join(map(chr, range(0x21)))
_INSIDE_ADDRESS = re.compile('[\t\n\r]')


def _address(href: str) -> str:
    return _INSIDE_ADDRESS.sub('', href.strip(_AROUND_ADDRESS))


_PDF_ADDRESS_CONTROL = re.compile('[\x00-\x1f\x7f-\x9f]')
# ISO 32000 PDFDocEncoding has these exceptions to Latin-1. Undefined slots become
# controls so the same URL check rejects them. Authors also write addresses as Unicode strings.
_PDF_DOC_ENCODING = {
    **dict(zip(range(0x18, 0x20), '˘ˇˆ˙˝˛˚˜', strict=True)),
    **dict(zip(range(0x80, 0xa1), '•†‡…—–ƒ⁄‹›−‰„“”‘’‚™ﬁﬂŁŒŠŸŽıłœšž\x00€', strict=True)),
    0xad: '\x00',
}


def _pdf_address(data):
    if data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        text = data.decode('utf-16')
    elif data.startswith(b'\x00'):
        text = data.decode('utf-16-be')
    elif data[1:2] == b'\x00':
        text = data.decode('utf-16-le')
    elif data.startswith(codecs.BOM_UTF8):
        text = data.decode('utf-8-sig')
    else:
        text = data.decode('latin-1').translate(_PDF_DOC_ENCODING)
    if _PDF_ADDRESS_CONTROL.search(text):
        raise ValueError('control in PDF URI')
    return text


def _pdf_uri(raw, base_document, action) -> bytes:
    size = raw.FPDFAction_GetURIPath(base_document, action, None, 0)
    if not size:
        return b''
    buffer = ctypes.create_string_buffer(size)
    if raw.FPDFAction_GetURIPath(base_document, action, buffer, size) != size:
        raise ValueError('unreadable PDF URI')
    return buffer.raw[:-1]


def _pdf_base(raw, document, scratch):
    # GetURIPath takes the catalog base from its document argument and the written URI from its action.
    # Read the base once with a known relative action. Only the new scratch page is ever edited.
    with closing(scratch.new_page(1, 1)) as page:
        annotation = raw.FPDFPage_CreateAnnot(page, raw.FPDF_ANNOT_LINK)
        try:
            if not annotation or not raw.FPDFAnnot_SetURI(annotation, b'.'):
                raise RuntimeError('PDFium could not create a reference to read the document base')
            link = raw.FPDFAnnot_GetLink(annotation)
            reference = _pdf_uri(raw, document, raw.FPDFLink_GetAction(link))
            if not reference.endswith(b'.'):
                raise RuntimeError('PDFium could not resolve the reference used to read the document base')
            return reference[:-1]
        finally:
            if annotation:
                raw.FPDFPage_CloseAnnot(annotation)


def _pdf_link_target(raw, document, uri_context, link) -> str | None:
    if not link:
        return None
    action = raw.FPDFLink_GetAction(link)
    if action:
        kind = raw.FPDFAction_GetType(action)
        if kind == raw.PDFACTION_URI:
            # Resolve the written components as URLs, including root-relative, query-only and fragment links.
            without_base, base = uri_context()
            target = _pdf_address(_pdf_uri(raw, without_base, action))
            base = _pdf_address(base)
            urlsplit(target)  # Validate even when urljoin has an empty base.
            return urljoin(base, target)
        if kind != raw.PDFACTION_GOTO:
            return None  # Never run an action or open an external document.
        destination = raw.FPDFAction_GetDest(document, action)
    else:
        destination = raw.FPDFLink_GetDest(document, link)
    if destination:
        index = raw.FPDFDest_GetDestPageIndex(document, destination)
        if 0 <= index < len(document):
            return f'#page-{index + 1}'
    return None


_HTML_SKIP = {'script', 'style', 'template', 'iframe', 'object', 'embed', 'svg', 'canvas', 'input'}
_HTML_BLOCKS = {'p': 'paragraph', 'li': 'list item', 'pre': 'code', 'blockquote': 'paragraph',
                'dt': 'paragraph', 'dd': 'paragraph', 'td': 'paragraph', 'th': 'paragraph'}
_HTML_CONTAINERS = {'html', 'body', 'head', 'div', 'section', 'article', 'header', 'footer',
                    'nav', 'main', 'aside', 'ul', 'ol', 'dl', 'table'}
_HEADING = re.compile('h[1-6]')
_HEADINGS = tuple(f'h{level}' for level in range(1, 7))
# Elements the walk gives structure to: a block, a container or a heading. An element holding any of them, such
# as a figure or a details element around a heading, is read for its structure too.
_STRUCTURE = tuple(sorted(_HTML_BLOCKS.keys() | _HTML_CONTAINERS - {'html', 'body', 'head'} | set(_HEADINGS)))
# Elements whose words stand apart from the words around them when an element is read as one line of text.
_HTML_BREAKS = frozenset(_STRUCTURE) | {'tr', 'caption', 'details', 'summary', 'figure', 'figcaption', 'form',
                                        'fieldset', 'legend', 'address', 'hgroup'}


def _tag(element) -> str:
    return element.tag.lower() if isinstance(element.tag, str) else ''


def _hidden(element) -> bool:
    style = re.sub(r'\s', '', element.get('style', '')).lower()
    return ('hidden' in element.attrib or element.get('aria-hidden', '').lower() == 'true'
            or 'display:none' in style or 'visibility:hidden' in style)


def _span(element, name: str) -> int:
    try:
        return max(1, int(element.get(name, '1')))
    except ValueError:
        return 1


def _row_span(cell, left: int) -> int:
    """A cell's row span inside its row group, which has ``left`` rows from the cell's own: a span of 0 reaches
    the group's last row, and no span passes it."""
    try:
        written = int(cell.get('rowspan', '1'))
    except ValueError:
        written = 1
    return left if written == 0 else max(1, min(written, left))


def _holds(element, tags) -> bool:
    return next(element.iterdescendants(*tags), None) is not None


def _structural(element) -> bool:
    """Whether the walk reads an element for its structure: a block, a container or a heading, or one holding any
    of them."""
    return _tag(element) in _STRUCTURE or _holds(element, _STRUCTURE)


def _entered(element) -> bool:
    """Whether the walk reads an element's children for their structure: anything but a heading, a table or a
    block holding no heading, which are read whole."""
    tag = _tag(element)
    return not (_HEADING.fullmatch(tag) or tag == 'table' or (tag in _HTML_BLOCKS and not _holds(element, _HEADINGS)))


def _walked(element) -> bool:
    """Whether the walk meets an element at all: it is shown, and is not skipped content."""
    tag = _tag(element)
    return bool(tag) and tag not in _HTML_SKIP and tag not in {'head', 'img'} and not _hidden(element)


def html(data: bytes) -> NativeBuilder:
    """A static page's main region, or its whole body: headings at any depth, blocks, tables with their spans."""
    from lxml import etree

    opening = decode_text(data[:32768], final=len(data) <= 32768)
    head = opening.text
    # A byte-order mark names UTF-16 or UTF-32, in either byte order, and the parser reads such a page itself.
    unicode_bom = (opening.encoding or '').startswith(('utf-16', 'utf-32'))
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
    data, encoding, stand_in = _without_nul(data, head, encoding, wide=unicode_bom)
    parser = etree.HTMLParser(encoding=encoding, no_network=True, recover=True, huge_tree=False, remove_comments=True)
    root = etree.fromstring(data, parser)
    if any('Excessive depth' in error.message or 'Resource limit exceeded' in error.message
           for error in parser.error_log):
        raise ExtractionLimit('HTML parser resource limit exceeded')
    if root is None:
        raise ExtractionRefused('malformed_HTML', 'malformed')
    check_tree(root)
    builder = NativeBuilder('html', stand_in=stand_in)
    # libxml's HTML4 parser reports valid HTML5 elements as unknown tags; any other error is damage it read past.
    if any(error.level >= 2 and error.type_name != 'HTML_UNKNOWN_TAG' for error in parser.error_log):
        builder.recover('HTML_markup_errors')
    region = _main_region(root)
    if region is not root:
        outside = sum(len(t.strip()) for t in root.itertext()) - sum(len(t.strip()) for t in region.itertext())
        builder.omit('HTML_outside_main_region', extent=max(0, outside), measure='characters')
    for element in region.iter():
        tag = _tag(element)
        if tag in _HTML_SKIP or tag == 'img' or _hidden(element):
            builder.omit('HTML_nontext_or_hidden_content', measure='elements')
    base = next((element.get('href') for element in root.iter('base') if element.get('href') is not None), '')
    _HtmlWalk(builder, _address(base), region).walk(root)
    return builder


def _wrapped(pieces: list, target: str) -> list:
    """Pieces inside a link to ``target``: each run of words between links of their own links to it, a link of its
    own keeps its words and target, and an anchor never splits a run: one with words after it in its run lands where
    the run starts, and one with none, such as the name of a link that follows, lands where the run ends."""
    out: list = []
    inside: list = []
    after: list = []
    words: list[str] = []
    for piece in [*pieces, None]:
        if isinstance(piece, str):
            if piece.strip():
                inside.extend(after)
                after = []
            words.append(piece)
        elif piece is not None and piece[0] == 'anchor':
            after.append(piece)
        else:
            out.extend(inside)
            if words:
                out.append(('link', ''.join(words), target))
            out.extend(after)
            inside, after, words = [], [], []
            if piece is not None:
                out.append(piece)
    return out


def _without_nul(data: bytes, head: str, encoding: str | None, *, wide: bool) -> tuple[bytes, str | None, str | None]:
    """The page, the encoding to parse it in, and the character standing in for its NULs.

    The HTML parser ends an attribute at a NUL and turns one in text into a space, so a NUL in a link would cut
    every word after it. A page holding one is decoded here and each NUL replaced by a private-use character the
    page does not use; the builder counts that character as the NUL it stands for. A page in UTF-16 or UTF-32 is
    full of zero bytes and is left to the parser, as is a page using every private-use character.
    """
    if b'\x00' not in data or wide:
        return data, encoding, None
    codec = _declared_codec(head) or encoding or _undeclared_codec(data)
    if codec.startswith(('utf-16', 'utf-32')):
        return data, encoding, None
    text = data.decode(codec, errors='replace')
    # A character reference the parser expands, such as &#xE000;, names a character too.
    named = {int(hexadecimal, 16) if hexadecimal else int(decimal)
             for hexadecimal, decimal in _CHARACTER_REFERENCE.findall(text)}
    stand_in = next((chr(code) for code in range(0xE000, 0xF900) if chr(code) not in text and code not in named),
                    None)
    if stand_in is None:
        return data, encoding, None
    return text.replace('\x00', stand_in).encode('utf-8'), 'utf-8', stand_in


_DECLARED_CHARSET = re.compile(
    r'<meta\b[^>]*?charset\s*=\s*["\']?\s*([\w.:-]+)|<\?xml\b[^>]*?encoding\s*=\s*["\']?\s*([\w.:-]+)', re.I)
_CHARACTER_REFERENCE = re.compile(r'&#(?:[xX]([0-9A-Fa-f]{1,6})|([0-9]{1,7}))')


def _declared_codec(head: str) -> str | None:
    """The codec a page's own declaration names, a meta charset or an XML declaration; None for none, or for a
    label no codec answers to."""
    found = _DECLARED_CHARSET.search(head)
    if found is None:
        return None
    try:
        return codecs.lookup(found.group(1) or found.group(2)).name
    except LookupError:
        return None


def _undeclared_codec(data: bytes) -> str:
    """The codec of a page that declares none it can use: UTF-8 when its bytes are UTF-8, else Latin-1."""
    try:
        data.decode('utf-8')
    except UnicodeDecodeError:
        return 'latin-1'
    return 'utf-8'


def _main_region(root):
    """The page's main region when it marks one the walk reaches: its first such ``main``, else its first such
    ``article``; else the page. The walk reaches an element when it and every element around it are shown, and
    each element around it is read for its structure."""
    for tag in ('main', 'article'):
        for element in root.iter(tag):
            if _walked(element) and all(_walked(around) and _entered(around) for around in element.iterancestors()):
                return element
    return root


class _HtmlWalk:
    """Turn the main region's elements into units in document order. No CSS is evaluated and no script runs;
    external resources and local file references are only written links, never inputs."""

    def __init__(self, builder: NativeBuilder, base: str, region):
        self.builder = builder
        self.base = base
        self.region = region
        self.reading = False
        # Elements are numbered over the whole page, so a block keeps its place when the page marks a region.
        self.ordinal = 0
        # The targets of the links around the blocks being read, innermost last: a page may wrap whole blocks,
        # such as a card's heading and summary, in one link.
        self.around: list[str] = []

    def location(self) -> dict:
        return {'block': max(1, self.ordinal)}

    def target(self, element) -> str | None:
        """A link element's target, resolved against the page's base; None when it has none it can resolve."""
        if _tag(element) != 'a' or element.get('href') is None:
            return None
        href = _address(element.get('href')) or '#'
        try:
            return urljoin(self.base, href) if self.base else href
        except ValueError:
            self.builder.omit('HTML_invalid_link_targets', measure='links')
            return None

    def inline(self, element) -> list:
        tag = _tag(element)
        if not tag or tag in _HTML_SKIP or tag == 'img' or _hidden(element):
            return []
        if tag == 'br':
            return ['\n']
        pieces: list = self.anchors(element)
        inner: list = [element.text or '']
        for child in element:
            inner.extend(self.inline(child))
            inner.append(child.tail or '')
        if (target := self.target(element)) is not None:
            return [*pieces, *_wrapped(inner, target)]
        pieces.extend(inner)
        if tag in _HTML_BREAKS:
            return ['\n', *pieces, '\n']
        return pieces

    def linked(self, pieces: list) -> list:
        """A block's pieces inside a link that wraps whole blocks: its words link to that target, and a link of its
        own keeps its own target."""
        return _wrapped(pieces, self.around[-1]) if self.around else pieces

    @staticmethod
    def anchors(element) -> list:
        names = [element.get('id')]
        if _tag(element) == 'a':
            names.append(element.get('name'))
        return [('anchor', name) for name in dict.fromkeys(names) if name]

    def walk(self, element) -> None:
        """Number each element the walk meets in the page, and read those of the main region."""
        if not _walked(element):
            return
        self.ordinal += 1
        if self.reading:
            self.read(element)
        elif element is self.region:
            # A link around the region, such as a card around an article, links its blocks as one inside it would.
            around = [target for link in reversed(list(element.iterancestors('a'))) if (target := self.target(link))]
            self.around.extend(around)
            self.reading = True
            self.read(element)
            self.reading = False
            del self.around[len(self.around) - len(around):]
        elif _entered(element):
            # Outside the region an element is only numbered, on the way to the region.
            for child in element:
                if _structural(child):
                    self.walk(child)

    def read(self, element) -> None:
        tag = _tag(element)
        if _HEADING.fullmatch(tag):
            if not self.builder.heading(self.linked(self.inline(element)), int(tag[1]), self.location()):
                for _kind, name in self.anchors(element):
                    self.builder.anchor(name)
        elif tag == 'table':
            self.table(element)
        elif not _entered(element):
            self.builder.block(_HTML_BLOCKS[tag], self.linked(self.inline(element)), self.location())
        else:
            for _kind, name in self.anchors(element):
                self.builder.anchor(name)
            target = self.target(element)
            if target is not None:
                self.around.append(target)
            loose: list = [element.text or '']
            for child in element:
                if _structural(child):
                    self.builder.block('paragraph', self.linked(loose), self.location())
                    self.walk(child)
                    loose = []
                else:
                    loose.extend(self.inline(child))
                loose.append(child.tail or '')
            self.builder.block('paragraph', self.linked(loose), self.location())
            if target is not None:
                self.around.pop()

    def table(self, element) -> None:
        location = self.location()
        for _kind, name in self.anchors(element):
            self.builder.anchor(name)
        # A caption is read before the table's rows, where a page writes it.
        for caption in element:
            if _tag(caption) == 'caption' and not _hidden(caption):
                self.builder.block('paragraph', self.linked(self.inline(caption)), location)
        shown = []
        for row in element.iter('tr'):
            if _hidden(row) or any(_hidden(parent) for parent in row.iterancestors()):
                continue
            if next((parent for parent in row.iterancestors() if _tag(parent) == 'table'), None) is not element:
                continue
            group = row.getparent()
            shown.append((row, group if _tag(group) in {'thead', 'tbody', 'tfoot'} else element))
        # How many rows of its group each row starts: a cell spans rows only within its row group.
        left = [1] * len(shown)
        for index in range(len(shown) - 2, -1, -1):
            if shown[index + 1][1] is shown[index][1]:
                left[index] = left[index + 1] + 1
        rows = []
        for (row, _group), rows_left in zip(shown, left, strict=True):
            cells = [Cell(self.linked(self.inline(cell)), _row_span(cell, rows_left), _span(cell, 'colspan'))
                     for cell in row if _tag(cell) in {'td', 'th'}]
            if cells and (named := self.anchors(row)):
                cells[0] = Cell([*named, *cells[0].pieces], cells[0].rows, cells[0].columns)
            rows.append(cells)
        if not self.builder.table(rows, location):
            for row in rows:
                for cell in row:
                    for piece in cell.pieces:
                        if not isinstance(piece, str) and piece[0] == 'anchor':
                            self.builder.anchor(piece[1])
