"""PDF pages as native units: literal text under a generated heading per page, and the targets of its links.

Nothing is rendered, no link is opened and no system font is used.
"""
from __future__ import annotations

import re
import sys
from contextlib import closing
from functools import cache

from daecore.document_extraction.limits import PDF_PAGES, ExtractionLimit, ExtractionRefused
from daecore.document_extraction.readers.pdf_links import PdfLinks
from daecore.documents.native.builder import NativeBuilder


@cache
def pdfium():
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


def read(data: bytes) -> NativeBuilder:
    if data.find(b'%PDF-', 0, 1024 + len(b'%PDF-') - 1) < 0:
        raise ExtractionRefused('format_mismatch', 'malformed')
    library = pdfium()
    builder = NativeBuilder('pdf')
    with closing(_opened(library, data)) as document:
        _check_document(library.raw, document, builder)
        with closing(PdfLinks(library, document, builder)) as links:
            pages = [_read_page(document, number, links, builder) for number in range(1, len(document) + 1)]
    if not any(pages):
        raise ExtractionRefused('no_text_layer')
    return builder


def _opened(library, data: bytes):
    """The document, which reads from ``data`` until it closes."""
    raw = library.raw
    # The convenience bytes constructor treats a valid zero-page document as a load failure.
    handle = raw.FPDF_LoadMemDocument64(data, len(data), None)
    if not handle:
        error = raw.FPDF_GetLastError()
        if error in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY):
            raise ExtractionRefused('password_protected')
        raise library.PdfiumError('could not open PDF', err_code=error)
    try:
        return library.PdfDocument(handle)
    except BaseException:
        raw.FPDF_CloseDocument(handle)
        raise


def _check_document(raw, document, builder: NativeBuilder) -> None:
    if raw.FPDF_GetSecurityHandlerRevision(document) >= 0:
        raise ExtractionRefused('password_protected')
    if len(document) > PDF_PAGES:
        raise ExtractionLimit(f'PDF page limit exceeded ({PDF_PAGES:,} pages)')
    if not raw.FPDF_DocumentHasValidCrossReferenceTable(document):
        builder.recover('PDF_damaged_structure')


def _read_page(document, number: int, links: PdfLinks, builder: NativeBuilder) -> bool:
    """Add one page under its heading; False when it holds no text."""
    location = {'page': number}
    with closing(document[number - 1]) as page:
        targets = links.on(page, location)
        with closing(page.get_textpage()) as textpage:
            # Let NativeBuilder count and replace any broken UTF-16 code units in a font map.
            text = _joined(textpage.get_text_range(errors='surrogatepass')).replace('\r\n', '\n').replace('\r', '\n')
    has_text = bool(text.strip())
    if not has_text:
        builder.omit('pages_without_text', location, extent=1, measure='pages')
    if has_text or targets:
        builder.heading(f'Page {number}', 1, location, role='page')
        for paragraph in re.split(r'\n[ \t]*\n', text):
            builder.block('paragraph', [paragraph], location)
        if targets:
            builder.block('paragraph', _links_line(targets), location, role='links')
    return has_text


def _joined(text: str) -> str:
    """The text without soft hyphens or U+FFFE, PDFium's mark where it rejoins a word broken at a line end."""
    return text.replace('\u00ad', '').replace('\ufffe', '')


def _links_line(targets: list[str]) -> list:
    pieces: list = ['Links: ']
    for target in targets:
        pieces.extend([('link', _joined(target), target), ' · '])
    return pieces[:-1]
