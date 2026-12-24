"""The targets a PDF's link annotations name, read without following any of them."""
from __future__ import annotations

import codecs
import ctypes
import re
from contextlib import closing
from functools import cached_property
from urllib.parse import urljoin, urlsplit

from daecore.document_extraction.limits import PACKAGE_PARTS, ExtractionLimit
from daecore.documents.native.builder import NativeBuilder

_CONTROL = re.compile('[\x00-\x1f\x7f-\x9f]')
# ISO 32000 PDFDocEncoding has these exceptions to Latin-1. Undefined slots become
# controls so the same URL check rejects them. Authors also write addresses as Unicode strings.
_PDF_DOC_ENCODING = {
    **dict(zip(range(0x18, 0x20), '˘ˇˆ˙˝˛˚˜', strict=True)),
    **dict(zip(range(0x80, 0xa1), '•†‡…—–ƒ⁄‹›−‰„“”‘’‚™ﬁﬂŁŒŠŸŽıłœšž\x00€', strict=True)),
    0xad: '\x00',
}


class PdfLinks:
    """Reads each page's links in turn. Close it before the document."""

    def __init__(self, library, document, builder: NativeBuilder):
        self._library = library
        self._raw = library.raw
        self._document = document
        self._builder = builder
        self._annotations = 0

    def close(self) -> None:
        if '_scratch' in self.__dict__:
            self._scratch.close()

    def on(self, page, location: dict) -> list[str]:
        """The targets a page's links name, in order. Every other annotation is noted as left out."""
        count = self._raw.FPDFPage_GetAnnotCount(page)
        if count < 0:
            raise self._library.PdfiumError('could not enumerate page annotations')
        self._annotations += count
        if self._annotations > PACKAGE_PARTS:
            raise ExtractionLimit(f'PDF annotation limit exceeded ({PACKAGE_PARTS:,} annotations)')
        return [target for index in range(count) if (target := self._annotation(page, index, location))]

    def _annotation(self, page, index: int, location: dict) -> str | None:
        raw = self._raw
        annotation = raw.FPDFPage_GetAnnot(page, index)
        try:
            if not annotation or raw.FPDFAnnot_GetSubtype(annotation) != raw.FPDF_ANNOT_LINK:
                self._builder.omit('PDF_annotations', location, extent=1, measure='annotations')
                return None
            return self._link(raw.FPDFAnnot_GetLink(annotation), location)
        finally:
            if annotation:
                raw.FPDFPage_CloseAnnot(annotation)

    def _link(self, link, location: dict) -> str | None:
        try:
            target = self._target(link) if link else None
        except ValueError:
            self._builder.omit('PDF_invalid_link_targets', location, extent=1, measure='links')
            return None
        if not target:
            self._builder.omit('PDF_unsupported_link_actions', location, extent=1, measure='links')
        return target

    def _target(self, link) -> str | None:
        raw = self._raw
        action = raw.FPDFLink_GetAction(link)
        if not action:
            return self._page_target(raw.FPDFLink_GetDest(self._document, link))
        kind = raw.FPDFAction_GetType(action)
        if kind == raw.PDFACTION_URI:
            return self._address_target(action)
        # Never run an action or open an external document.
        return self._page_target(raw.FPDFAction_GetDest(self._document, action)) if kind == raw.PDFACTION_GOTO else None

    def _page_target(self, destination) -> str | None:
        if not destination:
            return None
        index = self._raw.FPDFDest_GetDestPageIndex(self._document, destination)
        return f'#page-{index + 1}' if 0 <= index < len(self._document) else None

    def _address_target(self, action) -> str:
        # Resolve the written components as URLs, including root-relative, query-only and fragment links.
        base = self._base
        target = _address(self._uri(self._scratch, action))
        base = _address(base)
        urlsplit(target)  # Validate even when urljoin has an empty base.
        return urljoin(base, target)

    @cached_property
    def _scratch(self):
        """A document with no base of its own, which gives an address back as it is written."""
        return self._library.PdfDocument.new()

    @cached_property
    def _base(self) -> bytes:
        """The document's own base for its addresses.

        GetURIPath takes the catalog base from its document argument and the written URI from its action, so the
        base is read once with a known relative action. Only the scratch document's page is ever edited.
        """
        raw = self._raw
        with closing(self._scratch.new_page(1, 1)) as page:
            annotation = raw.FPDFPage_CreateAnnot(page, raw.FPDF_ANNOT_LINK)
            try:
                if not annotation or not raw.FPDFAnnot_SetURI(annotation, b'.'):
                    raise RuntimeError('PDFium could not create a reference to read the document base')
                reference = self._uri(self._document, raw.FPDFLink_GetAction(raw.FPDFAnnot_GetLink(annotation)))
                if not reference.endswith(b'.'):
                    raise RuntimeError('PDFium could not resolve the reference used to read the document base')
                return reference[:-1]
            finally:
                if annotation:
                    raw.FPDFPage_CloseAnnot(annotation)

    def _uri(self, base_document, action) -> bytes:
        size = self._raw.FPDFAction_GetURIPath(base_document, action, None, 0)
        if not size:
            return b''
        buffer = ctypes.create_string_buffer(size)
        if self._raw.FPDFAction_GetURIPath(base_document, action, buffer, size) != size:
            raise ValueError('unreadable PDF URI')
        return buffer.raw[:-1]


def _address(data: bytes) -> str:
    text = _decoded(data)
    if _CONTROL.search(text):
        raise ValueError('control in PDF URI')
    return text


def _decoded(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        return data.decode('utf-16')
    if data.startswith(b'\x00'):
        return data.decode('utf-16-be')
    if data[1:2] == b'\x00':
        return data.decode('utf-16-le')
    if data.startswith(codecs.BOM_UTF8):
        return data.decode('utf-8-sig')
    return data.decode('latin-1').translate(_PDF_DOC_ENCODING)
