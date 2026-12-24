"""A static web page as native units: the headings, blocks, lists and tables of its main region, or of the whole page.

Nothing is rendered or fetched. Notes account for what was left out or read past.
"""
from __future__ import annotations

from lxml import etree

from daecore.document_extraction.limits import ExtractionLimit, ExtractionRefused
from daecore.document_extraction.readers.page_elements import is_entered, is_left_out, is_walked
from daecore.document_extraction.readers.page_encoding import PageBytes, page_bytes
from daecore.document_extraction.readers.page_walk import PageWalk, page_address
from daecore.document_extraction.readers.tree_limits import check_tree
from daecore.documents.native.builder import NativeBuilder


def read(data: bytes) -> NativeBuilder:
    page = page_bytes(data)
    root, damaged = _parsed(page)
    builder = NativeBuilder('html', stand_in=page.stand_in)
    if damaged:
        builder.recover('HTML_markup_errors')
    region = _main_region(root)
    _note_left_out(builder, root, region)
    base = next((element.get('href') for element in root.iter('base') if element.get('href') is not None), '')
    PageWalk(builder, page_address(base), region).walk(root)
    return builder


def _parsed(page: PageBytes):
    """The page's tree, and whether the parser read past damage in it."""
    parser = etree.HTMLParser(encoding=page.encoding, no_network=True, recover=True, huge_tree=False,
                              remove_comments=True)
    root = etree.fromstring(page.data, parser)
    if any('Excessive depth' in error.message or 'Resource limit exceeded' in error.message
           for error in parser.error_log):
        raise ExtractionLimit('HTML parser resource limit exceeded')
    if root is None:
        raise ExtractionRefused('malformed_HTML', 'malformed')
    check_tree(root)
    # libxml's HTML4 parser reports valid HTML5 elements as unknown tags; any other error is damage it read past.
    return root, any(error.level >= 2 and error.type_name != 'HTML_UNKNOWN_TAG' for error in parser.error_log)


def _main_region(root):
    """The page's main region when it marks one the walk reaches: its first such ``main``, else its first such
    ``article``; else the page. The walk reaches an element when it and every element around it are shown, and
    each element around it is read for its structure."""
    for tag in ('main', 'article'):
        for element in root.iter(tag):
            if is_walked(element) and all(is_walked(around) and is_entered(around)
                                          for around in element.iterancestors()):
                return element
    return root


def _note_left_out(builder: NativeBuilder, root, region) -> None:
    if region is not root:
        builder.omit('HTML_outside_main_region', extent=max(0, _characters(root) - _characters(region)),
                     measure='characters')
    for element in region.iter():
        if is_left_out(element):
            builder.omit('HTML_nontext_or_hidden_content', measure='elements')


def _characters(element) -> int:
    return sum(len(text.strip()) for text in element.itertext())
