"""A static web page as native units: the headings, blocks, lists and tables of its main region, or of the whole page.

Nothing is rendered or fetched. Notes account for what was left out or read past.
"""
from __future__ import annotations

from lxml import etree

from daecore.document_extraction.limits import ExtractionLimit, ExtractionRefused
from daecore.document_extraction.readers.page_elements import (
    is_entered,
    is_left_out,
    is_walked,
    tag_of,
)
from daecore.document_extraction.readers.page_encoding import PageBytes, page_bytes
from daecore.document_extraction.readers.page_walk import PageWalk, page_address
from daecore.document_extraction.readers.tree_limits import check_tree
from daecore.documents.native.builder import NativeBuilder

# What belongs in a page's head, none of it shown as part of the page.
_HEAD_ELEMENTS = frozenset({'', 'title', 'meta', 'link', 'base', 'style', 'script', 'template', 'noscript', 'noframes',
                            'basefont', 'bgsound'})


def read(data: bytes) -> NativeBuilder:
    page = page_bytes(data)
    root, damaged = _parsed(page)
    _open_body(root)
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


def _open_body(root) -> None:
    """Move what the parser left in an open ``head`` to the start of the body, where a browser shows it.

    A page may leave out ``</head>`` and ``<body>``. A browser then ends the head at the first element that does not
    belong in one, but libxml follows HTML 4 and keeps newer elements, such as ``main``, in the head."""
    head = root.find('head')
    strays = [] if head is None else [element for element in head if tag_of(element) not in _HEAD_ELEMENTS]
    if not strays:
        return
    body = root.find('body')
    if body is None:
        body = etree.SubElement(root, 'body')
    strays[-1].tail = (strays[-1].tail or '') + (body.text or '')
    body.text = None
    body[:0] = strays


def _main_region(root):
    """The page's main region when it marks one the walk reaches: its first such ``main``, else its ``article`` when
    it is the only one, since the articles of a page with several are parts of its content. Else the page."""
    mains = [element for element in root.iter('main') if _is_reached(element)]
    if mains:
        return mains[0]
    # An article inside an article, such as a comment, belongs to the one around it.
    articles = [element for element in root.iter('article')
                if _is_reached(element) and next(element.iterancestors('article'), None) is None]
    return articles[0] if len(articles) == 1 else root


def _is_reached(element) -> bool:
    """Whether the walk reaches an element: it and every element around it are shown, and each element around it is
    read for its structure."""
    return is_walked(element) and all(is_walked(around) and is_entered(around) for around in element.iterancestors())


def _note_left_out(builder: NativeBuilder, root, region) -> None:
    outside = _shown_characters(root) - _shown_characters(region)
    if outside:
        builder.omit('HTML_outside_main_region', extent=outside, measure='characters')
    for element in region.iter():
        if is_left_out(element):
            builder.omit('HTML_nontext_or_hidden_content', measure='elements')


def _shown_characters(element) -> int:
    if not tag_of(element) or is_left_out(element):
        return 0
    return len((element.text or '').strip()) + sum(_shown_characters(child) + len((child.tail or '').strip())
                                                   for child in element)
