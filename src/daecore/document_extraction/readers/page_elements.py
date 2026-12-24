"""How a web page's elements are read: which are left out, which give the page its structure and which hold words."""
from __future__ import annotations

import re

SKIPPED = frozenset({'script', 'style', 'template', 'iframe', 'object', 'embed', 'svg', 'canvas', 'input', 'img'})
# The elements read whole, and the kind of unit each becomes.
BLOCKS = {'p': 'paragraph', 'li': 'list item', 'pre': 'code', 'blockquote': 'paragraph',
          'dt': 'paragraph', 'dd': 'paragraph', 'td': 'paragraph', 'th': 'paragraph'}
_CONTAINERS = frozenset({'div', 'section', 'article', 'header', 'footer', 'nav', 'main', 'aside', 'ul', 'ol', 'dl', 'table',
                         'center', 'dialog', 'menu', 'search'})
HEADINGS = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')
# An element holding any of these, such as a figure or a details element around a heading, is read for its structure.
_STRUCTURE = (*BLOCKS, *_CONTAINERS, *HEADINGS)
# Elements whose words stand apart from the words around them when an element is read as one line of text: those a
# browser without stylesheets starts on a line of their own, and the controls it draws as boxes.
APART = frozenset(_STRUCTURE) | {'tr', 'caption', 'details', 'summary', 'figure', 'figcaption', 'form', 'fieldset',
                                 'legend', 'address', 'hgroup', 'title', 'hr', 'optgroup', 'option', 'select', 'button',
                                 'textarea'}


def tag_of(element) -> str:
    """An element's name in lower case; empty for a processing instruction."""
    return element.tag.lower() if isinstance(element.tag, str) else ''


def is_hidden(element) -> bool:
    style = re.sub(r'\s', '', element.get('style', '')).lower()
    return ('hidden' in element.attrib or element.get('aria-hidden', '').lower() == 'true'
            or 'display:none' in style or 'visibility:hidden' in style)


def is_left_out(element) -> bool:
    return tag_of(element) in SKIPPED or is_hidden(element)


def is_structural(element) -> bool:
    """Whether the walk reads an element for its structure: a block, a container or a heading, or one holding any
    of them. A page's head is not: its title is one line, whatever else the head holds."""
    tag = tag_of(element)
    return tag in _STRUCTURE or (tag != 'head' and _holds(element, _STRUCTURE))


def is_entered(element) -> bool:
    """Whether the walk reads an element's children for their structure: anything but a heading, a table or a
    block holding no heading, which are read whole."""
    tag = tag_of(element)
    if tag in BLOCKS:
        return _holds(element, HEADINGS)
    return tag != 'table' and tag not in HEADINGS


def is_walked(element) -> bool:
    """Whether the walk meets an element at all: it is shown, and is not skipped content."""
    return tag_of(element) not in {'', 'head'} and not is_left_out(element)


def _holds(element, tags) -> bool:
    return next(element.iterdescendants(*tags), None) is not None
