"""How a web page's bytes are to be decoded, and a stand-in for the NULs its parser cannot keep."""
from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

from daecore.document_extraction.limits import ExtractionRefused
from daecore.text_decoding import decode_text

_HEAD_BYTES = 32768
_PAGE_TAG = re.compile(r'<(?:!doctype\s+html|html|head|body|article|main|section|h[1-6]|p|div|table)\b', re.I)
_DECLARATION = re.compile(r'<meta\b[^>]*charset\s*=|<\?xml[^>]*encoding\s*=', re.I)
_DECLARED_CHARSET = re.compile(
    r'<meta\b[^>]*?charset\s*=\s*["\']?\s*([\w.:-]+)|<\?xml\b[^>]*?encoding\s*=\s*["\']?\s*([\w.:-]+)', re.I)
_CHARACTER_REFERENCE = re.compile(r'&#(?:[xX]([0-9A-Fa-f]{1,6})|([0-9]{1,7}))')


@dataclass(frozen=True, slots=True)
class PageBytes:
    """A page for the parser, its encoding, None to let the parser find it, and the character its NULs became."""

    data: bytes
    encoding: str | None
    stand_in: str | None = None


def page_bytes(data: bytes) -> PageBytes:
    opening = decode_text(data[:_HEAD_BYTES], final=len(data) <= _HEAD_BYTES)
    if not _PAGE_TAG.search(opening.text):
        raise ExtractionRefused('format_mismatch', 'malformed')
    # A byte-order mark names UTF-16 or UTF-32, in either byte order, and the parser reads such a page itself.
    if (opening.encoding or '').startswith(('utf-16', 'utf-32')):
        return PageBytes(data, None)
    # The parser handles declared and legacy encodings.
    encoding = 'utf-8' if not _DECLARATION.search(opening.text) and _is_utf8(data) else None
    return _without_nul(data, opening.text, encoding) if b'\x00' in data else PageBytes(data, encoding)


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode('utf-8')
    except UnicodeDecodeError:
        return False
    return True


def _without_nul(data: bytes, head: str, encoding: str | None) -> PageBytes:
    """The page with each NUL replaced by a private-use character it does not use, which the builder counts as the
    NUL it stands for.

    The HTML parser ends an attribute at a NUL and turns one in text into a space, so a NUL in a link would cut
    every word after it. A page declared UTF-16 or UTF-32 is full of zero bytes and is left to the parser, as is a
    page using every private-use character.
    """
    codec = _declared_codec(head) or encoding or ('utf-8' if _is_utf8(data) else 'latin-1')
    if codec.startswith(('utf-16', 'utf-32')):
        return PageBytes(data, encoding)
    text = data.decode(codec, errors='replace')
    stand_in = _unused_character(text)
    if stand_in is None:
        return PageBytes(data, encoding)
    return PageBytes(text.replace('\x00', stand_in).encode('utf-8'), 'utf-8', stand_in)


def _unused_character(text: str) -> str | None:
    # A character reference the parser expands, such as &#xE000;, names a character too.
    named = {int(hexadecimal, 16) if hexadecimal else int(decimal)
             for hexadecimal, decimal in _CHARACTER_REFERENCE.findall(text)}
    return next((chr(code) for code in range(0xE000, 0xF900) if chr(code) not in text and code not in named), None)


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
