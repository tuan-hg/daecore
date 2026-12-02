"""The normalized text every document position and fingerprint refers to.

Indexing keeps one normalized text per text document. Outlines, written links
and citation locators all measure positions in it as UTF-8 byte offsets, so a
range computed when a file is indexed still names the same words when it is
read. The text is exactly what the parser read -- UTF-8 with replacement
characters and universal newlines -- less a leading byte-order mark.

Fingerprints compare the normalized text exactly. Spacing and indentation can
change executable examples and configuration, so they change support too.
Whitespace-tolerant matching is only for locating text, never judging it unchanged.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right

RESOLVER_CONTRACT_VERSION = 8
"""Version of the document rules: text normalization, byte positions, outline,
slug and anchor rules, fingerprints, how a citation is judged, written-link
extraction and link resolution. A change rebuilds derived document data; stored
citations are never rewritten."""

_BYTE_ORDER_MARK = '\ufeff'
_WHITESPACE_RUN = re.compile(r'\s+')
_POSITION_BLOCK_CHARS = 1024


def normalize_document_text(text: str, *, strip_bom: bool = True) -> str:
    """Fold line endings to LF. Strip a signature unless decoding already consumed it."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text[1:] if strip_bom and text.startswith(_BYTE_ORDER_MARK) else text


def document_words(text: str) -> str:
    """A span's words: whitespace runs collapsed to one space, ends trimmed."""
    return _WHITESPACE_RUN.sub(' ', text).strip()


def fingerprint(text: str, generated: tuple[tuple[int, int], ...] = ()) -> bytes:
    """The 32-byte digest of an already-normalized text span, including spacing. ``generated`` gives the character
    ranges inside the span that its decoder wrote, in order: the same words written by the author or by the decoder
    are two texts. A span with none has the digest of its text alone; the lines are encoded after a byte UTF-8 never
    writes, so no text can spell them."""
    if not generated:
        return hashlib.sha256(text.encode('utf-8')).digest()
    lines = ','.join(f'{start}-{end}' for start, end in generated)
    return hashlib.sha256(b'\xffdecoder-lines ' + lines.encode() + b'\n' + text.encode('utf-8')).digest()


def word_fingerprint(text: str) -> bytes:
    """A tolerant heading-location hint; never evidence that support is unchanged."""
    return hashlib.sha256(b'document-words\n' + document_words(text).encode('utf-8')).digest()


class TextPositions:
    """Line starts and bounded UTF-8 offset lookups for one normalized text.

    Lines end only at LF, the one line ending a normalized text has; Python's
    ``splitlines`` would also break at form feeds and Unicode separators that a
    Markdown parser treats as ordinary characters.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self._char_starts = [0, *(match.end() for match in re.finditer('\n', text))]
        self.char_length = len(text)
        self._ascii = text.isascii()
        self._byte_blocks = [0]
        if not self._ascii:
            # Sparse checkpoints also bound backward and overlapping lookups;
            # a last-position cache alone would rescan their whole line.
            for start in range(0, len(text), _POSITION_BLOCK_CHARS):
                self._byte_blocks.append(
                    self._byte_blocks[-1] + len(text[start:start + _POSITION_BLOCK_CHARS].encode('utf-8')),
                )
        self.byte_length = self.char_length if self._ascii else self._byte_blocks[-1]

    @property
    def line_count(self) -> int:
        return len(self._char_starts)

    def line_char(self, line: int) -> int:
        """Character offset where a zero-based line starts; past the end is the end."""
        if line >= len(self._char_starts):
            return self.char_length
        return self._char_starts[line]

    def char_line(self, offset: int) -> int:
        """Physical line containing a document character or its end boundary."""
        if not 0 <= offset <= self.char_length:
            raise ValueError('character offset lies outside the text')
        return bisect_right(self._char_starts, offset) - 1

    def paragraph_lines(self, first: int = 0, end: int | None = None):
        """Half-open line ranges of contiguous nonblank paragraphs inside the requested lines."""
        end = self.line_count if end is None else end
        start = None
        for line in range(first, end):
            if self.text[self.line_char(line):self.line_char(line + 1)].strip():
                if start is None:
                    start = line
            elif start is not None:
                yield start, line
                start = None
        if start is not None:
            yield start, end

    def char_to_byte(self, offset: int) -> int:
        """UTF-8 byte offset of a character offset."""
        if offset < 0 or offset > self.char_length:
            raise ValueError('character offset lies outside the text')
        if self._ascii:
            return offset
        block = offset // _POSITION_BLOCK_CHARS
        start = block * _POSITION_BLOCK_CHARS
        return self._byte_blocks[block] + len(self.text[start:offset].encode('utf-8'))

    def byte_to_char(self, offset: int) -> int:
        """Character position of a UTF-8 boundary, decoding at most one block."""
        if offset < 0 or offset > self.byte_length:
            raise ValueError('byte offset lies outside the text')
        if self._ascii:
            return offset
        if offset == self.byte_length:
            return self.char_length
        block = bisect_right(self._byte_blocks, offset) - 1
        start = block * _POSITION_BLOCK_CHARS
        raw = self.text[start:start + _POSITION_BLOCK_CHARS].encode('utf-8')
        return start + len(raw[:offset - self._byte_blocks[block]].decode('utf-8'))


__all__ = [
    'RESOLVER_CONTRACT_VERSION',
    'TextPositions',
    'document_words',
    'fingerprint',
    'normalize_document_text',
]
