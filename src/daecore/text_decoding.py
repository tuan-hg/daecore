"""Text decoding shared by document readers, memory imports and source quotes."""
from __future__ import annotations

import codecs
from dataclasses import dataclass

# Longest mark first: UTF-32 LE starts with the entire UTF-16 LE mark.
BOM_ENCODINGS = (
    (codecs.BOM_UTF32_LE, 'utf-32-le'), (codecs.BOM_UTF32_BE, 'utf-32-be'),
    (codecs.BOM_UTF16_LE, 'utf-16-le'), (codecs.BOM_UTF16_BE, 'utf-16-be'),
    (codecs.BOM_UTF8, 'utf-8'),
)


@dataclass(frozen=True, slots=True)
class DecodedText:
    """Offsets count Unicode characters from zero in text, before line-end normalization."""

    text: str
    encoding: str | None  # None only when a head is too short to identify its mark.
    replaced_count: int = 0
    first_replacements: tuple[int, ...] = ()


# None of the supported codecs decodes a valid character to a lone surrogate.
# Use one for each decoder error so a literal U+FFFD never enters the loss accounting.
_ERROR_MARK = '\udfff'


def _mark_error(error: UnicodeDecodeError) -> tuple[str, int]:
    return _ERROR_MARK, error.end


codecs.register_error('daecore_text_replacement', _mark_error)


def require_import_text(text: str) -> str:
    """Agent-memory members and their published file must both admit the decoded text."""
    if '\0' in text:
        raise ValueError('NUL characters are not supported')
    return text


def decode_text(raw: bytes, *, strict: bool = False, final: bool = True, keep_bom: bool = False) -> DecodedText:
    """Use the marked encoding, or UTF-8 for unmarked input. An ill-formed
    sequence in that encoding raises in strict mode or produces a replacement.
    A prefix (final=False) may end inside a character. At EOF that tail must be decided.

    keep_bom preserves the signature for document readers that remove it during
    normalization. By default only the text following the signature is returned.
    """
    if not final and any(len(raw) < len(mark) and mark.startswith(raw) for mark, _ in BOM_ENCODINGS):
        return DecodedText('', None)
    mark, encoding = next(((mark, codec) for mark, codec in BOM_ENCODINGS if raw.startswith(mark)), (b'', 'utf-8'))
    data = memoryview(raw)[0 if keep_bom else len(mark):]
    errors = 'strict' if strict else 'daecore_text_replacement'
    text = codecs.getincrementaldecoder(encoding)(errors).decode(data, final=final)
    count = text.count(_ERROR_MARK)
    if not count:
        return DecodedText(text, encoding)

    positions = []
    start = 0
    for _ in range(min(count, 8)):
        position = text.index(_ERROR_MARK, start)
        positions.append(position)
        start = position + 1
    return DecodedText(text.replace(_ERROR_MARK, '\ufffd'), encoding, count, tuple(positions))
