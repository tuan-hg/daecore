"""Complete parser units, retained independently of search chunk geometry."""
from __future__ import annotations

import hashlib
import json


def literal_record_text(text: str, start: int, end: int) -> str:
    """Keep a located line or block verbatim, removing only its final normalized line ending."""
    if end > start and text[end - 1] == '\n':
        end -= 1
    return text[start:end]


def _validate(units):
    if (not isinstance(units, tuple) or not units
            or any(not isinstance(text, str) or not text for text in units)):
        raise ValueError('a record document requires every complete nonempty parser unit')


def encode_record_units(units: tuple[str, ...]) -> bytes:
    _validate(units)
    return json.dumps({'units': units}, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def record_text(units: tuple[str, ...]) -> str:
    """A records file's text: its units in parser order, a blank line apart."""
    return '\n\n'.join(units)


def decode_record_units(data: bytes | str) -> tuple[str, ...]:
    value = json.loads(data)
    if not isinstance(value, dict) or set(value) != {'units'} or not isinstance(value['units'], list):
        raise ValueError('invalid or unsupported record dependency text')
    units = tuple(value['units'])
    _validate(units)
    return units


def record_dependency_texts(document_id: str, units: tuple[str, ...]):
    """Stable units shared by source proofs and retained index reads."""
    for ordinal, text in enumerate(units):
        yield f'{document_id}/record/{ordinal}', hashlib.sha256(text.encode('utf-8')).hexdigest(), text


def text_dependency_texts(document_id: str, text: str, links) -> tuple[tuple[str, str, str], ...]:
    """A text document's units for a dependency proof: its text, and the targets of written links its text does not
    hold. A native document's hyperlink keeps its destination outside the text, yet a memory it links to depends on
    it as much as one the text names."""
    units = [(document_id, hashlib.sha256(text.encode('utf-8')).hexdigest(), text)]
    targets = '\n'.join(dict.fromkeys(link.target for link in links if link.target and link.target not in text))
    if targets:
        units.append((f'{document_id}/links', hashlib.sha256(targets.encode('utf-8')).hexdigest(), targets))
    return tuple(units)


def document_dependency_texts(document):
    """A parsed document's complete units for a dependency proof, as an index that stores it reads them back: unit
    ID, document ID, format, digest, text."""
    if document.outline is None:
        units = record_dependency_texts(document.id, document.record_units)
    else:
        units = text_dependency_texts(document.id, document.outline.text, document.outline.links)
    for identity, digest, text in units:
        yield identity, document.id, document.format, digest, text
