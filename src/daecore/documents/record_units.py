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


def document_dependency_texts(document):
    """A parsed document's complete units for a dependency proof, as an index that stores it reads them back: unit
    ID, document ID, format, digest, text."""
    if document.outline is None:
        units = record_dependency_texts(document.id, document.record_units)
    else:
        text = document.outline.text
        units = ((document.id, hashlib.sha256(text.encode('utf-8')).hexdigest(), text),)
    for identity, digest, text in units:
        yield identity, document.id, document.format, digest, text
