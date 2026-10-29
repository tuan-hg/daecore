"""Complete parser units, retained independently of search chunk geometry."""
from __future__ import annotations

import hashlib
import json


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
    """Stable units shared by frozen source proofs and retained index reads."""
    for ordinal, text in enumerate(units):
        yield f'{document_id}/record/{ordinal}', hashlib.sha256(text.encode('utf-8')).hexdigest(), text
