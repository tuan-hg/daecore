"""Canonical JSON and scalar validators shared by sealed records."""

from __future__ import annotations

import json
from typing import Any


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def is_lower_hex(value: object, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and value == value.lower()
        and all(char in "0123456789abcdef" for char in value)
    )


def is_unicode_scalar_text(value: object) -> bool:
    """Return whether a value can be represented as canonical UTF-8 JSON."""
    return isinstance(value, str) and all(not 0xD800 <= ord(char) <= 0xDFFF for char in value)


__all__ = [
    "canonical_json_bytes",
    "is_lower_hex",
    "is_unicode_scalar_text",
]
