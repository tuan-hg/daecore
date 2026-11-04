"""What a SHA-256 digest looks like wherever one is stored or passed as text."""
from __future__ import annotations

import re

_SHA256 = re.compile(r'[0-9a-f]{64}')


def is_sha256(value: object) -> bool:
    """Whether a value is exactly 64 lowercase hexadecimal characters."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


__all__ = ['is_sha256']
