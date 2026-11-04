"""What counts as a stored SHA-256 digest, the same everywhere one is read."""
from __future__ import annotations

import pytest

from daecore.digests import is_sha256

DIGEST = 'a1' * 32
NEAR_MISSES = {
    'uppercase': DIGEST.upper(),
    'mixed case': 'aA' * 32,
    'hex prefix': '0x' + 'a' * 62,
    'sign': '+' + 'a' * 63,
    'separator': 'a' * 30 + '_' + 'a' * 33,
    'leading space': ' ' + 'a' * 63,
    'newline inside the length': 'a' * 63 + '\n',
    'newline past the length': DIGEST + '\n',
    'other digits': '٣' * 64,
    'short': 'a' * 63,
    'long': 'a' * 65,
    'empty': '',
    'bytes': DIGEST.encode(),
    'none': None,
    'number': 64,
}


def test_exactly_64_lowercase_hexadecimal_characters_are_a_digest():
    assert is_sha256(DIGEST)


@pytest.mark.parametrize('value', NEAR_MISSES.values(), ids=NEAR_MISSES)
def test_anything_else_is_not(value):
    assert not is_sha256(value)
