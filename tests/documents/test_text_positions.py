"""Exact UTF-8 positions with bounded work, including out-of-order lookups."""
from itertools import accumulate

import pytest

from daecore.documents.text import TextPositions, fingerprint, normalize_document_text


def test_normalization_drops_only_a_byte_order_mark_and_carriage_returns() -> None:
    assert normalize_document_text('\ufeff# T\r\nline\rend\n') == '# T\nline\nend\n'
    assert normalize_document_text('a\ufeffb  \t\n') == 'a\ufeffb  \t\n'


def test_support_fingerprints_preserve_spacing_as_well_as_words() -> None:
    assert fingerprint('one two\nthree') != fingerprint('  one   two three\n\n')
    assert fingerprint('one two three') != fingerprint('one two four')


class _MeasuredText(str):
    def __new__(cls, value, encoded):
        instance = super().__new__(cls, value)
        instance.encoded = encoded
        return instance

    def __getitem__(self, key):
        return _MeasuredText(super().__getitem__(key), self.encoded)

    def encode(self, *args, **kwargs):
        self.encoded[0] += len(self)
        return super().encode(*args, **kwargs)


@pytest.mark.parametrize('unit', ['a', 'é🙂', 'a\né🙂\n'])
def test_positions_keep_exact_bytes_without_reencoding_long_prefixes(unit):
    plain = unit * 16_384 + unit[:1]  # Include a partial final UTF-8 checkpoint block.
    encoded = [0]
    text = _MeasuredText(plain, encoded)
    positions = TextPositions(text)
    expected = [0, *accumulate(len(character.encode('utf-8')) for character in plain)]
    assert positions.byte_length == expected[-1]
    offsets = [0, len(plain), *range(0, len(plain), 127)]
    offsets += list(reversed(offsets))
    encoded[0] = 0
    assert [positions.char_to_byte(offset) for offset in offsets] == [expected[offset] for offset in offsets]
    assert [positions.byte_to_char(expected[offset]) for offset in offsets] == offsets
    assert encoded[0] <= len(plain) + 2048 * len(offsets)
    for invalid in (-1, len(plain) + 1):
        with pytest.raises(ValueError, match='outside the text'):
            positions.char_to_byte(invalid)
    for invalid in (-1, positions.byte_length + 1):
        with pytest.raises(ValueError, match='outside the text'):
            positions.byte_to_char(invalid)
    if unit != 'a':
        with pytest.raises(ValueError):
            positions.byte_to_char(expected[plain.index('é')] + 1)


def test_empty_positions_include_the_end():
    positions = TextPositions('')
    assert positions.line_count == 1
    assert positions.char_to_byte(0) == positions.line_char(1) == positions.byte_length == 0
    assert positions.byte_to_char(0) == 0


@pytest.mark.parametrize('text', ['', '\n', '\n\n', 'tail\n', 'é🙂\n\ry\n', '\u2028\f\n'])
def test_line_starts_count_only_lf_and_keep_empty_final_lines(text):
    positions = TextPositions(text)
    expected = [0] + [i + 1 for i, character in enumerate(text) if character == '\n']
    assert positions.line_count == len(expected)
    assert [positions.line_char(i) for i in range(positions.line_count)] == expected
    assert positions.line_char(positions.line_count) == len(text)


def test_line_index_does_not_allocate_another_copy_of_the_document():
    import tracemalloc

    text = ('a' * 256 + '\n') * 20_000
    tracemalloc.start()
    try:
        positions = TextPositions(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert positions.line_count == 20_001
    assert peak < len(text)
