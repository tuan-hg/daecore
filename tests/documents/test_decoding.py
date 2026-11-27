"""Exact text, decoding loss and the distinction between a prefix and EOF."""
import pytest

from tests._helpers.text_decoding import MARKED_ENCODINGS, TEXT_CASES


@pytest.mark.parametrize('case', TEXT_CASES, ids=lambda case: case.name)
def test_decoded_file_accounts_only_for_losses_in_its_own_text(case):
    from daecore.text_decoding import decode_text

    result = decode_text(case.raw)
    assert result.text == case.text
    assert result.encoding == case.encoding
    assert result.replaced_count == len(case.replaced)
    assert result.first_replacements == case.replaced
    if case.replaced:
        with pytest.raises(UnicodeDecodeError):
            decode_text(case.raw, strict=True)
    else:
        assert decode_text(case.raw, strict=True) == result


@pytest.mark.parametrize('mark,encoding,last', [
    (b'', 'utf-8', 'é'), *((mark, encoding, '🧭') for mark, encoding in MARKED_ENCODINGS),
])
def test_head_defers_an_incomplete_character_but_eof_decides_it(encoding, mark, last):
    from daecore.text_decoding import decode_text

    raw = mark + ('A' + last).encode(encoding)
    for missing in range(1, len(last.encode(encoding))):
        for strict in (True, False):
            head = decode_text(raw[:-missing], strict=strict, final=False)
            assert (head.text, head.encoding, head.replaced_count) == ('A', encoding, 0)
        with pytest.raises(UnicodeDecodeError):
            decode_text(raw[:-missing], strict=True)
    assert decode_text(raw).text == 'A' + last


@pytest.mark.parametrize('mark,encoding', MARKED_ENCODINGS)
def test_damaged_marked_head_counts_the_interior_error_and_defers_its_tail(mark, encoding):
    from daecore.text_decoding import decode_text

    raw = mark + 'A\ud800é🧭'.encode(encoding, errors='surrogatepass')[:-1]
    head = decode_text(raw, final=False)
    assert (head.text, head.encoding, head.replaced_count, head.first_replacements) == ('A�é', encoding, 1, (1,))
    whole = decode_text(raw)
    assert (whole.text, whole.replaced_count, whole.first_replacements) == ('A�é�', 2, (1, 3))
    with pytest.raises(UnicodeDecodeError):
        decode_text(raw, strict=True, final=False)


def test_head_at_16_kib_reports_an_interior_error_and_defers_the_split_tail():
    from daecore.text_decoding import decode_text

    raw = b'\xff' + b'a' * (16 * 1024 - 2) + '🧭'.encode()
    head = decode_text(raw[:16 * 1024], final=False)
    assert head.text == '�' + 'a' * (16 * 1024 - 2)
    assert (head.replaced_count, head.first_replacements) == (1, (0,))
    assert decode_text(raw).text == head.text + '🧭'
    assert decode_text(raw[:16 * 1024]).first_replacements == (0, 16383)


def test_replacement_count_continues_after_the_first_eight_positions():
    from daecore.text_decoding import decode_text

    result = decode_text(b'\xef\xbb\xbf' + b'X\xff' * 10)
    assert result.text == 'X�' * 10
    assert result.replaced_count == 10
    assert result.first_replacements == (1, 3, 5, 7, 9, 11, 13, 15)


@pytest.mark.parametrize('prefix', [b'\xff', b'\xff\xfe\0', b'\0\0\xfe', b'\xef\xbb'])
def test_head_inside_a_possible_mark_waits_for_its_encoding(prefix):
    from daecore.text_decoding import decode_text

    head = decode_text(prefix, strict=True, final=False)
    assert (head.text, head.encoding, head.replaced_count, head.first_replacements) == ('', None, 0, ())
