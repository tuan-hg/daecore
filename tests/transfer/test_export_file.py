"""The export file container and its code: what opens it, and what it refuses."""
from __future__ import annotations

import base64
import hashlib
import io
import struct
import time

import pytest

from daecore.transfer import export_file
from daecore.transfer._eff_wordlist import WORDS
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.export_file import (
    HEADER_BYTES,
    CodeEntryError,
    ExportCode,
    ExportFileReader,
    ExportFileWriter,
    KdfCost,
    parse_code,
)

# Light enough for tests; the header records it, and the reader derives with it.
CHEAP = KdfCost(memory_kib=64, iterations=1, lanes=1)
SMALL_CHUNK = 1024
CODE_TEXT = 'abacus abdomen abdominal abide abiding ability'

# Written once by version 2 with CHEAP, SMALL_CHUNK and CODE_TEXT over GOLDEN_PLAINTEXT. Reading
# it back proves an importer still opens files written before any later change to this module.
GOLDEN_PLAINTEXT = bytes(index % 251 for index in range(1500))
GOLDEN_FILE = base64.b64decode(
    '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'
)


def _write(plaintext: bytes, *, code: ExportCode | None = None, pieces: int = 1) -> bytes:
    stream = io.BytesIO()
    writer = ExportFileWriter(stream, code or parse_code(CODE_TEXT), cost=CHEAP, chunk_bytes=SMALL_CHUNK)
    step = max(1, len(plaintext) // pieces)
    for start in range(0, len(plaintext), step):
        writer.write(plaintext[start:start + step])
    writer.finish()
    return stream.getvalue()


def _read(data: bytes, code_text: str = CODE_TEXT) -> bytes:
    reader = ExportFileReader(io.BytesIO(data))
    reader.unlock(parse_code(code_text))
    return b''.join(reader.plaintext())


def _refusal(data: bytes, code_text: str = CODE_TEXT) -> str:
    with pytest.raises(TransferRefusal) as caught:
        _read(data, code_text)
    return caught.value.code


def _chunks(data: bytes) -> list[bytes]:
    body = data[HEADER_BYTES:]
    size = SMALL_CHUNK + 16
    return [body[start:start + size] for start in range(0, len(body), size)]


def test_golden_file_still_opens():
    assert _read(GOLDEN_FILE) == GOLDEN_PLAINTEXT


def test_format_one_header_is_refused_before_code_entry():
    with pytest.raises(TransferRefusal) as caught:
        ExportFileReader(io.BytesIO(GOLDEN_FILE[:8] + struct.pack('>H', 1) + GOLDEN_FILE[10:]))
    assert caught.value.code == 'export_file_unrecognized'


def test_progress_counts_encrypted_bytes_after_each_chunk_is_written_and_consumed():
    from itertools import accumulate

    stream = io.BytesIO()
    code = parse_code(CODE_TEXT)
    written = []
    writer = ExportFileWriter(stream, code, cost=CHEAP, chunk_bytes=SMALL_CHUNK, on_bytes=written.append)
    body = b'x' * (2 * SMALL_CHUNK + 17)
    writer.write(body)
    writer.finish()
    offsets = list(accumulate([HEADER_BYTES, *(len(chunk) for chunk in _chunks(stream.getvalue()))]))
    assert len(offsets) == 4 and offsets == written

    stream.seek(0)
    checked = []
    reader = ExportFileReader(stream, on_bytes=checked.append)
    reader.unlock(code)
    chunks = reader.plaintext()
    assert next(chunks) == body[:SMALL_CHUNK]
    assert not checked and reader.checked_bytes == HEADER_BYTES
    assert b''.join(chunks) == body[SMALL_CHUNK:]
    assert checked == offsets[1:] and reader.checked_bytes == len(stream.getvalue())


@pytest.mark.parametrize('size', [0, 1, SMALL_CHUNK - 1, SMALL_CHUNK, SMALL_CHUNK + 1, 3 * SMALL_CHUNK, 5000])
def test_any_length_round_trips_in_any_write_pattern(size):
    plaintext = bytes(range(256)) * (size // 256) + bytes(range(size % 256))
    for pieces in (1, 3, 7):
        assert _read(_write(plaintext, pieces=pieces)) == plaintext


def _payload_key(data: bytes, code_text: str = CODE_TEXT) -> bytes:
    """Unwrap a file's payload key from the format alone: Argon2id over the hyphen-joined code."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    header = export_file.read_header(io.BytesIO(data))
    code_key = Argon2id(
        salt=header.salt, length=32, iterations=header.cost.iterations, lanes=header.cost.lanes,
        memory_cost=header.cost.memory_kib,
    ).derive(parse_code(code_text).reveal().encode('ascii'))
    return AESGCM(code_key).decrypt(header.wrap_nonce, header.wrapped_key, data[:39])


def test_every_file_gets_its_own_salt_key_and_nonces():
    first, second = _write(b'same memories'), _write(b'same memories')
    assert first[:23] == second[:23]  # format, version and key settings
    for name, start, end in (('salt', 23, 39), ('key nonce', 87, 99), ('chunk nonce', 99, 106)):
        assert first[start:end] != second[start:end], name
    # Reusing the payload key with a reused chunk nonce would expose the XOR of two plaintexts.
    assert _payload_key(first) != _payload_key(second)
    assert b'same memories' not in first


def test_wrong_code_is_refused_as_wrong_code():
    assert _refusal(_write(b'payload'), 'abacus abdomen abdominal abide abiding able') == 'export_code_wrong'


@pytest.mark.parametrize('offset', [
    14,     # memory cost, low byte (bytes 11-14)
    18,     # passes, low byte (15-18)
    23,     # salt (23-38)
    60,     # sealed payload key (39-86)
    90,     # its nonce (87-98)
])
def test_changing_the_sealed_header_fields_stops_the_code_opening_it(offset):
    data = bytearray(_write(b'payload'))
    data[offset] ^= 0x01
    # A change to the settings may also push them out of bounds; either way nothing opens.
    assert _refusal(bytes(data)) in {'export_code_wrong', 'export_file_invalid'}


@pytest.mark.parametrize('offset', [
    99,     # chunk nonce prefix (99-105)
    105,
    109,    # chunk size, low byte (106-109): still in bounds, so the body must fail
])
def test_changing_the_rest_of_the_header_fails_the_body(offset):
    data = bytearray(_write(b'payload' * 400))
    data[offset] ^= 0x01
    assert _refusal(bytes(data)) in {'export_file_damaged', 'export_file_invalid'}


def test_a_changed_body_byte_is_refused():
    data = bytearray(_write(b'payload' * 400))
    data[HEADER_BYTES + SMALL_CHUNK + 20] ^= 0x01
    assert _refusal(bytes(data)) == 'export_file_damaged'


def test_reordered_chunks_are_refused():
    data = _write(bytes(3 * SMALL_CHUNK + 10))
    chunks = _chunks(data)
    swapped = data[:HEADER_BYTES] + chunks[1] + chunks[0] + b''.join(chunks[2:])
    assert _refusal(swapped) == 'export_file_damaged'


@pytest.mark.parametrize('keep', ['all_but_last_chunk', 'mid_chunk', 'header_only', 'half_header'])
def test_a_truncated_file_is_refused(keep):
    data = _write(bytes(3 * SMALL_CHUNK + 10))
    chunks = _chunks(data)
    cut = {
        'all_but_last_chunk': data[:HEADER_BYTES] + b''.join(chunks[:-1]),
        'mid_chunk': data[:HEADER_BYTES + SMALL_CHUNK + 100],
        'header_only': data[:HEADER_BYTES],
        'half_header': data[:HEADER_BYTES // 2],
    }[keep]
    assert _refusal(cut) == 'export_file_damaged'


def test_an_extended_file_is_refused():
    data = _write(bytes(SMALL_CHUNK + 10))
    assert _refusal(data + _chunks(data)[-1]) == 'export_file_damaged'
    assert _refusal(data + b'\x00' * 40) == 'export_file_damaged'


def test_a_header_from_another_file_does_not_open_this_body():
    first, second = _write(bytes(2 * SMALL_CHUNK)), _write(bytes(2 * SMALL_CHUNK))
    assert _refusal(first[:HEADER_BYTES] + second[HEADER_BYTES:]) == 'export_file_damaged'


@pytest.mark.parametrize('field, value', [
    ('memory_kib', export_file.MAX_KDF_MEMORY_KIB + 1),
    ('memory_kib', 2**32 - 1),
    ('iterations', export_file.MAX_KDF_ITERATIONS + 1),
    ('iterations', 0),
    ('lanes', export_file.MAX_KDF_LANES + 1),
    ('lanes', 0),
    ('memory_kib', 7),          # below Argon2's eight blocks per lane
    ('chunk_bytes', export_file.MAX_CHUNK_BYTES + 1),
    ('chunk_bytes', 0),
])
def test_out_of_bound_header_values_are_refused_before_any_derivation(field, value):
    data = bytearray(_write(b'payload'))
    offset = {'memory_kib': 11, 'iterations': 15, 'lanes': 19, 'chunk_bytes': 106}[field]
    data[offset:offset + 4] = struct.pack('>I', value)
    started = time.perf_counter()
    with pytest.raises(TransferRefusal) as caught:
        ExportFileReader(io.BytesIO(bytes(data)))
    assert caught.value.code == 'export_file_invalid'
    # A derivation at the hostile setting would take far longer or exhaust memory.
    assert time.perf_counter() - started < 1.0


def test_a_newer_file_asks_for_an_update():
    data = bytearray(_write(b'payload'))
    data[8:10] = struct.pack('>H', export_file.EXPORT_FILE_VERSION + 1)
    with pytest.raises(TransferRefusal) as caught:
        ExportFileReader(io.BytesIO(bytes(data)))
    assert caught.value.code == 'export_file_newer'
    assert caught.value.repair == 'daecore update'


@pytest.mark.parametrize('data', [b'', b'DAECORE', b'PK\x03\x04' + bytes(200), b'DAECOREX\x00\x00' + bytes(200)])
def test_other_files_are_not_export_files(data):
    with pytest.raises(TransferRefusal) as caught:
        ExportFileReader(io.BytesIO(data))
    assert caught.value.code == 'export_file_unrecognized'


def test_a_locked_reader_yields_nothing():
    reader = ExportFileReader(io.BytesIO(_write(b'payload')))
    with pytest.raises(ValueError):
        next(reader.plaintext())


@pytest.mark.parametrize('typed', [
    CODE_TEXT,
    CODE_TEXT.upper(),
    '  abacus-abdomen-abdominal-abide-abiding-ability  ',
    'abacus, abdomen, abdominal, abide, abiding, ability',
    'Abacus\tabdomen ,- abdominal\nabide  abiding,ability',
])
def test_code_entry_accepts_case_and_separators(typed):
    assert parse_code(typed).reveal() == 'abacus-abdomen-abdominal-abide-abiding-ability'


def test_code_entry_names_the_first_unknown_word_by_position():
    with pytest.raises(CodeEntryError, match="word 3 isn't in the code list"):
        parse_code('abacus abdomen abdominl abide abiding ability')


@pytest.mark.parametrize('typed, count', [('abacus abdomen abdominal abide abiding', 5),
                                          (CODE_TEXT + ' able', 7), ('', 0)])
def test_code_entry_counts_the_words(typed, count):
    with pytest.raises(CodeEntryError, match=f'6 words; {count} were entered'):
        parse_code(typed)


def test_an_unknown_word_never_appears_in_the_message():
    with pytest.raises(CodeEntryError) as caught:
        parse_code('abacus abdomen zzsecretzz abide abiding ability')
    assert 'zzsecretzz' not in str(caught.value)


def test_generated_codes_draw_widely_from_the_list():
    # 50 codes are 300 draws from 7,772 words: a repeat code, or fewer than 250 distinct words,
    # is astronomically unlikely from a uniform draw and certain from a broken one.
    codes = [ExportCode.generate().reveal() for _ in range(50)]
    assert len(set(codes)) == 50
    assert len({word for code in codes for word in code.split('-')}) >= 250


def test_a_generated_code_round_trips_and_never_prints():
    code = ExportCode.generate()
    words = code.reveal().split('-')
    assert len(words) == 6 and all(word in WORDS for word in words)
    assert parse_code(code.reveal()).reveal() == code.reveal()
    for shown in (str(code), repr(code), f'{code}', str([code])):
        assert not any(word in shown for word in words)


def test_the_vendored_wordlist_is_the_recorded_list():
    # EFF's large list without its four hyphenated entries; the module docstring names the source.
    assert len(WORDS) == 7772 == len(set(WORDS))
    assert all(word.isascii() and word.isalpha() and word.islower() for word in WORDS)
    assert hashlib.sha256('\n'.join(WORDS).encode('ascii')).hexdigest() == (
        '76e3348ad957cad7d9c5c68873e89410ed998c19f4956367ab52d9aec4eee884'
    )


def test_the_default_cost_is_within_the_bounds_an_importer_accepts():
    assert export_file.DEFAULT_KDF_COST.within_bounds()
