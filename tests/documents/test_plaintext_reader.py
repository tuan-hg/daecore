"""Source locations and retained records for plain text, logs and declared prose."""
import json
from hashlib import sha256
from pathlib import Path

import pytest

from daecore.document_formats import CONVENTION_DOCUMENT_SUFFIXES
from daecore.documents.csv_reader import read_csv
from daecore.documents.fidelity import check_completeness
from daecore.documents.json_reader import read_json
from daecore.documents.locators import locate_records_file, read_locator
from daecore.documents.markdown_reader import read_declared_prose, read_markdown
from daecore.documents.markup_reader import read_markup
from daecore.documents.plaintext_reader import read_plaintext
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import (
    decode_record_units,
    encode_record_units,
    record_dependency_texts,
)

FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
MANIFEST = json.loads((FIDELITY / 'manifest.json').read_bytes())
CASES = [case for case in MANIFEST['cases'] if Path(case['input']).suffix in {'.txt', '.log', '.texinfo'}]


@pytest.mark.parametrize('case', CASES, ids=[case['id'] for case in CASES])
def test_plaintext_log_and_declared_prose_fidelity(case):
    path = FIDELITY / case['input']
    reader = read_declared_prose if path.suffix == '.texinfo' else read_plaintext
    check_completeness(reader(path.read_bytes(), path.name, case['options']), case)


@pytest.mark.parametrize('packing', MANIFEST['record_packings'])
def test_log_proofs_match_the_stored_record_codec_at_either_packing(packing):
    case = next(c for c in CASES if c['id'] == 'repeated-log')
    path = FIDELITY / case['input']
    result = read_plaintext(path.read_bytes(), path.name, packing)
    expected = [(f'press/record/{i}', sha256(text.encode()).hexdigest(), text)
                for i, text in enumerate(case['retained_units'])]
    stored = decode_record_units(encode_record_units(result.retained_units))
    assert list(record_dependency_texts('press', result.retained_units)) == expected
    assert list(record_dependency_texts('press', stored)) == expected
    assert [(u.location.record_ordinal, u.location.lines) for u in result.units] == [
        (0, (0, 1)), (1, (2, 3)), (2, (3, 4))]


def test_log_preserves_whitespace_and_locates_blank_separators_in_the_capture():
    raw = b'\r\n  tag \t\r\n \t\r\n  tag \t\r\n\r\nlast  \t'
    result = read_plaintext(raw, 'events.LOG')
    assert tuple(result.retained_units) == ('  tag \t', '  tag \t', 'last  \t')
    assert result.document.input_digest == sha256(raw).digest()
    assert [(u.kind, u.location.lines, u.location.record_ordinal) for u in result.units] == [
        ('line', (1, 2), 0), ('line', (3, 4), 1), ('line', (5, 6), 2)]
    first, second, last = result.units
    assert result.units[-1] == last and tuple(result.units[1:]) == (second, last)
    assert [(u.span.start, u.span.end) for u in result.units] == [(1, 9), (12, 20), (21, 28)]
    gaps = [(0, first.span.start), (first.span.end, second.span.start), (second.span.end, last.span.start)]
    raw_gaps = [result.document.map_range(TextRange('document', lo, hi), 'raw').exact for lo, hi in gaps]
    assert [raw[g.start:g.end] for g in raw_gaps] == [b'\r\n', b' \t\r\n', b'\r\n']


@pytest.mark.parametrize('raw', [b'open\n', b'open\n\n  closed\nopen\n'])
def test_log_units_have_the_value_of_their_ordered_tuple(raw):
    units = read_plaintext(raw, 'press.log').units
    replay = read_plaintext(raw, 'press.log').units
    expected = tuple(units)
    assert units == replay and units == expected and expected == units
    assert hash(units) == hash(replay) == hash(expected)
    assert repr(units) == repr(replay) == repr(expected)
    assert units != expected[:-1] and expected[:-1] != units
    shifted = read_plaintext(b'\n' + raw, 'press.log').units
    assert units != shifted and units != tuple(shifted)


@pytest.mark.parametrize('name', ['press.log', 'press.txt'])
def test_independent_reads_compare_by_capture_even_after_a_raw_lookup(name):
    raw = b'open\r\n\r\n  closed\r\nopen\r\n'
    first = read_plaintext(raw, name)
    replay = read_plaintext(raw, name)
    before = hash(first)
    assert first.document.map_range(first.units[0].span, 'raw').exact == TextRange('raw', 0, 6)
    assert first == replay
    assert hash(first) == hash(replay) == before
    assert repr(first) == repr(replay)
    assert first != read_plaintext(raw.replace(b'\r\n', b'\n'), name)


@pytest.mark.parametrize('packing', MANIFEST['record_packings'])
def test_one_long_log_line_keeps_one_identity_and_its_trailing_separator(packing):
    line = ' '.join(f'item {i}' for i in range(300))
    result = read_plaintext((line + '\r\n \t\r\n').encode(), 'events.log', packing)
    unit, = result.units
    assert result.retained_units == (line,)
    assert (unit.location.lines, unit.location.record_ordinal) == ((0, 1), 0)
    assert result.document.text[unit.span.end:] == ' \t\n'


@pytest.mark.parametrize('raw', [b'', b'\n\n', ' \t\r\n\r\u00a0'.encode('utf-16')])
def test_blank_log_has_no_record_or_searchable_content(raw):
    result = read_plaintext(raw, 'events.log')
    assert (result.disposition, result.storage_kind) == ('empty', 'records')
    assert not result.units and not result.retained_units
    assert not result.notes


def test_plaintext_groups_physical_lines_and_keeps_heading_syntax_literal():
    text = '\n# Bed\nSee docs/guide.rst \t\n \t\n  a\u2028b\nc  \n\n'
    result = read_plaintext(text.replace('\n', '\r\n').encode(), '2024-03-04-bed.TXT')
    assert (result.title, result.lead, result.date) == ('2024-03-04-bed', '2024-03-04-bed', '2024-03-04')
    assert result.outline == result.anchors == result.retained_units == ()
    assert [(u.kind, u.location.lines, text[u.span.start:u.span.end]) for u in result.units] == [
        ('paragraph', (1, 3), '# Bed\nSee docs/guide.rst \t\n'), ('paragraph', (4, 6), '  a\u2028b\nc  \n')]
    assert [link.target for link in result.links] == ['docs/guide.rst']


@pytest.mark.parametrize('raw', [b'Retries: 3.\n', b'Declared prose with enough useful content to remain indexable.\n'])
def test_nonfixed_suffix_keeps_the_short_body_and_its_filename_lead(raw):
    result = read_declared_prose(raw, 'notes.texinfo')
    unit, = result.units
    assert (result.disposition, result.storage_kind, result.lead) == ('parsed', 'records', 'notes')
    assert result.document.text[unit.span.start:unit.span.end] == raw.decode()
    assert tuple(result.retained_units) == (raw.decode().removesuffix('\n'),)
    assert '.texinfo' not in CONVENTION_DOCUMENT_SUFFIXES


def test_declared_prose_keeps_whole_commonmark_blocks_and_raw_file_identity():
    text = ('Title\n=====\n\nSee [path](docs/key.md)  \nand more \t\n\n'
            '~~~\n# example\n\n* still code\n~~~\n')
    raw = text.replace('\n', '\r\n').encode('utf-32')
    result = read_declared_prose(raw, 'notes.other')
    assert result.document.input_digest == sha256(raw).digest()
    assert [(s.title, s.level) for s in result.outline] == [('Title', 1)]
    assert [link.target for link in result.links] == ['docs/key.md']
    assert [u.kind for u in result.units] == ['heading', 'paragraph', 'code']
    assert tuple(result.retained_units) == (
        'Title\n=====', 'See [path](docs/key.md)  \nand more \t', '~~~\n# example\n\n* still code\n~~~')
    locator = locate_records_file(scope='ws', path='notes.other', input_digest=result.document.input_digest, quote=None)
    reencoded = read_declared_prose(text.encode(), 'notes.other')
    assert result.retained_units == reencoded.retained_units
    assert locator.cited == 'file'
    assert read_locator(locator, None, result.document.input_digest).status == 'current'
    assert read_locator(locator, None, reencoded.document.input_digest).status == 'modified'


def test_declared_fallback_requires_a_suffix_outside_the_fixed_table():
    with pytest.raises(ValueError):
        read_declared_prose(b'{}', 'data.JSON')
    assert read_declared_prose(b'words', 'README').retained_units == ('words',)


@pytest.mark.parametrize(('reader', 'filename', 'storage'), [
    (read_plaintext, 'a.txt', 'text'), (read_plaintext, 'a.log', 'records'), (read_declared_prose, 'a.texinfo', 'records'),
    (read_markdown, 'a.md', 'markdown'), (read_markup, 'a.rst', 'text'), (read_markup, 'a.adoc', 'text'),
    (read_markup, 'a.org', 'text'), (read_csv, 'a.csv', 'records'), (read_json, 'a.json', 'records'),
    (read_json, 'a.jsonl', 'records')])
@pytest.mark.parametrize('raw', [
    b'\t%PDF-1.7\nbody', b' \nPK\x03\x04more', b'a\x00b', 'a\x00b'.encode('utf-16'),
])
def test_mismatched_or_binary_text_has_no_units(reader, filename, storage, raw):
    result = reader(raw, filename)
    assert (result.disposition, result.reason, result.storage_kind) == (
        'unsupported', 'binary_or_mismatched_document_format', storage)
    assert result.units == result.retained_units == result.outline == ()
    assert result.document.input_digest == sha256(raw).digest()


def test_declared_prose_sniff_uses_the_captured_byte_boundary():
    # Two bytes per é. The same NUL falls just outside or just inside the captured head.
    prefix = 'é'.encode() * 16383
    inside = read_declared_prose(prefix + b'x\0', 'notes.unknown')
    outside = read_declared_prose(prefix + b'xx\0', 'notes.unknown')
    assert inside.disposition == 'unsupported'
    assert outside.disposition == 'parsed' and outside.retained_units[0].endswith('xx\0')
