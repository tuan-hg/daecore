"""Located CSV cells, row recovery and packing-independent retained records."""
import codecs
import json
import tracemalloc
from hashlib import sha256
from pathlib import Path

import pytest

from daecore.documents.csv_reader import read_csv
from daecore.documents.fidelity import check_completeness
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import (
    decode_record_units,
    encode_record_units,
    record_dependency_texts,
)
from daecore.input_budget import parsing_budget

FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
MANIFEST = json.loads((FIDELITY / 'manifest.json').read_bytes())
CASES = [case for case in MANIFEST['cases'] if Path(case['input']).suffix == '.csv']


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['id'])
def test_csv_reader_fidelity(case):
    path = FIDELITY / case['input']
    check_completeness(read_csv(path.read_bytes(), path.name, case['options']), case)


@pytest.mark.parametrize('case', [case for case in CASES if case.get('retained_units')], ids=lambda case: case['id'])
@pytest.mark.parametrize('packing', MANIFEST['record_packings'])
def test_csv_retained_rows_match_stored_proofs_at_either_packing(case, packing):
    path = FIDELITY / case['input']
    result = read_csv(path.read_bytes(), path.name, packing)
    expected = [(f'file/record/{i}', sha256(text.encode()).hexdigest(), text)
                for i, text in enumerate(case['retained_units'])]
    stored = decode_record_units(encode_record_units(result.retained_units))
    assert list(record_dependency_texts('file', result.retained_units)) == expected
    assert list(record_dependency_texts('file', stored)) == expected


def test_marked_csv_maps_header_and_multiline_value_to_their_own_bytes():
    text = '\r\n" item ","de""tail"\r\nx,"😀,\r\n""x"""\r\nx,"😀,\r\n""x"""'
    raw = codecs.BOM_UTF16_BE + text.encode('utf-16-be')
    result = read_csv(raw, 'details.CSV')
    assert [value.rendered.text for value in result.header] == [' item ', 'de"tail']
    assert [v.location.lines for v in result.header] == [(1, 2), (1, 2)]
    assert result.retained_units == tuple(f'row: {i}\nitem: x\nde"tail: 😀,\n"x"' for i in (1, 2))
    quote_offsets = []
    for ordinal, unit in enumerate(result.units):
        value = unit.values[1]
        assert unit.location.lines == value.location.lines == (2 + ordinal * 2, 4 + ordinal * 2)
        assert result.document.text[value.spelling.start:value.spelling.end] == '"😀,\n""x"""'
        passage = value.rendered
        assert passage.text == '😀,\n"x"'
        for i, (kind, spelling) in enumerate(zip(('literal', 'literal', 'literal', 'value', 'literal', 'value'),
                                                  ('😀', ',', '\r\n', '""', 'x', '""'), strict=True)):
            span = TextRange('passage', i, i + 1)
            mapped = result.document.map_range(span, 'raw', passage=passage)
            part, = mapped.parts
            assert part.kind == kind
            assert raw[part.target.start:part.target.end].decode('utf-16-be') == spelling
            reverse = result.document.map_range(part.target, 'passage', passage=passage)
            assert [p.target for p in reverse.parts] == [span]
            if kind == 'value':
                quote_offsets.append(part.target.start)
    assert quote_offsets == sorted(set(quote_offsets))


def test_each_cell_in_a_multiline_row_names_its_own_physical_lines():
    result = read_csv(b'id,note,status\r\n1,"first\r\nsecond\r\nthird",done\r\n', 'items.csv')
    row, = result.units
    assert row.location.lines == (1, 4)
    assert [cell.location.lines for cell in row.values] == [(1, 2), (1, 4), (3, 4)]


def test_only_physical_blank_lines_are_separators_after_the_header():
    result = read_csv(b'a,b\n\n,\n""\n  , \n,x"y\n', 'empty-fields.csv')
    assert result.retained_units == ('row: 1\na: \nb: ', '""', 'row: 3\na:   \nb:  ', 'row: 4\na: \nb: x"y')
    assert [unit.location.lines for unit in result.units] == [(2, 3), (3, 4), (4, 5), (5, 6)]
    assert [value.rendered.text for value in result.units[-1].values] == ['', 'x"y']


def test_multiline_wrong_width_row_is_literal_and_has_one_located_note():
    raw = b'a,b\r\n1,2\r\n"a,\r\n""b""",2, 3 \r\n4,5'
    result = read_csv(raw, 'rows.csv')
    assert result.retained_units == ('row: 1\na: 1\nb: 2', '"a,\n""b""",2, 3 ', 'row: 3\na: 4\nb: 5')
    middle = result.units[1]
    assert middle.values == ()
    note, = result.notes
    assert note.location == middle.location and note.span == middle.span
    assert (note.location.lines, note.location.record_ordinal) == ((2, 4), 1)
    assert (note.reason, note.extent, note.measure) == ('expected 2 columns, found 3', 3, 'columns')


@pytest.mark.parametrize('tail', [b'3,"unclosed\n4,5\n', b'3,"closed"extra\n'])
def test_malformed_quoting_discards_even_preceding_recovered_rows(tail):
    result = read_csv(b'a,b\n1,2\nshort\n' + tail, 'bad.csv')
    assert (result.disposition, result.reason) == ('malformed', 'csv_malformed')
    assert result.units == result.retained_units == result.notes == ()


@pytest.mark.parametrize(('header', 'reason'), [
    (b'\n', 'csv_empty'), (b'Name, name \n', 'csv_duplicate_header'), (b'id, \n', 'csv_blank_header'),
    (b','.join(str(i).encode() for i in range(129)), 'csv_header_too_wide'),
    (b'a' * 6000, 'csv_header_render_too_large'),
])
def test_existing_header_admission(header, reason):
    result = read_csv(header, 'columns.csv')
    assert (result.disposition, result.reason) == ('empty' if reason == 'csv_empty' else 'malformed', reason)
    assert result.units == result.retained_units == ()


def test_oversized_row_remains_one_complete_record_and_lazy_units_have_tuple_semantics():
    raw = b'item\n"' + b'stripe ' * 2000 + b'"\n'
    result = read_csv(raw, 'large-cell.csv', {'csv_rows_per_chunk': 1})
    other = read_csv(raw, 'large-cell.csv', {'csv_rows_per_chunk': 25})
    assert result.retained_units == ('row: 1\nitem: ' + 'stripe ' * 2000,)
    assert result == other and hash(result) == hash(other)
    units = tuple(result.units)
    assert units == result.units and hash(units) == hash(result.units)
    assert repr(units) == repr(result.units) == repr(other.units)


def test_output_budget_discards_the_prefix_and_keeps_the_typed_limit():
    with parsing_budget('small output') as budget:
        budget.output = 12  # The first canonical record is exactly twelve bytes.
        result = read_csv(b'id\n1\n2\n', 'limits.csv')
    assert (result.disposition, result.cause) == ('limit', 'file_limit')
    assert 'output limit' in result.reason
    assert result.units == result.retained_units == ()


def test_csv_cells_exceeding_the_object_budget_leave_no_partial_rows():
    header = b','.join(f'c{i}'.encode() for i in range(128)) + b'\n'
    row = b','.join([b'x'] * 128) + b'\n'
    assert read_csv(header + row, 'wide.csv').disposition == 'parsed'

    # The same admitted row repeated 2,000 times has 256,000 cells.
    result = read_csv(header + row * 2_000, 'wide.csv')
    assert (result.disposition, result.cause) == ('limit', 'file_limit')
    assert 'object limit' in result.reason
    assert result.units == result.retained_units == ()


def test_field_storage_is_reserved_before_the_standard_reader_receives_a_line(monkeypatch):
    import csv

    large_row = ','.join('x' for _ in range(1000)) + '\n'
    reader = csv.reader

    def guarded_reader(lines, **kwargs):
        def admitted_lines():
            for line in lines:
                assert line != large_row, 'over-budget fields reached CSV allocation'
                yield line
        return reader(admitted_lines(), **kwargs)

    monkeypatch.setattr(csv, 'reader', guarded_reader)
    with parsing_budget('wide.csv') as budget:
        budget.allocation = 32 * 1024
        result = read_csv(('heading\n' + large_row).encode(), 'wide.csv')
    assert (result.disposition, result.cause) == ('limit', 'file_limit')
    assert 'allocation' in result.reason


def test_fifty_thousand_csv_rows_fit_the_existing_six_times_input_gate():
    raw = b'id,summary,status\n' + b''.join(
        f'{i},record {i} carries bounded descriptive content,active\n'.encode() for i in range(50_000)
    )
    tracemalloc.start()
    try:
        result = read_csv(raw, 'large.csv')
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.disposition == 'parsed', result.reason
    assert len(result.units) == len(result.retained_units) == 50_000
    assert result.units[-1].location.lines == (50_000, 50_001)
    assert result.retained_units[-1] == 'row: 50000\nid: 49999\nsummary: record 49999 carries bounded descriptive content\nstatus: active'
    assert peak + len(raw) < len(raw) * 6, (len(raw), peak)
