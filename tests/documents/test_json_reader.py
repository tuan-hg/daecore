"""Record identity, source spelling and accounting for JSON documents and lines."""
import codecs
import json
import tracemalloc
from hashlib import sha256
from pathlib import Path

import pytest

from daecore.documents.fidelity import check_completeness
from daecore.documents.json_reader import read_json
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import (
    decode_record_units,
    encode_record_units,
    record_dependency_texts,
)
from daecore.input_budget import JSON_MAX_INPUT_BYTES, parsing_budget

FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
MANIFEST = json.loads((FIDELITY / 'manifest.json').read_bytes())
CASES = [case for case in MANIFEST['cases'] if Path(case['input']).suffix in {'.json', '.jsonl', '.ndjson'}]


@pytest.mark.parametrize('case', CASES, ids=[case['id'] for case in CASES])
def test_json_reader_fidelity(case):
    path = FIDELITY / case['input']
    check_completeness(read_json(path.read_bytes(), path.name, case['options']), case)


@pytest.mark.parametrize('case', [c for c in CASES if c.get('retained_units')], ids=lambda c: c['id'])
@pytest.mark.parametrize('packing', MANIFEST['record_packings'])
def test_json_retained_records_match_stored_proofs_at_either_packing(case, packing):
    path = FIDELITY / case['input']
    result = read_json(path.read_bytes(), path.name, packing)
    expected = [(f'file/record/{i}', sha256(text.encode()).hexdigest(), text)
                for i, text in enumerate(case['retained_units'])]
    stored = decode_record_units(encode_record_units(result.retained_units))
    assert list(record_dependency_texts('file', result.retained_units)) == expected
    assert list(record_dependency_texts('file', stored)) == expected


@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_each_pointer_step_identifies_its_container_and_owning_duplicate(suffix):
    raw = b'{"q":{"0":[{"a/b~":1}]},"q":[{"0":{"a/b~":2}}]}'
    result = read_json(raw, f'numbers.{suffix}')
    fields = [v for unit in result.units for v in unit.values]
    assert [v.location.pointer for v in fields] == ['/q/0/0/a~1b~0'] * 2
    assert [v.location.pointer_tokens for v in fields] == [('q', '0', 0, 'a/b~'), ('q', 0, '0', 'a/b~')]
    assert [v.location.occurrences for v in fields] == [(1, 1, 1), (2, 1, 1)]
    assert 'array_steps=(2,)' in repr(fields[0].location)
    assert 'array_steps=(1,)' in repr(fields[1].location)

    # Resolve the typed paths independently, preserving duplicate object members.
    class Members(list):
        pass

    for value in fields:
        node = json.loads(raw, object_pairs_hook=Members)
        occurrences = iter(value.location.occurrences)
        for token in value.location.pointer_tokens:
            if isinstance(node, Members):
                node = [child for key, child in node if key == token][next(occurrences) - 1]
            else:
                node = node[token]
        assert next(occurrences, None) is None
        assert json.loads(value.rendered.text) == node
    note, = result.notes
    assert note.location.occurrences == (2,) and note.location.pointer_tokens == ('q',)


@pytest.mark.parametrize('suffix', ['JSON', 'NDJSON'])
def test_marked_input_maps_escapes_including_a_surrogate_pair_to_the_complete_raw_spelling(suffix):
    text = ' \r\n' + r'{"\/":"A\\\n\uD83D\uDE00\u00E9!"}' + '\r\n'
    raw = codecs.BOM_UTF16_LE + text.encode('utf-16-le')
    result = read_json(raw, f'escapes.{suffix}')
    value, = result.units[0].values
    assert value.location.lines == (1, 2)
    assert value.location.pointer_tokens == ('/',)
    assert result.document.text[value.key.start:value.key.end] == r'"\/"'
    passage = value.rendered
    assert passage.text == 'A\\\n😀é!'
    spellings = ('A', r'\\', r'\n', r'\uD83D\uDE00', r'\u00E9', '!')
    for i, spelling in enumerate(spellings):
        span = TextRange('passage', i, i + 1)
        mapped = result.document.map_range(span, 'raw', passage=passage)
        part, = mapped.parts
        assert raw[part.target.start:part.target.end].decode('utf-16-le') == spelling
        assert part.kind == ('value' if spelling.startswith('\\') else 'literal')
        reverse = result.document.map_range(part.target, 'passage', passage=passage)
        assert [p.target for p in reverse.parts] == [span]


def test_retained_ordinals_follow_existing_collection_order_while_units_follow_the_document():
    raw = b'[{"z":[{"k":1}],"a":[3,{"k":2}],"v":[4,5]},6,[],null,""]'
    result = read_json(raw, 'groups.json')
    assert result.retained_units == ('/0/v/0: 4\n/0/v/1: 5', '/1: 6', '/2: []', '/3: null', '/4: ',
                                     '/0/a/0: 3', '/0/a/1/k: 2', '/0/z/0/k: 1')
    assert [unit.location.record_ordinal for unit in result.units] == [0, 7, 5, 6, 1, 2, 3, 4]
    assert [unit.location.pointer for unit in result.units] == ['/0', '/0/z/0', '/0/a/0', '/0/a/1',
                                                               '/1', '/2', '/3', '/4']


def test_child_records_of_duplicate_collections_keep_their_source_order():
    result = read_json(b'{"p":[{"a":1}],"p":[{"b":2}]}', 'repeat.json')
    assert result.retained_units == ('/p/0/a: 1', '/p/0/b: 2')
    assert [unit.location.occurrences for unit in result.units] == [(1,), (2,)]


def test_canonical_empty_containers_and_exact_number_survive_multiline_json():
    raw = b'{\n  "a":{  }, "b":[\n  ], "c":-1.234567890123456789e+02\n}'
    result = read_json(raw, 'values.json')
    unit, = result.units
    assert unit.location.lines == (0, 4)
    assert result.retained_units == ('/a: {}\n/b: []\n/c: -1.234567890123456789e+02',)
    assert [value.location.lines for value in unit.values] == [(1, 2), (1, 3), (2, 3)]
    assert [value.rendered.text for value in unit.values] == ['{  }', '[\n  ]', '-1.234567890123456789e+02']


@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_an_integer_past_the_conversion_digit_limit_is_kept_as_written(suffix):
    # Python refuses to convert an integer of more than 4,300 digits; the reader never converts it.
    digits = '9' * 5000
    result = read_json(('{"number":' + digits + '}\n').encode(), f'number.{suffix}')
    assert result.disposition == 'parsed'
    assert result.retained_units == (f'/number: {digits}',)


def test_lines_compare_by_value_without_repeating_the_capture_in_every_field_repr():
    raw = b'{"k":"unique marker"}\n\n{}\n{"k":"last"}'
    first = read_json(raw, 'items.jsonl')
    second = read_json(raw, 'items.jsonl')
    assert first == second and hash(first) == hash(second)
    units = tuple(first.units)
    assert units == first.units and hash(first.units) == hash(units)
    assert repr(units) == repr(first.units) == repr(second.units)
    assert first.units[-1] == units[2] and first.units[1:] == units[1:]
    assert repr(first).count('unique marker') == 2  # Document and canonical record.


@pytest.mark.parametrize('line', [b'{"x":1,}', b'{"x":1} []', b'{"x":01}', br'{"x":"\z"}',
                                  br'{"x":"\ud800"}', b'{"x":[1,]}', b'{"x":NaN}'])
def test_bad_record_is_atomic_and_only_json_lines_recovers(line):
    assert read_json(line, 'one.json').disposition == 'malformed'
    result = read_json(b'{"a":1}\n' + line + b'\n{"a":2}', 'items.jsonl')
    assert result.retained_units == ('/a: 1', '/a: 2')
    note, = result.notes
    assert note.location.lines == (1, 2) and note.extent == 1
    assert result.document.text[note.span.start:note.span.end] == line.decode() + '\n'


def test_budget_overrun_discards_preceding_admitted_rows():
    raw = b'{}\n' + b'[' * 129 + b']' * 129
    result = read_json(raw, 'deep.jsonl')
    assert (result.disposition, result.reason) == ('limit', 'JSON nesting limit exceeded (128 levels)')
    assert result.units == result.retained_units == ()
    with parsing_budget('small output') as budget:
        budget.output = 5
        result = read_json(b'{}\n{"word":17}\n', 'items.jsonl')
    assert result.disposition == 'limit' and 'output limit' in result.reason
    assert result.units == result.retained_units == ()


@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_wide_records_exhaust_the_object_budget_when_escapes_need_source_locations(suffix):
    # Each record needs 131,072 escape locations. Either fits the default
    # 250,000-object budget on its own, but both together exceed it.
    row = json.dumps({f'k{i}': '/' * 256 for i in range(512)}).encode()
    filename = f'wide.{suffix}'
    raw = b'[' + row + b',' + row + b']' if suffix == 'json' else row + b'\n' + row
    assert len(read_json(raw, filename).retained_units) == 2
    assert read_json(row.replace(b'/', br'\/'), filename).disposition == 'parsed'

    result = read_json(raw.replace(b'/', br'\/'), filename)
    outcome = result.disposition, result.cause
    assert outcome == ('limit', 'file_limit')
    assert 'object limit' in result.reason
    assert result.units == result.retained_units == ()


def test_limit_keeps_its_typed_cause_for_the_file_ledger():
    raw = b'{"value":1}'
    with parsing_budget('elapsed deadline') as budget:
        budget.deadline = 0
        timed = read_json(raw, 'items.json')
    assert (timed.disposition, timed.cause) == ('limit', 'time_limit')
    with parsing_budget('object budget') as budget:
        budget.objects = 0
        limited = read_json(raw, 'items.json')
    assert (limited.disposition, limited.cause) == ('limit', 'file_limit')
    assert limited.document.input_digest == timed.document.input_digest == sha256(raw).digest()
    assert "cause='time_limit'" in repr(timed)
    assert "cause='file_limit'" in repr(limited)


def test_ordinary_json_byte_ceiling_preserves_the_digest_and_exposes_no_partial_text():
    raw = b' ' * (JSON_MAX_INPUT_BYTES + 1)
    result = read_json(raw, 'large.json')
    assert (result.disposition, result.reason, result.cause) == ('limit', 'json_input_too_large', 'file_limit')
    assert result.document.input_digest == sha256(raw).digest()
    assert result.document.encoding is None
    assert result.units == result.retained_units == ()


def test_fifty_thousand_json_lines_fit_the_file_budget():
    raw = b''.join(f'{{"detail":"record {i} carries bounded descriptive content"}}\n'.encode() for i in range(50_000))
    tracemalloc.start()
    try:
        result = read_json(raw, 'many.jsonl')
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.disposition == 'parsed', result.reason
    assert len(result.units) == len(result.retained_units) == 50_000
    assert result.units[-1].values[0].location.lines == (49_999, 50_000)
    assert result.retained_units[-1] == '/detail: record 49999 carries bounded descriptive content'
    assert len(raw) + peak < 6 * len(raw)
