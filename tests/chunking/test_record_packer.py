"""The record reader owns the proof text. Packing can only group or continue it."""
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Split

from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.chunking.record_packer import pack_records
from daecore.documents.csv_reader import read_csv
from daecore.documents.fidelity import check_completeness
from daecore.documents.json_reader import read_json
from daecore.documents.plaintext_reader import read_plaintext
from daecore.documents.ranges import TextRange
from daecore.documents.record_units import (
    decode_record_units,
    encode_record_units,
    record_dependency_texts,
)


@pytest.fixture
def counter():
    tokenizer = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    tokenizer.pre_tokenizer = Split('', behavior='isolated')
    return CompositeTotalTokenCounter(encoders={'chars': tokenizer}, artifact_sha256={'chars': 'a'})


def pack(reader, name, counter, limit, *, overlap=False, rows=25):
    return pack_records(reader, counter=counter, max_total_tokens=limit,
                        workspace_id='library', source_path=name, record_overlap=overlap, csv_rows_per_chunk=rows)


def test_csv_packs_canonical_rows_with_header_origins_and_raw_recovery(counter):
    reader = read_csv(b'" Name ",Note\r\nx,"a\r\n""b"""\r\n x,wide,row \r\n', 'bins.csv')
    first, second = pack(reader, 'bins.csv', counter, 256, rows=1).passages
    assert (first.passage.text, second.passage.text) == tuple(reader.retained_units)
    labels = [(run.text, run.origin) for run in first.passage.runs if run.role == 'field label']
    assert labels == [('Name: ', reader.header[0].spelling), ('Note: ', reader.header[1].spelling)]
    quotes = [r for r in first.passage.runs if r.kind == 'value' and r.text == '"']
    assert [reader.document.text[r.origin.start:r.origin.end] for r in quotes] == ['""', '""']
    run, = second.passage.runs
    assert run.kind == 'literal' and run.text == ' x,wide,row '
    both, = pack(reader, 'bins.csv', counter, 256, rows=2).passages
    assert both.passage.text == first.passage.text + '\n\n' + second.passage.text


READERS = {'.csv': read_csv, '.json': read_json, '.ndjson': read_json, '.jsonl': read_json, '.log': read_plaintext}
FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
MANIFEST = json.loads((FIDELITY / 'manifest.json').read_bytes())
CASES = [c for c in MANIFEST['cases'] if Path(c['input']).suffix in READERS and c['disposition'] in ('parsed', 'empty')]


def verify_runs(reader, result, counter, limit):
    assert result.limit is None
    covered = set()
    units = set()
    for item in result.passages:
        passage = item.passage
        assert counter.count_total(passage.text) == item.total_tokens <= limit
        units.update(range(*item.unit_range))
        position = 0
        new = set()
        for run in passage.runs:
            end = position + len(run.text)
            if run.text:
                query = TextRange('passage', position, end)
                mapping = reader.document.map_range(query, 'document', passage=passage)
                part, = mapping.parts
                assert (part.kind, part.target, part.role) == (run.kind, run.origin, run.role)
                if run.kind == 'literal':
                    assert mapping.exact == run.origin
                    assert reader.document.text[part.target.start:part.target.end] == run.text
                else:
                    assert mapping.exact is None
            if run.kind != 'generated':
                new.update(range(run.origin.start, run.origin.end))
            position = end
        assert new - covered, passage.text
        covered.update(new)
    assert units == set(range(len(reader.units)))
    for unit in reader.units:
        if not unit.values:
            text = reader.retained_units[unit.location.record_ordinal]
            assert set(range(unit.span.start, unit.span.start + len(text))) <= covered
        for value in unit.values:
            for run in value.rendered.runs:
                if value.kind in ('array', 'object'):
                    assert {value.spelling.start, value.spelling.end - 1} <= covered
                else:
                    assert set(range(run.origin.start, run.origin.end)) <= covered


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['id'])
def test_manifest_records_and_layout_proofs_at_both_packings(case, counter):
    path = FIDELITY / case['input']
    reader = READERS[path.suffix](path.read_bytes(), path.name, case['options'])
    check_completeness(reader, case)
    for options in MANIFEST['record_packings']:
        for overlap in (False, True):
            limit = options['token_limit']
            result = pack(reader, path.name, counter, limit, overlap=overlap, rows=options['csv_rows_per_chunk'])
            verify_runs(reader, result, counter, limit)
            if reader.units:
                stored = decode_record_units(encode_record_units(tuple(reader.retained_units)))
                assert list(record_dependency_texts('file', stored)) == list(record_dependency_texts('file', case['retained_units']))
                for item in result.passages:
                    texts = [stored[u.location.record_ordinal] for u in reader.units[slice(*item.unit_range)]]
                    if path.suffix != '.log' and all(counter.count_total(t) <= limit for t in texts):
                        assert item.passage.text == '\n\n'.join(texts)


@pytest.mark.parametrize('suffix', READERS)
def test_only_scored_record_formats_can_repeat_the_last_complete_record(suffix, counter):
    values = ['a' * 140, 'x', 'b' * 100]
    rows = [{'v': value} for value in values]
    name = 'sample' + suffix
    if suffix == '.json':
        text = json.dumps(rows)
    elif suffix in ('.jsonl', '.ndjson'):
        text = '\n'.join(map(json.dumps, rows))
    else:
        text = ('v\n' if suffix == '.csv' else '') + '\n'.join(values)
    reader = READERS[suffix](text.encode(), name, {'title_from_filename': False})
    off = pack(reader, name, counter, 200)
    on = pack(reader, name, counter, 200, overlap=True)
    assert [p.unit_range for p in off.passages] == [(0, 2), (2, 3)]
    if suffix == '.log':
        assert off == on
    else:
        assert [p.unit_range for p in on.passages] == [(0, 2), (1, 3)]
        assert on.passages[0] == off.passages[0]
        last = on.passages[1].passage
        assert last.text == reader.retained_units[1] + '\n\n' + off.passages[1].passage.text
        assert last.slice(len(reader.retained_units[1]) + 2, len(last.text)) == off.passages[1].passage


@pytest.mark.parametrize('suffix', ['.csv', '.jsonl'])
def test_giant_field_advances_through_escapes_with_local_labels(suffix, counter):
    name = 'sample' + suffix
    if suffix == '.csv':
        raw = b'id,v,tail\n1,"' + b'a""' * 490 + b'",end\n2,x,z\n'
    else:
        raw = b'{"id":1,"v":"' + br'a\u0022' * 490 + b'","tail":"end"}\n{"id":2,"v":"x","tail":"z"}'
    reader = READERS[suffix](raw, name)
    result = pack(reader, name, counter, 320, overlap=True)
    verify_runs(reader, result, counter, 320)
    field = reader.units[0].values[1]
    pieces = [p.passage for p in result.passages if any(r.kind == 'value' and r.text == '"' for r in p.passage.runs)]
    assert len(pieces) >= 3
    label = 'v' if suffix == '.csv' else '/v'
    for i, piece in enumerate(pieces, 1):
        assert f'field {label} segment {i}/{len(pieces)}\n{label}: ' in piece.text
    assert ('tail: end' if suffix == '.csv' else '/tail: end') in pieces[-1].text
    spellings = [r.origin for p in pieces for r in p.runs if r.kind == 'value' and r.text == '"']
    assert spellings == [s.spelling for s in field.substitutions]
    assert result == pack(reader, name, counter, 320)


@pytest.mark.parametrize('suffix', ['.csv', '.jsonl'])
def test_a_key_too_long_for_a_frame_keeps_its_written_words_once(suffix, counter):
    # The CSV reader refuses a header whose rendering is too large, so its key is long only for a frame.
    key = 'HEAD-KEY-' + 'k' * (300 if suffix == '.csv' else 8_000) + '-TAIL-KEY'
    name = 'giant-key' + suffix
    if suffix == '.csv':
        raw = f'{key}\nfirst-value\nsecond-value\n'.encode()
    else:
        raw = (json.dumps({key: 'first-value'}) + '\n' + json.dumps({key: 'second-value'}) + '\n').encode()
    reader = READERS[suffix](raw, name)
    result = pack(reader, name, counter, 256)
    verify_runs(reader, result, counter, 256)
    # A frame keeps at most an eighth of a passage, so each written key goes into passages of its own, as source
    # text, before its value: the CSV header once, each JSON Lines key in its own record.
    written = [''.join(r.text for r in p.passage.runs if r.kind == 'literal' and r.text and 'k' * 50 in r.text
                       or r.kind == 'literal' and r.text.endswith(('-TAIL-KEY', '-TAIL-KEY"')))
               for p in result.passages]
    pieces = ''.join(written)
    spelling = key if suffix == '.csv' else f'"{key}"'
    assert pieces == spelling * (1 if suffix == '.csv' else 2)
    texts = [p.passage.text for p in result.passages]
    assert result.limit is None and any('first-value' in t for t in texts) and any('second-value' in t for t in texts)


def test_record_no_fit_names_the_source_escape_and_discards_earlier_passages():
    chars = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    chars.pre_tokenizer = Split('', behavior='isolated')
    byte = Tokenizer(BPE(vocab={c: i for i, c in enumerate(ByteLevel.alphabet())}, merges=[]))
    byte.pre_tokenizer = ByteLevel(add_prefix_space=False)
    counters = CompositeTotalTokenCounter(encoders={'chars': chars, 'bytes': byte}, artifact_sha256={'chars': 'a', 'bytes': 'b'})
    raw = br'{"v":"ok"}' + b'\n' + br'{"v":"z\ud83e\udd8a"}'
    reader = read_json(raw, 'f.jsonl')
    result = pack(reader, 'f.jsonl', counters, 3, overlap=True)
    assert result.passages == () and result.limit.cause == 'file_limit'
    assert result.limit.position == raw.index(b'\\u') and 'no advancing' in result.limit.reason


def test_json_collection_ordinals_and_empty_container_spelling(counter):
    raw = b'[{"z":[{"k":1}],"a":[3,{"k":2}],"v":[4,5]},6,[ \n ],null,""]'
    reader = read_json(raw, 'groups.json')
    expected = [reader.retained_units[n] for n in (0, 7, 5, 6, 1, 2, 3, 4)]
    result = pack(reader, 'groups.json', counter, 256)
    passage, = result.passages
    assert passage.passage.text == '\n\n'.join(expected)
    verify_runs(reader, result, counter, 256)
    at = passage.passage.text.index('[]')
    spans = reader.document.map_range(TextRange('passage', at, at + 2), 'document', passage=passage.passage)
    assert spans.exact is None
    assert [raw[p.target.start:p.target.end] for p in spans.parts] == [b'[', b']']


def test_json_records_are_sized_in_source_order_not_collection_order(counter):
    # Retained records follow sorted keys, so the short record under "z" is retained second but read first.
    raw = ('{"z": [{"t": "' + 's' * 40 + '"}], "a": [{"t": "' + 'L' * 150 + '"}]}').encode()
    reader = read_json(raw, 'keys.json')
    assert [unit.location.record_ordinal for unit in reader.units] == [1, 0]
    result = pack(reader, 'keys.json', counter, 96)
    verify_runs(reader, result, counter, 96)
    short, *long = result.passages
    assert (short.passage.text, short.unit_range) == (reader.retained_units[1], (0, 1))
    assert len(long) == 2 and all(item.unit_range == (1, 2) for item in long)


@pytest.mark.parametrize(('suffix', 'raw'), [
    ('.csv', b'a,b\n1,2\n' + b' same ,' * 45 + b'extra \n3,4'),
    ('.log', b'open\n\n' + b' same ' * 45 + b'\nclosed'),
])
def test_long_raw_rows_and_log_lines_keep_every_character_once(suffix, raw, counter):
    name = 'sample' + suffix
    reader = READERS[suffix](raw, name)
    result = pack(reader, name, counter, 32, overlap=True)
    verify_runs(reader, result, counter, 32)
    unit = reader.units[1]
    written = [run.text for item in result.passages for run in item.passage.runs
               if run.kind == 'literal' and unit.span.start <= run.origin.start < unit.span.end - 1]
    assert ''.join(written) == reader.retained_units[1]
    assert all(run.role != 'field label' for item in result.passages if item.unit_range == (1, 2)
               for run in item.passage.runs)


@pytest.mark.parametrize(('raw', 'limit'), [
    (b'a,b,c,d\n,,,\n,"",,x\n', 1),
    (b'a,b,c,d\n,,,\n,"",,x\n', 10),
    (b'{"key":""}\n{"key":[  ]}', 2),
])
def test_a_standalone_empty_field_advances_past_its_spelling(raw, limit, counter):
    name = 'empty.csv' if raw.startswith(b'a,') else 'empty.jsonl'
    reader = READERS[Path(name).suffix](raw, name)
    result = pack(reader, name, counter, limit, overlap=True)
    verify_runs(reader, result, counter, limit)
    if name.endswith('.csv'):
        empty_cells = {v.spelling for u in reader.units for v in u.values if v.spelling.start == v.spelling.end}
        assert empty_cells <= {r.origin for p in result.passages for r in p.passage.runs if r.kind != 'generated'}


@pytest.mark.parametrize(('middle', 'last'), [('x', 'z' * 57), ('wide middle', 'z' * 35)])
def test_neither_over_budget_nor_blocking_records_repeat(middle, last, counter):
    reader = read_json('\n'.join(json.dumps({'v': s}) for s in ['a' * 35, middle, last]).encode(), 'rows.jsonl')
    off = pack(reader, 'rows.jsonl', counter, 64)
    assert [p.unit_range for p in off.passages] == [(0, 2), (2, 3)]
    assert pack(reader, 'rows.jsonl', counter, 64, overlap=True) == off


def test_csv_row_cap_counts_the_overlap_and_preserves_single_record_proofs(counter):
    reader = read_csv(b'n\nx\ny\nz\nw\n', 'rows.csv')
    single = pack(reader, 'rows.csv', counter, 256, overlap=True, rows=1)
    assert [p.passage.text for p in single.passages] == list(reader.retained_units)
    double = pack(reader, 'rows.csv', counter, 256, overlap=True, rows=2)
    assert [p.unit_range for p in double.passages] == [(0, 2), (1, 3), (2, 4)]
    for p in double.passages:
        assert p.passage.text == '\n\n'.join(reader.retained_units[slice(*p.unit_range)])


def test_giant_csv_repeats_located_column_identity_within_the_frame_cap(counter):
    reader = read_csv(b'id,detail,status\nx,' + b'x' * 3000 + b',open', 'giant.csv')
    result = pack(reader, 'giant.csv', counter, 640)
    for item in result.passages:
        assert item.passage.text.startswith('row: 1\ncolumns: id, detail, status\n')
        header = [r for r in item.passage.runs if r.role == 'column header']
        assert [(r.text, r.origin) for r in header] == [(c.rendered.text, c.spelling) for c in reader.header]
        for r in item.passage.runs:
            if r.role == 'segment label':
                assert r.origin == reader.header[1].spelling


@pytest.mark.parametrize('terminator', [b'', b'\n'])
def test_csv_continuation_keeps_the_trailing_empty_cell_at_its_own_position(counter, terminator):
    raw = b'detail,reference\n' + b'x' * 400 + b','
    reader = read_csv(raw + terminator, 'parts.csv')
    cell = TextRange('document', len(raw), len(raw))
    assert reader.units[-1].values[-1].spelling == cell
    result = pack(reader, 'parts.csv', counter, 96)
    assert result.limit is None and len(result.passages) > 1
    last = result.passages[-1].passage
    assert last.text.endswith('reference: ')
    label, value = last.runs[-2:]
    assert (label.role, label.origin) == ('field label', reader.header[-1].spelling)
    assert (value.text, value.origin) == ('', cell)
