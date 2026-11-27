"""Independent examples of a reader's output, checked against the authored inventory."""
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from daecore.documents.fidelity import check_completeness
from daecore.documents.model import (
    DocumentUnit,
    ReaderAnchor,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    RecordValue,
    Section,
    SourceLocation,
    TableCell,
    ValueSubstitution,
)
from daecore.documents.ranges import DocumentText, TextRange

ROOT = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
MANIFEST = json.loads((ROOT / 'manifest.json').read_bytes())
CASES = {case['id']: case for case in MANIFEST['cases']}


def span(start, end):
    return TextRange('document', start, end)


def doc(filename):
    return DocumentText.from_bytes((ROOT / 'inputs' / filename).read_bytes())


def unit(kind, start, end, lines, *, row=None, **kwargs):
    return DocumentUnit(kind, span(start, end), SourceLocation(lines, record_ordinal=row), **kwargs)


def cabinets():
    return ReaderResult(doc('cabinets.md'), 'markdown', (
        unit('paragraph', 0, 9, (0, 1)),
        unit('heading', 11, 17, (2, 3), level=1),
        unit('paragraph', 18, 27, (3, 4)),
        unit('heading', 29, 35, (5, 6), level=1),
        unit('paragraph', 36, 45, (6, 7)),
    ), (Section(span(11, 18), 'West', 1, None, 29, 29),
        Section(span(29, 36), 'East', 1, None, 46, 46)), title='West')


def test_both_occurrences_belong_to_their_own_sections():
    check_completeness(cabinets(), CASES['two-cabinets'])


@pytest.mark.parametrize('defect', ['wrong occurrence', 'generated title', 'missing unit', 'untraced unit',
                                     'duplicate unit', 'wrong outline', 'wrong title', 'wrong source'])
def test_an_occurrence_cannot_borrow_proof(defect):
    result = cabinets()
    first, west, blue, east, last = result.units
    if defect == 'wrong occurrence':
        result = replace(result, units=(first, west, east, last, last))
    elif defect == 'generated title':
        result = replace(result, units=(first, replace(west, generated_role='title'), blue, east, last))
    elif defect == 'missing unit':
        result = replace(result, units=(west, blue, east, last))
    elif defect == 'untraced unit':
        result = replace(result, units=(first, unit('paragraph', 10, 11, (1, 2)), west, blue, east, last))
    elif defect == 'duplicate unit':
        result = replace(result, units=(*result.units, last))
    elif defect == 'wrong outline':
        result = replace(result, outline=(result.outline[0], replace(result.outline[1], parent=0)))
    elif defect == 'wrong title':
        result = replace(result, title='East')
    else:
        result = replace(result, document=DocumentText.from_bytes(result.document.text.encode().replace(b'\n', b'\r\n')))
    with pytest.raises(ValueError, match='two-cabinets'):
        check_completeness(result, CASES['two-cabinets'])


def test_typed_value_with_an_empty_object_key():
    source = doc('key.json')
    location = SourceLocation((0, 1), record_ordinal=0, pointer='/', occurrences=(1,))
    value = RecordValue('string', span(4, 11), source, location, key=span(1, 3), quoted=True)
    record = unit('record', 0, 12, (0, 1), row=0, values=(value,))
    result = ReaderResult(source, 'records', (record,), retained_units=('/: label',))
    case = CASES['empty-key']
    check_completeness(result, case)
    for wrong in (replace(value, quoted=False), replace(value, kind='number'), replace(value, key=None),
                  replace(value, location=replace(location, pointer='')),
                  replace(value, location=replace(location, lines=(1, 2))),
                  replace(value, location=replace(location, occurrences=(2,)))):
        with pytest.raises(ValueError, match='empty-key'):
            check_completeness(replace(result, units=(replace(record, values=(wrong,)),)), case)
    with pytest.raises(ValueError, match='empty-key'):
        check_completeness(replace(result, retained_units=('label',)), case)


def test_table_fact_requires_its_cell():
    cells = tuple(TableCell(span(start, end), row, column) for start, end, row, column in (
        (2, 5, 0, 0), (8, 12, 0, 1), (32, 33, 1, 0), (36, 39, 1, 1)))
    table = unit('table', 0, 42, (0, 3), cells=cells)
    result = ReaderResult(doc('weights.md'), 'markdown', (table,))
    check_completeness(result, CASES['table-cells'])
    for wrong in (cells[:-1], (*cells[:-1], replace(cells[-1], column=0))):
        with pytest.raises(ValueError, match='table-cells'):
            check_completeness(replace(result, units=(replace(table, cells=wrong),)), CASES['table-cells'])


def test_line_record_ordinals_survive_repeated_text():
    units = (unit('line', 0, 4, (0, 1), row=0), unit('line', 6, 14, (2, 3), row=1),
             unit('line', 15, 19, (3, 4), row=2))
    result = ReaderResult(doc('press.log'), 'records', units, retained_units=('open', '  closed', 'open'))
    check_completeness(result, CASES['repeated-log'])
    with pytest.raises(ValueError, match='repeated-log'):
        check_completeness(replace(result, units=(*units[:2], replace(units[2], location=units[0].location))),
                           CASES['repeated-log'])


def test_right_words_and_row_label_still_need_the_right_source_span():
    # Isolate the last occurrence so ordering and multiplicity cannot catch this substitution.
    full = CASES['repeated-log']
    case = dict(full, units=full['units'][-1:], retained_units=['open'])
    last = unit('line', 15, 19, (3, 4), row=2)
    result = ReaderResult(doc('press.log'), 'records', (last,), retained_units=('open',))
    check_completeness(result, case)
    with pytest.raises(ValueError, match='repeated-log'):
        check_completeness(replace(result, units=(replace(last, span=span(0, 4)),)), case)


def test_a_recovery_reports_the_duplicate_and_keeps_both_values():
    source = doc('two-values.jsonl')
    row = SourceLocation((0, 1), record_ordinal=0)
    values = tuple(RecordValue('number', span(i, i+1), source,
                               replace(row, pointer='/mass', occurrences=(occurrence,)), key=span(key, key+6))
                   for i, key, occurrence in ((8, 1, 1), (17, 10, 2)))
    record = unit('record', 0, 19, (0, 1), row=0, values=values)
    note = ReaderNote('recovered', 'duplicate key', values[1].location, 1, 'keys', span(10, 16))
    result = ReaderResult(source, 'records', (record,), notes=(note,), retained_units=('/mass: 2\n/mass: 5',))
    check_completeness(result, CASES['repeated-key-line'])
    with pytest.raises(ValueError, match='repeated-key-line'):
        check_completeness(replace(result, notes=()), CASES['repeated-key-line'])


def pointer_ancestry_result():
    source = doc('paths.json')
    row = SourceLocation((0, 1), record_ordinal=0)
    values = []
    for lo, hi, key, pointer, occurrences, kind in (
        (9, 10, (5, 8), '//x', (1, 1), 'number'), (16, 17, (12, 15), '/x', (1,), 'number'),
        (23, 27, (18, 22), '/~01', (1,), 'boolean'), (32, 38, (28, 31), '/~1', (1,), 'string'),
        (48, 51, (44, 47), '/p/x', (1, 1), 'string'), (62, 65, (58, 61), '/p/y', (2, 1), 'string'),
        (70, 73, (66, 69), '/p/x', (2, 1), 'string'),
    ):
        location = replace(row, pointer=pointer, occurrences=occurrences)
        changes = (ValueSubstitution(span(34, 36), '\n'),) if pointer == '/~1' else ()
        values.append(RecordValue(kind, span(lo, hi), source, location, span(*key),
                                  quoted=kind == 'string', substitutions=changes))
    record = unit('record', 0, len(source.text), (0, 1), row=0, values=tuple(values))
    parent = replace(row, pointer='/p', occurrences=(2,))
    note = ReaderNote('recovered', 'duplicate key', parent, 1, 'keys', span(53, 56))
    return ReaderResult(source, 'records', (record,), notes=(note,),
                        retained_units=('//x: 1\n/x: 2\n/~01: true\n/~1: a\nb\n/p/x: L\n/p/y: R\n/p/x: S',))


def test_identical_leaf_pointers_belong_to_distinct_parents():
    result = pointer_ancestry_result()
    record, = result.units
    values = record.values
    case = CASES['pointer-ancestry']
    check_completeness(result, case)
    wrong_parent = replace(values[-1], location=values[-3].location)
    with pytest.raises(ValueError, match='pointer-ancestry'):
        check_completeness(replace(result, units=(replace(record, values=(*values[:-1], wrong_parent)),)), case)


def test_json_true_cannot_satisfy_an_expected_number_one():
    result = pointer_ancestry_result()
    record, = result.units
    one, *other_values = record.values
    rendered_true = replace(one, substitutions=(ValueSubstitution(one.spelling, 'true'),))
    wrong_record = replace(record, values=(rendered_true, *other_values))
    with pytest.raises(ValueError, match='decoded type'):
        check_completeness(replace(result, units=(wrong_record,)), CASES['pointer-ancestry'])


def test_multiline_csv_preserves_values_on_either_side_of_a_raw_row():
    source = doc('bins.csv')
    first = SourceLocation((1, 3), record_ordinal=0)
    last = SourceLocation((4, 5), record_ordinal=2)
    changes = (ValueSubstitution(span(15, 17), '"'), ValueSubstitution(span(21, 23), '"'))
    values = (RecordValue('string', span(8, 9), source, first),
              RecordValue('string', span(10, 24), source, first, quoted=True, substitutions=changes))
    final_values = (RecordValue('string', span(38, 39), source, last),
                    RecordValue('string', span(40, 49), source, last, quoted=True))
    head = unit('record', 8, 24, (1, 3), row=0, values=values)
    raw = unit('record', 25, 37, (3, 4), row=1)
    tail = unit('record', 38, 49, (4, 5), row=2, values=final_values)
    note = ReaderNote('recovered', 'expected 2 columns, found 3', raw.location, 3, 'columns', span(25, 38))
    result = ReaderResult(source, 'records', (head, raw, tail), notes=(note,),
                          retained_units=('row: 1\nid: 1\nnote: red\n"blue"', '2,wide,extra',
                                          'row: 3\nid: 3\nnote:  green '))
    case = CASES['quoted-and-raw-rows']
    check_completeness(result, case)
    for wrong in ((head, tail), (replace(head, values=values[::-1]), raw, tail),
                  (replace(head, values=(values[0], replace(values[1], substitutions=()))), raw, tail)):
        with pytest.raises(ValueError, match='quoted-and-raw-rows'):
            check_completeness(replace(result, units=wrong), case)


def test_mixed_lines_keep_good_objects_on_both_sides_of_two_omissions():
    source = doc('tags.jsonl')
    units = []
    for row, line, start, end, lo, hi, kind, pointer in (
        (0, 0, 0, 13, 7, 12, 'string', '/tag'),
        (1, 4, 22, 24, 22, 24, 'object', ''),
        (2, 5, 25, 38, 32, 37, 'string', '/tag'),
    ):
        lines = (line, line + 1)
        loc = SourceLocation(lines, record_ordinal=row, pointer=pointer, occurrences=(1,) if pointer else ())
        value = RecordValue(kind, span(lo, hi), source, loc, quoted=kind == 'string')
        units.append(unit('record', start, end, lines, row=row, values=(value,)))
    notes = (ReaderNote('omission', 'malformed JSON line', SourceLocation((2, 3)), 1, 'records', span(15, 19)),
             ReaderNote('omission', 'non-object JSON line', SourceLocation((3, 4)), 1, 'records', span(19, 22)))
    result = ReaderResult(source, 'records', units, notes=notes, reason='jsonl_parsed_with_issues',
                          retained_units=('/tag: ice', '{}', '/tag: ice'))
    case = CASES['mixed-lines']
    check_completeness(result, case)
    with pytest.raises(ValueError, match='mixed-lines'):
        check_completeness(replace(result, units=(units[0], units[2])), case)


def test_a_child_heading_and_its_written_link_stay_under_the_second_title():
    units = (unit('heading', 0, 7, (0, 1), level=1), unit('heading', 9, 16, (2, 3), level=1),
             unit('heading', 18, 26, (4, 5), level=2), unit('paragraph', 27, 51, (5, 6)))
    sections = (Section(span(0, 8), 'Upper', 1, None, 9, 9), Section(span(9, 17), 'Lower', 1, None, 18, 52),
                Section(span(18, 27), 'Stock', 2, 1, 52, 52))
    link = ReaderLink(span(31, 50), 'explicit', 'markdown', 'path', 'weights.md')
    result = ReaderResult(doc('shelves.md'), 'markdown', units, sections, (link,))
    case = CASES['second-title-child']
    check_completeness(result, case)
    with pytest.raises(ValueError, match='second-title-child'):
        check_completeness(replace(result, links=()), case)


def test_an_allowed_omission_needs_its_own_scoped_account():
    note = ReaderNote('omission', 'malformed JSON line', SourceLocation((0, 1)), 1, 'records', span(0, 4))
    case = CASES['malformed-lines']
    result = ReaderResult(doc('broken.jsonl'), 'records', notes=(note,), disposition='malformed',
                          reason='jsonl_no_valid_records')
    check_completeness(result, case)
    for notes in ((), (replace(note, span=span(1, 4)),), (replace(note, reason='bad bytes'),),
                  (replace(note, extent=None),), (note, note)):
        with pytest.raises(ValueError, match='malformed-lines'):
            check_completeness(replace(result, notes=notes), case)


def test_a_matching_omission_cannot_excuse_the_rest_of_a_fact():
    # The note accounts for "ba". The missing record still owes the final "d" of "bad".
    authored = CASES['malformed-lines']
    permission, = authored['allowed_omissions']
    case = dict(authored, allowed_omissions=[dict(permission, range=[0, 2], extent=2, measure='characters')])
    note = ReaderNote('omission', 'malformed JSON line', SourceLocation((0, 1)), 2, 'characters', span(0, 2))
    result = ReaderResult(doc('broken.jsonl'), 'records', notes=(note,), disposition='malformed',
                          reason='jsonl_no_valid_records')
    with pytest.raises(ValueError, match='missing record'):
        check_completeness(result, case)


@pytest.mark.parametrize(('case_id', 'filename', 'disposition', 'reason'), [
    ('null-root', 'null.json', 'unsupported', 'json_scalar_root'),
    ('empty-array', 'array.json', 'empty', 'json_empty_document'),
    ('depth-overflow-jsonl', 'overflow.jsonl', 'limit', 'JSON nesting limit exceeded (128 levels)'),
])
def test_whole_file_outcomes_have_no_units(case_id, filename, disposition, reason):
    result = ReaderResult(doc(filename), 'records', disposition=disposition, reason=reason)
    check_completeness(result, CASES[case_id])
    with pytest.raises(ValueError, match=case_id):
        check_completeness(replace(result, disposition='parsed'), CASES[case_id])


def test_a_front_matter_unit_is_text_even_if_it_is_the_only_unit():
    source = doc('recipe.md')
    front = unit('front matter', 0, len(source.text), (0, 4))
    case = CASES['front-matter-only']
    result = ReaderResult(source, 'markdown', (front,), title='Mint')
    check_completeness(result, case)
    link = ReaderLink(span(4, 8), 'explicit', 'markdown', 'path', 'Mint')
    with pytest.raises(ValueError, match='front-matter-only'):
        check_completeness(replace(result, links=(link,)), case)


def test_loose_and_structural_anchors_share_a_namespace():
    units = (unit('paragraph', 0, 8, (0, 1)), unit('list item', 10, 18, (2, 3)),
             unit('code', 20, 34, (4, 7)), unit('heading', 36, 42, (8, 9), level=1),
             unit('paragraph', 43, 49, (9, 10)), unit('heading', 51, 57, (11, 12), level=1),
             unit('paragraph', 58, 63, (12, 13)))
    sections = (Section(span(36, 43), 'Echo', 1, None, 51, 51),
                Section(span(51, 58), 'Echo', 1, None, 64, 64))
    anchors = (ReaderAnchor('echo', 0, None), ReaderAnchor('echo-1', 10, None),
               ReaderAnchor('echo-2', 36, 0), ReaderAnchor('echo-3', 51, 1))
    result = ReaderResult(doc('echo.md'), 'markdown', units, sections, anchors=anchors)
    check_completeness(result, CASES['loose-anchors'])
    with pytest.raises(ValueError, match='loose-anchors'):
        check_completeness(replace(result, anchors=anchors[1:]), CASES['loose-anchors'])


def test_damage_count_is_part_of_the_read():
    result = ReaderResult(doc('meter.txt'), 'text', (unit('paragraph', 0, 7, (0, 2)),))
    check_completeness(result, CASES['damaged-prose'])
    with pytest.raises(ValueError, match='damaged-prose'):
        check_completeness(replace(result, document=replace(result.document, replaced_count=0)), CASES['damaged-prose'])


def test_a_unit_inside_its_envelope_must_cover_each_whole_fact():
    # [0, 6) covers "Top" and "4�", but the second fact also includes the C at offset 6.
    result = ReaderResult(doc('meter.txt'), 'text', (unit('paragraph', 0, 6, (0, 2)),))
    with pytest.raises(ValueError, match='does not cover'):
        check_completeness(result, CASES['damaged-prose'])


def test_inventory_binds_every_input_and_names_native_reservations():
    assert MANIFEST['version'] == 1
    assert len(CASES) == len(MANIFEST['cases'])
    assert {ROOT / c['input'] for c in CASES.values()} == set((ROOT / 'inputs').iterdir())
    assert {r['format'] for r in MANIFEST['reserved_native'] if r['assertions']} == {'pdf', 'docx', 'pptx', 'html'}


@pytest.mark.parametrize('case', CASES.values(), ids=CASES.keys())
def test_authored_spelling_and_locations_against_the_capture(case):
    raw = (ROOT / case['input']).read_bytes()
    assert sha256(raw).hexdigest() == case['input_sha256']
    codec = 'utf-16' if raw.startswith(b'\xff\xfe') else 'utf-8'
    source = raw.decode(codec, errors='replace').replace('\r\n', '\n').replace('\r', '\n')
    assert sha256(source.encode()).hexdigest() == case['text_sha256']
    assert case['declaration'] in ('declared', 'discovered')
    assert isinstance(case['options'], dict)
    omissions = {o['id']: o for o in case['allowed_omissions']}
    lines = [0]
    for line in source.splitlines(keepends=True):
        lines.append(lines[-1] + len(line))
    for expected in case['units']:
        start, end = expected['range']
        first, last = expected['lines']
        assert lines[first] <= start < end <= lines[last]
        assert expected['facts']
        for fact in expected['facts']:
            lo, hi = fact['range']
            assert start <= lo <= hi <= end
            assert lo < hi or ('column' in fact and fact['value'] == '')
            assert source[lo:hi] == fact['spelling']
            if 'allow' in fact:
                omission = omissions[fact['allow']]
                assert omission['reason'] and omission['range'][0] <= lo < hi <= omission['range'][1]
            if 'pointer' in fact:
                assert all(i >= 1 for i in fact['occurrences'])
                assert json.loads(source[lo:hi]) == fact['value']
            if fact.get('key') is not None:
                key_start, key_end = fact['key']
                key = json.loads(source[key_start:key_end])
                assert fact['pointer'].endswith('/' + key.replace('~', '~0').replace('/', '~1'))
