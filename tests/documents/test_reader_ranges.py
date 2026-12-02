"""The location of a reader fact survives decoding, rendering and subdivision."""
import codecs
import re
import tracemalloc
from array import array
from collections.abc import Sequence
from cProfile import Profile
from hashlib import sha256

import pytest

from daecore.documents.model import (
    DocumentUnit,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    RecordValue,
    Section,
    SourceLocation,
    TableCell,
    ValueSubstitution,
)
from daecore.documents.ranges import DocumentText, Passage, PassageRun, TextRange


def test_split_round_trip_selects_second_identical_paragraph_in_marked_input():
    raw = codecs.BOM_UTF16_LE + 'A😀\r\n\r\nA😀'.encode('utf-16-le')
    document = DocumentText.from_bytes(raw)
    assert document.text == 'A😀\n\nA😀'
    assert document.input_digest == sha256(raw).digest()
    second = Passage.literal(document, 4, 6)
    face = second.slice(1, 2)
    assert face.text == '😀'
    assert document.map_range(TextRange('document', 5, 6), 'passage', passage=face).exact == TextRange('passage', 0, 1)
    for space, bounds in [('locator', (8, 12)), ('raw', (18, 22))]:
        target = TextRange(space, *bounds)
        assert document.map_range(TextRange('passage', 0, 1), space, passage=face).exact == target
        assert document.map_range(target, 'passage', passage=face).exact == TextRange('passage', 0, 1)
        with pytest.raises(ValueError):
            document.map_range(TextRange(space, bounds[0] + 1, bounds[1]), 'document')
    assert document.map_range(TextRange('raw', 8, 12), 'document').exact == TextRange('document', 2, 3)
    assert document.map_range(TextRange('raw', 0, 2), 'document').exact is None
    newline = Passage.literal(document, 0, 6).slice(2, 3)
    assert document.map_range(TextRange('passage', 0, 1), 'raw', passage=newline).exact == TextRange('raw', 8, 12)
    for offset in (6, 10):  # Between the surrogate pair and between CR and LF.
        with pytest.raises(ValueError):
            document.map_range(TextRange('raw', offset, 12), 'passage', passage=newline)


@pytest.mark.parametrize(('raw', 'spelling', 'value'), [
    (b'a\\nb', (1, 3), '\n'),
    (b'a""b', (1, 3), '"'),
    (b'a&amp;b', (1, 6), '&'),
])
def test_splitting_rendered_field_preserves_each_spelling(raw, spelling, value):
    document = DocumentText.from_bytes(raw)
    start, end = spelling
    field = Passage.join(Passage.literal(document, 0, start), Passage.value(document, value, start, end),
                         Passage.literal(document, end, end + 1))
    assert field.text == 'a' + value + 'b'
    split = field.slice(1, 3)
    assert split.text == value + 'b'
    result = document.map_range(TextRange('passage', 0, 2), 'locator', passage=split)
    assert result.exact is None
    assert [(p.kind, p.target) for p in result.parts] == [
        ('value', TextRange('locator', start, end)), ('literal', TextRange('locator', end, end + 1))]
    # Even the second character inside the source spelling identifies the decoded value.
    result = document.map_range(TextRange('raw', start + 1, end), 'passage', passage=split)
    assert result.exact is None
    assert result.parts[0].target == TextRange('passage', 0, 1)


def test_slice_inside_a_multi_character_transformation_keeps_only_origin_evidence():
    document = DocumentText.from_bytes(b'&fjlig;')
    part = Passage.value(document, 'fj', 0, 7).slice(1, 2)
    assert part.text == 'j'
    result = document.map_range(TextRange('passage', 0, 1), 'document', passage=part)
    assert result.exact is None
    assert result.parts[0].target == TextRange('document', 0, 7)


def test_generated_interior_runs_stay_generated_after_slicing_and_rejoining():
    document = DocumentText.from_bytes(b'H\n' + b'\x60' * 3 + b'\nline1\nline2')
    passage = Passage.join(Passage.literal(document, 6, 11),
                           Passage.generated(document, 'H', 'repeated header', origin=(0, 1)),
                           Passage.generated(document, '\x60' * 3, 'reopened fence', origin=(2, 5)),
                           Passage.literal(document, 12, 17))
    joined = Passage.join(passage.slice(0, 7), passage.slice(7, len(passage.text)))
    result = document.map_range(TextRange('passage', 5, 9), 'raw', passage=joined)
    assert result.exact is None
    for index in range(5, 9):
        role, origin = ('repeated header', (0, 1)) if index == 5 else ('reopened fence', (2, 5))
        unit = document.map_range(TextRange('passage', index, index + 1), 'raw', passage=joined)
        assert [(p.kind, p.role, p.target) for p in unit.parts] == [('generated', role, TextRange('raw', *origin))]
    reverse = document.map_range(TextRange('document', 0, 1), 'passage', passage=joined)
    assert reverse.exact is None
    assert reverse.parts[0].target == TextRange('passage', 5, 6)


def test_a_line_its_decoder_wrote_keeps_its_role_when_cut_and_mapped_either_way():
    document = DocumentText.from_bytes(b'Page 1\n\nLinks: guide.pdf')
    line = Passage.literal(document, 8, 24, role='links')
    piece = line.slice(0, 5)
    assert [(run.text, run.kind, run.role, run.origin) for run in piece.runs] == [
        ('Links', 'literal', 'links', TextRange('document', 8, 13))]
    forward = document.map_range(TextRange('passage', 0, 5), 'locator', passage=piece)
    back = document.map_range(TextRange('locator', 8, 13), 'passage', passage=piece)
    assert [(part.kind, part.role) for part in (*forward.parts, *back.parts)] == [('literal', 'links')] * 2
    with pytest.raises(ValueError, match='document spelling'):
        Passage.literal(document, 8, 24, role='')


def test_discontinuous_missing_and_repeated_text_cannot_be_one_exact_quote():
    document = DocumentText.from_bytes(b'aa--aa')
    first = Passage.literal(document, 0, 2)
    second = Passage.literal(document, 4, 6)
    passage = Passage.join(first, second)
    assert document.map_range(TextRange('passage', 0, 4), 'locator', passage=passage).exact is None
    assert document.map_range(TextRange('document', 0, 6), 'passage', passage=passage).exact is None
    twice = Passage.join(second, second)
    result = document.map_range(TextRange('document', 4, 6), 'passage', passage=twice)
    assert [part.target for part in result.parts] == [TextRange('passage', 0, 2), TextRange('passage', 2, 4)]
    assert result.exact is None


def test_literal_run_rejects_text_from_the_wrong_slice():
    document = DocumentText.from_bytes(b'10 -> 20')
    run = PassageRun('20', 'literal', TextRange('document', 0, 2))
    with pytest.raises(ValueError):
        Passage(document, (run,))


def test_join_rejects_other_document_even_when_literal_slices_match():
    first = Passage.literal(DocumentText.from_bytes(b'red apple'), 0, 3)
    second = Passage.literal(DocumentText.from_bytes(b'red pear'), 0, 3)
    assert first.text == second.text == 'red'
    with pytest.raises(ValueError):
        Passage.join(first, second)


def test_equal_captures_keep_their_own_passages_after_a_raw_lookup():
    raw = b'red\r\napple'
    first = DocumentText.from_bytes(raw)
    second = DocumentText.from_bytes(raw)
    assert first == second
    original_hash = hash(first)
    assert original_hash == hash(second)

    newline = TextRange('document', 3, 4)
    assert first.map_range(newline, 'raw').exact == TextRange('raw', 3, 5)
    assert first == second
    assert hash(first) == hash(second) == original_hash

    lf = DocumentText.from_bytes(b'red\napple')
    assert lf.text == first.text
    assert lf != first

    word = Passage.literal(first, 0, 3)
    with pytest.raises(ValueError, match='different documents'):
        Passage.join(word, Passage.literal(second, 4, 9))
    with pytest.raises(ValueError, match='another document'):
        second.map_range(TextRange('passage', 0, 3), 'document', passage=word)


def test_import_members_bind_all_and_only_their_own_words():
    document = DocumentText.from_bytes('é\r\n😀\r\né'.encode())
    source = ReaderResult(document, 'markdown', units=(
        DocumentUnit('paragraph', TextRange('document', 0, 3), SourceLocation(lines=(0, 2))),
        DocumentUnit('paragraph', TextRange('document', 4, 5), SourceLocation(lines=(2, 3)))))
    for unit, expected in zip(source.units, [(0, 7), (8, 10)], strict=True):
        words = Passage.literal(document, unit.span.start, unit.span.end)
        # Force a split within a member, then add its generated import lead.
        member = Passage.join(Passage.generated(document, 'lead\n\n', 'frame'), words.slice(0, 1),
                              words.slice(1, len(words.text)))
        whole = document.map_range(TextRange('passage', 0, len(member.text)), 'locator', passage=member)
        assert whole.exact is None and whole.parts[0].target is None
        span = document.map_range(TextRange('passage', 6, len(member.text)), 'locator', passage=member).exact
        assert span == TextRange('locator', *expected)
        assert document.text.encode()[span.start:span.end].decode() == member.text[6:]


@pytest.mark.parametrize(('prefix', 'encoding'), [
    (codecs.BOM_UTF16_LE, 'utf-16-le'), (codecs.BOM_UTF16_BE, 'utf-16-be'),
    (codecs.BOM_UTF32_LE, 'utf-32-le'), (codecs.BOM_UTF32_BE, 'utf-32-be'),
    (codecs.BOM_UTF8, 'utf-8'),
])
def test_raw_mapping_keeps_second_mark_and_distinguishes_literal_replacement(prefix, encoding):
    raw = prefix + '\ufeff\r\n\ufffd'.encode(encoding) + b'\xff'
    document = DocumentText.from_bytes(raw)
    assert document.text == '\ufeff\n\ufffd\ufffd'
    assert (document.replaced_count, document.first_replacements) == (1, (4,))
    assert document.map_range(TextRange('document', 3, 4), 'raw').parts[0].target == TextRange(
        'raw', len(raw) - 1, len(raw))
    assert document.map_range(TextRange('raw', len(raw) - 1, len(raw)), 'document').exact is None


def test_native_units_carry_structure_without_a_fictitious_raw_offset():
    document = DocumentText.native('Slide 1\n# literal', input_digest=sha256(b'slide package').digest())
    location = SourceLocation(slide=1, block=2)
    title = TextRange('document', 0, 7)
    body = TextRange('document', 8, 17)
    source = ReaderResult(document, 'text', units=(
        DocumentUnit('heading', title, SourceLocation(slide=1), level=7, generated_role='label'),
        DocumentUnit('table', body, location, cells=(TableCell(body, 0, 0, column_span=2),))),
        outline=(Section(title, 'Slide 1', level=7, parent=None, own_end=17, subtree_end=17),))
    assert source.units[1].cells[0].span == body
    assert source.outline[0].level == 7
    assert not document.map_range(body, 'raw').parts
    with pytest.raises(ValueError):
        ReaderResult(document, 'records', units=(DocumentUnit('record', TextRange('raw', 0, 1), location),))


def test_reader_value_keeps_key_and_spelling_when_used_in_a_search_passage():
    document = DocumentText.from_bytes(b'{"k":"A\\nB"}')
    location = SourceLocation(record_ordinal=0, pointer='/k', occurrences=(1,))
    value = RecordValue('string', TextRange('document', 5, 11), document, location, key=TextRange('document', 1, 4),
                        quoted=True, substitutions=(ValueSubstitution(TextRange('document', 7, 9), '\n'),))
    unit = DocumentUnit('record', TextRange('document', 0, 12), location, values=(value,))
    source = ReaderResult(document, 'records', units=(unit,))
    packed = Passage.join(Passage.generated(document, 'k: ', 'label', origin=(1, 4)), source.units[0].values[0].rendered)
    assert packed.text == 'k: A\nB'
    result = document.map_range(TextRange('passage', 3, 6), 'locator', passage=packed)
    assert result.exact is None
    assert [p.target for p in result.parts] == [TextRange('locator', 6, 7), TextRange('locator', 7, 9),
                                                TextRange('locator', 9, 10)]


def test_reader_link_and_recovery_note_share_normalized_document_coordinates():
    document = DocumentText.from_bytes('é\r\nref'.encode())
    span = TextRange('document', 2, 5)
    link = ReaderLink(span, 'explicit', 'html', 'path', 'ref')
    recovery = ReaderNote('recovered', 'missing end tag', SourceLocation(lines=(1, 2)), None, 'tags', span)
    reader = ReaderResult(document, 'text', links=(link,), notes=(recovery,))
    assert document.map_range(reader.links[0].span, 'locator').exact == TextRange('locator', 3, 6)
    assert document.map_range(reader.notes[0].span, 'raw').exact == TextRange('raw', 4, 7)


def test_ordinary_read_and_repeat_raw_lookup_do_bounded_work():
    # Plenty of CRLF lines, one non-ASCII character. Doubling line length should
    # not require a Python call for each extra ASCII character.
    raw = ('—' + ('p' * 240 + '\r\n') * 256).encode()
    with Profile() as read:
        document = DocumentText.from_bytes(raw)
        tail = TextRange('document', len(document.text) - 1, len(document.text))
        assert document.map_range(tail, 'locator').exact.end == len(raw) - 256
    calls = sum(entry.callcount for entry in read.getstats())
    assert calls < len(raw) // 8
    last_crlf = TextRange('raw', len(raw) - 2, len(raw))
    assert document.map_range(tail, 'raw').exact == last_crlf
    with Profile() as repeat:
        assert document.map_range(last_crlf, 'document').exact == tail
    assert sum(entry.callcount for entry in repeat.getstats()) < len(raw) // 8


def test_reading_record_values_only_builds_runs_for_the_requested_field():
    document = DocumentText.from_bytes(b'word,word,word')
    location = SourceLocation(record_ordinal=0)
    with Profile() as reading:
        values = tuple(RecordValue('string', TextRange('document', start, start + 4), document, location)
                       for start in (0, 5, 10))
        row = DocumentUnit('record', TextRange('document', 0, 14), location, values=values)
        reader = ReaderResult(document, 'records', units=(row,))
    constructors = {Passage.__init__.__code__, PassageRun.__init__.__code__}
    assert not any(entry.code in constructors for entry in reading.getstats())
    with Profile() as rendering:
        selected = reader.units[0].values[1].rendered
    assert {entry.code for entry in rendering.getstats()} >= constructors
    assert selected.text == 'word'
    assert document.map_range(TextRange('passage', 0, 4), 'document', passage=selected).exact == TextRange(
        'document', 5, 9)


def test_csv_value_derives_each_doubled_quote_from_its_own_spelling():
    document = DocumentText.from_bytes(b'"a""b""c"')
    first = ValueSubstitution(TextRange('document', 2, 4), '"')
    second = ValueSubstitution(TextRange('document', 5, 7), '"')
    spelling = TextRange('document', 0, 9)
    location = SourceLocation(record_ordinal=0)
    value = RecordValue('string', spelling, document, location, quoted=True, substitutions=(first, second))
    split = value.rendered.slice(2, 4)
    assert split.text == 'b"'
    mapped = document.map_range(TextRange('passage', 0, 2), 'document', passage=split)
    assert mapped.exact is None
    assert [(p.kind, p.target) for p in mapped.parts] == [('literal', TextRange('document', 4, 5)),
                                                          ('value', second.spelling)]
    with pytest.raises(ValueError):
        RecordValue('string', spelling, document, location, quoted=True, substitutions=(second, first))


@pytest.mark.parametrize('quote_offset', [0, 4], ids=['opening', 'closing'])
def test_quoted_value_excludes_each_delimiter_from_its_content(quote_offset):
    document = DocumentText.from_bytes(b'"red"')
    spelling = TextRange('document', 0, 5)
    location = SourceLocation(record_ordinal=0)
    assert RecordValue('string', spelling, document, location, quoted=True).rendered.text == 'red'

    change = ValueSubstitution(TextRange('document', quote_offset, quote_offset + 1), 'x')
    with pytest.raises(ValueError):
        RecordValue('string', spelling, document, location, quoted=True, substitutions=(change,))


def test_offset_backed_reader_result_fits_the_large_csv_memory_budget():
    # This hand-built result uses the rows and budget of the parser's 50,000-row
    # gate. Its only retained row index is an array of offsets into the document.
    raw = ('id,summary,status\n' + ''.join(
        f'{i},record {i} carries bounded descriptive content,active\n' for i in range(50_000)
    )).encode()

    class Rows(Sequence):
        def __len__(self):
            return len(starts) - 1

        def __getitem__(self, index):
            if isinstance(index, slice):
                return tuple(self[i] for i in range(*index.indices(len(self))))
            if index < 0:
                index += len(self)
            if not 0 <= index < len(self):
                raise IndexError(index)
            start, end = starts[index], starts[index + 1] - 1
            left = document.text.index(',', start, end)
            right = document.text.index(',', left + 1, end)
            location = SourceLocation(record_ordinal=index, lines=(index + 1, index + 2))
            values = tuple(RecordValue('string', TextRange('document', a, b), document, location)
                           for a, b in ((start, left), (left + 1, right), (right + 1, end)))
            return DocumentUnit('record', TextRange('document', start, end), location, values=values)

    tracemalloc.start()
    try:
        document = DocumentText.from_bytes(raw)
        starts = array('I', (match.end() for match in re.finditer('\n', document.text)))
        result = ReaderResult(document, 'records', units=Rows())
        assert len(result.units) == 50_000
        assert result.units[0].values[0].rendered.text == '0'
        assert result.units[-1].values[1].rendered.text == 'record 49999 carries bounded descriptive content'
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(raw) + peak < 6 * len(raw)


def test_validation_cannot_silently_consume_a_record_reader():
    document = DocumentText.from_bytes(b'x')
    row = DocumentUnit('record', TextRange('document', 0, 1), SourceLocation(record_ordinal=0))
    with pytest.raises(ValueError, match='repeatable sequence'):
        ReaderResult(document, 'records', units=iter((row,)))


def test_reader_result_rejects_units_in_reverse_document_order():
    document = DocumentText.from_bytes(b'first\nsecond')
    first = DocumentUnit('paragraph', TextRange('document', 0, 5), SourceLocation(lines=(0, 1)))
    second = DocumentUnit('paragraph', TextRange('document', 6, 12), SourceLocation(lines=(1, 2)))
    assert ReaderResult(document, 'text', units=(first, second)).units == (first, second)
    with pytest.raises(ValueError):
        ReaderResult(document, 'text', units=(second, first))
