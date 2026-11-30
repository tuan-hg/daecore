"""Text packing through the public readers, counter, and passage range map."""
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel, WordPiece
from tokenizers.normalizers import NFD
from tokenizers.pre_tokenizers import ByteLevel, Split

from daecore.chunk_identity import passage_content_hash
from daecore.chunking.counter import CompositeTotalTokenCounter, TokenBatch
from daecore.chunking.packer import PackingLimit, pack_text
from daecore.documents.fidelity import check_completeness
from daecore.documents.markdown_reader import read_declared_prose, read_markdown
from daecore.documents.markup_reader import read_markup
from daecore.documents.plaintext_reader import read_plaintext
from daecore.documents.ranges import TextRange
from daecore.input_budget import parsing_budget
from daecore.storage.index.search_atoms import exact_text_sha256


@pytest.fixture
def counter():
    tokenizer = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    tokenizer.pre_tokenizer = Split('', behavior='isolated')
    return CompositeTotalTokenCounter(encoders={'chars': tokenizer}, artifact_sha256={'chars': 'chars'})


def pack(reader, counter, limit, path='sample.md', workspace='library'):
    return pack_text(reader, counter=counter, max_total_tokens=limit,
                     workspace_id=workspace, source_path=path)


def test_impossible_prefix_search_spends_the_shared_work_budget(counter):
    class NeverFits:
        calls = 0
        offset_tokenizer = counter.offset_tokenizer

        def measure_batch(self, texts, *, offset_tokenizer=None):
            self.calls += 1
            offsets = counter.measure_batch(texts, offset_tokenizer=offset_tokenizer).offsets if offset_tokenizer else None
            return TokenBatch((100,) * len(texts), offsets)

    meter = NeverFits()
    reader = read_plaintext(b'x' * 8000, 'x.txt', {'title_from_filename': False})
    with parsing_budget('x.txt') as budget:
        budget.work = 25_000
        result = pack(reader, meter, 8)
    assert meter.calls < 40
    assert result.passages == () and result.limit.position == 0
    assert result.limit.cause == 'file_limit' and 'work limit' in result.limit.reason


def test_packing_preserves_an_expired_file_deadline(counter):
    reader = read_plaintext(b'large ' * 100, 'x.txt')
    with parsing_budget('x.txt') as budget:
        budget.deadline = 0
        result = pack(reader, counter, 20)
    assert result.passages == () and result.limit.cause == 'time_limit'


def test_subtree_fit_threshold_in_both_directions_is_local(counter):
    def render(extra):
        raw = f'# Tree\n{extra}\n## A\nleft\n## B\nright\n# Other\nstable\n'.encode()
        reader = read_markdown(raw, 'tree.md')
        return pack(reader, counter, 41).passages

    small, large, restored = render('oak'), render('cedar ' * 7), render('oak')
    assert [p.section_path for p in small] == [('Tree',), ('Other',)]
    assert '## A\nleft\n## B\nright' in small[0].passage.text
    assert [(p.section_path, p.passage_id) for p in restored] == [(p.section_path, p.passage_id) for p in small]
    assert large[-1].passage_id == restored[-1].passage_id
    assert [p.section_path for p in large if len(p.section_path) == 2] == [('Tree', 'A'), ('Tree', 'B')]
    assert all('left' not in p.passage.text or 'right' not in p.passage.text for p in large)


@pytest.mark.parametrize('block', ['A | B\n--|--\nred | blue\n', '~~~py\nprint(123456)\n~~~\n'])
def test_whole_table_or_fence_sheds_frame_before_cutting(block, counter):
    reader = read_markdown(('# Heading\n\n' + block).encode(), 'sample.md')
    heading, unit = reader.units
    assert unit.kind in ('table', 'code')
    pieces = pack(reader, counter, len(block)).passages
    assert [p.unit_range for p in pieces] == [(0, 1), (1, 2)]
    assert pieces[1].passage.text == block
    assert pieces[1].passage.runs[0].origin == unit.span
    assert any(r.origin == heading.span and r.kind == 'literal' for r in pieces[0].passage.runs)


@pytest.mark.parametrize(('width', 'repeated'), [(19, True), (20, False)])
def test_overlap_admitted_only_with_room_for_next_whole_unit(counter, width, repeated):
    raw = ('A' * 18 + '\n\nx\n\n' + 'b' * width).encode()
    reader = read_plaintext(raw, 'note.txt', {'title_from_filename': False})
    first, second = pack(reader, counter, 22).passages
    assert first.passage.text == 'A' * 18 + '\n\nx\n'
    assert second.passage.text == ('x\n\n' if repeated else '') + 'b' * width
    assert second.unit_range == (2 - int(repeated), 3)


def test_fresh_passage_sheds_optional_frame_before_an_overlap_that_fits(counter):
    reader = read_plaintext(('a' * 15 + '\n\nx\n\n' + 'b' * 19).encode(), 'f.txt')
    before, after = pack(reader, counter, 22).passages
    assert before.passage.text == 'f\n' + 'a' * 15 + '\n\nx\n'
    assert after.passage.text == 'x\n\n' + 'b' * 19
    assert after.unit_range == (1, 3)


def test_whole_unit_over_a_tenth_is_left_out_even_when_it_would_fit(counter):
    reader = read_plaintext(('a' * 20 + '\n\ntail\n\n' + 'b' * 7).encode(), 'f.txt',
                            {'title_from_filename': False})
    first, second = pack(reader, counter, 30).passages
    assert first.unit_range == (0, 2) and first.passage.text.endswith('tail\n')
    assert second.unit_range == (2, 3) and second.passage.text == 'b' * 7


def test_reader_gap_stays_disjoint_across_a_join(counter):
    reader = read_markdown(b'same\n\n---\n\nsame', 'n.md', {'title_from_filename': False})
    item, = pack(reader, counter, 32).passages
    passage = item.passage
    assert passage.text == 'same\n\nsame'
    mapping = reader.document.map_range(TextRange('passage', 0, len(passage.text)), 'document', passage=passage)
    assert mapping.exact is None
    assert [p.target for p in mapping.parts if p.kind == 'literal'] == [u.span for u in reader.units]


def test_continuations_consume_source_and_never_overlap_a_fragment(counter):
    reader = read_plaintext(('A' * 18 + '\n\nx\n\n' + 'b' * 48 + '\n\nz').encode(), 'note.txt')
    result = pack(reader, counter, 22)
    verify_projection(reader, result, counter, 22)
    spans = [r.origin for p in result.passages for r in p.passage.runs if r.kind == 'literal']
    for i in range(reader.units[2].span.start, reader.units[2].span.end):
        assert sum(s.start <= i < s.end for s in spans) == 1


def test_second_tokenizer_cannot_fit_one_new_character_discards_prior_passages():
    vocab = {c: i for i, c in enumerate(ByteLevel.alphabet())}
    byte = Tokenizer(BPE(vocab=vocab, merges=[]))
    byte.pre_tokenizer = ByteLevel(add_prefix_space=False)
    char = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    char.pre_tokenizer = Split('', behavior='isolated')
    counters = CompositeTotalTokenCounter(encoders={'chars': char, 'bytes': byte},
                                          artifact_sha256={'chars': 'a', 'bytes': 'b'})
    reader = read_plaintext('a\n\nq🦊'.encode(), 'note.txt')
    result = pack(reader, counters, 3)
    assert result.passages == ()
    assert isinstance(result.limit, PackingLimit)
    assert (result.limit.position, result.limit.cause) == (4, 'file_limit')


def test_source_units_and_final_renderings_are_each_measured_as_a_batch():
    class RecordingCounter(CompositeTotalTokenCounter):
        def measure_batch(self, texts, *, offset_tokenizer=None):
            calls.append((list(texts), offset_tokenizer))
            return super().measure_batch(texts, offset_tokenizer=offset_tokenizer)

    calls = []
    chars = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    chars.pre_tokenizer = Split('', behavior='isolated')
    counter = RecordingCounter(encoders={'chars': chars}, artifact_sha256={'chars': 'a'})
    reader = read_markdown(b'# Left\nmap\n# Right\nlist\n', 'guide.md')
    result = pack(reader, counter, 64)
    assert calls[0] == (['# Left\n', 'map\n', '# Right\n', 'list\n'], 'chars')
    assert calls[-1] == ([p.passage.text for p in result.passages], None)
    assert len(calls[-1][0]) == 2 and all(p.passage.runs[0].kind == 'generated' for p in result.passages)


def test_rejected_shortest_prefix_cannot_prove_no_fit():
    def words(pieces):
        return Tokenizer(WordPiece(vocab={p: i for i, p in enumerate(['?', *pieces])}, unk_token='?'))

    proposer = words(['é', '##xy'])
    verifier = words(['e', '##\u0301', 'e\u0301x', '##y'])
    verifier.normalizer = NFD()
    counter = CompositeTotalTokenCounter(encoders={'chars': proposer, 'other': verifier},
                                         artifact_sha256={'chars': 'a', 'other': 'b'})
    assert counter.measure_batch(['é', 'éx', 'éxy']).totals == (2, 1, 2)
    reader = read_plaintext('éxy'.encode(), 'note.txt')
    assert [p.passage.text for p in pack(reader, counter, 1).passages] == ['éx', 'y']


def test_only_headings_and_a_lone_title_keep_the_authored_units(counter):
    headings = read_markdown(b'# Title\n## First\n## Second\n', 'sample.md')
    result = pack(headings, counter, 80)
    assert [p.section_path for p in result.passages] == [('Title',), ('Title', 'First'), ('Title', 'Second')]
    verify_projection(headings, result, counter, 80)
    lone = read_markdown(b'# A\n12345678901234', 'sample.md')
    whole, = pack(lone, counter, 18).passages
    assert whole.passage.text == lone.document.text and whole.unit_range == (0, 2)


def test_earlier_equal_passage_and_earlier_equal_heading_renumber_their_occurrences(counter):
    def pieces(text):
        return pack(read_markdown(text.encode(), 'sample.md'), counter, 7).passages

    original = pieces('entry!\n\nother!\n\nentry!\n')
    added = pieces('entry!\n\nentry!\n\nother!\n\nentry!\n')
    assert [p.occurrence for p in added] == [0, 1, 0, 2]
    assert added[0].passage_id == original[0].passage_id
    assert added[1].passage_id == original[2].passage_id != added[3].passage_id
    assert original[1].passage_id == added[2].passage_id
    assert len({p.relevance_target for p in (original[0], added[1], added[3])}) == 1

    def headings(text):
        return pack(read_markdown(text.encode(), 'sample.md'), counter, 64).passages

    before = headings('# East\none\n# East\ntwo\n')
    after = headings('# East\nnew\n# East\none\n# East\ntwo\n')
    assert [p.section_occurrence for p in after] == [0, 1, 2]
    for a, b in zip(before, after[1:], strict=True):
        assert a.passage.text == b.passage.text and a.text_sha256 == b.text_sha256
        assert a.passage_id != b.passage_id and a.relevance_target != b.relevance_target


def test_workspace_path_case_and_exact_outer_whitespace_bind_identity(counter):
    def one(raw, path='X.txt', workspace='library'):
        reader = read_plaintext(raw, path, {'title_from_filename': False})
        item, = pack(reader, counter, 64, path, workspace).passages
        assert item.text_sha256 == exact_text_sha256(item.passage.text)
        return item

    plain, spaced = one(b'x'), one(b' x')
    assert passage_content_hash(plain.passage.text) == passage_content_hash(spaced.passage.text)
    assert spaced.text_sha256 != plain.text_sha256
    group = [plain, spaced, one(b'x', path='x.txt'), one(b'x', workspace='workshop')]
    assert len({p.passage_id for p in group}) == len({p.relevance_target for p in group}) == 4


def test_frame_orders_lead_and_heading_path_and_does_not_count_authored_headings_as_frame(counter):
    raw = b'---\ntitle: Map\nsummary: tools\n---\n# Top\n## Tools\nbody\n'
    reader = read_markdown(raw, 'map.md', {'lead_field': 'summary'})
    result = pack(reader, counter, 512)
    assert [p.section_path for p in result.passages] == [(), ('Top',), ('Top', 'Tools')]
    child = result.passages[-1].passage
    assert child.text == 'Map — tools\nTop\nTools\n## Tools\nbody\n'
    assert [r.origin for r in child.runs if r.role == 'heading path'] == [s.span for s in reader.outline]


@pytest.mark.parametrize(('body', 'expected'), [
    ('First。after words more', 'First。'),
    ('abcdef\nghi jkl mno', 'abcdef\n'),
    ('abc def ghijkl', 'abc def '),
])
def test_prose_cuts_prefer_sentences_then_lines_then_words(body, expected, counter):
    reader = read_plaintext(body.encode(), 'note.txt', {'title_from_filename': False})
    first = pack(reader, counter, 10).passages[0]
    assert first.passage.text == expected


@pytest.mark.parametrize(('path', 'opening', 'closing', 'eof_closer'), [
    ('code.md', '~~~py', '~~~', True),
    ('code.md', '~~~py', '~~~', False),
    ('code.adoc', '----', '----', True),
    ('code.org', '#+BEGIN_SRC', '#+end_SRC', True),
])
def test_code_continuations_reopen_and_close_with_their_origin(path, opening, closing, eof_closer, counter):
    raw = (opening + '\n' + 'source line 12345\n' * 36 + (closing + '\n' if eof_closer else '')).encode()
    reader = READERS[Path(path).suffix](raw, path, {'title_from_filename': False})
    result = pack(reader, counter, 224, path)
    verify_projection(reader, result, counter, 224)
    assert len(result.passages) >= 3
    for i, item in enumerate(result.passages):
        runs = item.passage.runs
        if i:
            assert runs[0].role == 'reopened fence' and runs[0].text == opening + '\n'
            assert runs[0].origin == TextRange('document', 0, len(opening))
        if i < len(result.passages) - 1 or not eof_closer:
            assert runs[-1].role == 'closing fence' and runs[-1].text == closing
        else:
            assert runs[-1].kind == 'literal' and runs[-1].text.endswith(closing + '\n')
        assert all(r.text.endswith('\n') for r in runs if r.kind == 'literal')


def test_table_repeats_cells_from_the_header_and_trims_the_title_first(counter):
    raw = ('A | B\n--|--\n' + 'red 123 | blue 456\n' * 18).encode()
    reader = read_markdown(raw, 'an exceptionally long lead.md')
    result = pack(reader, counter, 96)
    verify_projection(reader, result, counter, 96)
    table, = reader.units
    assert len(result.passages) >= 3
    for item in result.passages[1:]:
        repeats = [r for r in item.passage.runs if r.role == 'table header']
        assert ''.join(r.text for r in repeats) == 'A | B\n--|--\n'
        assert {c.span for c in table.cells if c.row == 0} <= {r.origin for r in repeats}
        assert all(r.text.endswith('\n') for r in item.passage.runs if r.kind == 'literal')


def test_single_giant_code_line_carries_segment_labels_and_keeps_its_spaces(counter):
    text = '~~~\n' + ' xyz ' * 120 + '\n~~~\n'
    reader = read_markdown(text.encode(), 'code.md', {'title_from_filename': False})
    result = pack(reader, counter, 160)
    verify_projection(reader, result, counter, 160)
    middle = result.passages[2].passage
    assert any(r.role == 'segment label' and r.text.startswith('segment ') for r in middle.runs)
    assert any(r.role == 'reopened fence' for r in middle.runs)


def test_a_marker_written_inside_indented_code_does_not_create_a_fence(counter):
    raw = ('    ~~~py\n' + '    source line\n' * 40 + '    ~~~\n').encode()
    reader = read_markdown(raw, 'example.md')
    unit, = reader.units
    assert unit.kind == 'code'
    result = pack(reader, counter, 100)
    verify_projection(reader, result, counter, 100)
    assert all(r.role not in ('reopened fence', 'closing fence') for p in result.passages for r in p.passage.runs)


FIXTURES = Path(__file__).parents[1] / 'fixtures'
FIDELITY = FIXTURES / 'parser' / 'fidelity'
READERS = {**dict.fromkeys(('.md', '.mdx', '.markdown'), read_markdown),
           **dict.fromkeys(('.rst', '.adoc', '.org'), read_markup),
           '.txt': read_plaintext, '.texinfo': read_declared_prose}
CASES = [case for case in json.loads((FIDELITY / 'manifest.json').read_bytes())['cases']
         if Path(case['input']).suffix in READERS]


def verify_projection(reader, result, counter, limit):
    assert result.limit is None
    text = reader.document.text
    locator_bytes = text.encode()
    seen = bytearray(len(text))
    last_end = 0
    for item in result.passages:
        passage = item.passage
        assert counter.count_total(passage.text) == item.total_tokens <= limit
        framing = ''.join(r.text for r in passage.runs if r.kind == 'generated' and r.role != 'separator')
        assert not framing or counter.count_total(framing) <= limit // 8
        at = 0
        source_ends = []
        for run in passage.runs:
            end = at + len(run.text)
            query = TextRange('passage', at, end)
            mapped = reader.document.map_range(query, 'document', passage=passage)
            if run.kind == 'literal':
                span = mapped.exact
                assert span == run.origin
                assert text[span.start:span.end] == passage.text[at:end] == run.text
                locator = reader.document.map_range(query, 'locator', passage=passage).exact
                assert locator_bytes[locator.start:locator.end] == run.text.encode()
                seen[span.start:span.end] = bytes([1]) * (span.end - span.start)
                source_ends.append(span.end)
            else:
                assert mapped.exact is None and run.kind == 'generated' and run.role
            at = end
        assert at == len(passage.text)
        assert max(source_ends) > last_end
        last_end = max(source_ends)
    for unit in reader.units:
        assert all(seen[unit.span.start:unit.span.end]), unit


@pytest.mark.parametrize('case', CASES, ids=[case['id'] for case in CASES])
def test_manifest_facts_and_their_passages(case, counter):
    path = FIDELITY / case['input']
    reader = READERS[path.suffix](path.read_bytes(), path.name, case['options'])
    check_completeness(reader, case)
    verify_projection(reader, pack(reader, counter, 64, path.name), counter, 64)


@pytest.mark.parametrize('path', sorted(p.relative_to(FIXTURES) for p in FIXTURES.rglob('*')
                                        if READERS.get(p.suffix.lower()) in (read_markdown, read_markup)), ids=str)
def test_every_markup_fixture_maps_its_runs_and_covers_every_unit(path, counter):
    reader = READERS[path.suffix.lower()]((FIXTURES / path).read_bytes(), path.name)
    verify_projection(reader, pack(reader, counter, 64, str(path)), counter, 64)
