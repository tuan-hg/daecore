"""File metadata, member frames and the source bytes that can prove each memory."""
import codecs
from hashlib import sha256
from pathlib import PurePath

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Split

from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.chunking.import_packer import pack_import
from daecore.documents.import_markdown import read_import_markdown
from daecore.documents.ranges import TextRange
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES, DocumentLimitExceeded, parsing_budget
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES


@pytest.fixture
def counter():
    chars = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    chars.pre_tokenizer = Split('', behavior='isolated')
    return CompositeTotalTokenCounter(encoders={'chars': chars}, artifact_sha256={'chars': 'a'})


def members(file, counter, limit=512):
    result = pack_import(file, counter=counter, max_total_tokens=limit,
                         member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert result.limit is None
    data = file.outline.text.encode()
    for index, m in enumerate(result.members):
        assert m.index == index
        assert m.content == m.passage.text
        assert m.chunk_hash == 'sha256:' + sha256(m.content.encode()).hexdigest()
        assert m.total_tokens == counter.count_total(m.content) <= limit
        body = TextRange('passage', m.header_length, len(m.content))
        assert m.passage.document.map_range(body, 'locator', passage=m.passage).exact == (
            TextRange('locator', m.words_start, m.words_end))
        words = m.content[m.header_length:]
        assert words.strip() and words.encode() == data[m.words_start:m.words_end]
        assert not m.header_length or m.content[:m.header_length].endswith('\n\n')
        assert not m.header_length or counter.count_total(m.content[:m.header_length]) <= limit // 8
        if index:
            assert m.words_end > result.members[index - 1].words_end
    return result.members


def test_import_uses_one_text_per_batch_without_changing_the_shared_counter():
    class ObservedTokenizer:
        def __init__(self):
            self.tokenizer = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
            self.tokenizer.pre_tokenizer = Split('', behavior='isolated')
            self.batches = []

        def encode_batch(self, texts, *, add_special_tokens):
            self.batches.append(list(texts))
            return self.tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)

    encoder = ObservedTokenizer()
    counter = CompositeTotalTokenCounter(encoders={'chars': encoder}, artifact_sha256={'chars': 'a'})
    file = read_import_markdown(('## Notes\n\n' + 'café 🦊\n\n' * 40).encode(), 'MEMORY.md')
    packed = pack_import(file, counter=counter, max_total_tokens=48, member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert packed.limit is None and len(packed.members) > 1
    assert encoder.batches and all(len(batch) == 1 for batch in encoder.batches)
    texts = [m.content for m in packed.members]
    assert encoder.batches[-len(texts):] == [[text] for text in texts]
    encoder.batches.clear()
    assert counter.measure_batch(texts).totals == tuple(m.total_tokens for m in packed.members)
    assert encoder.batches == [texts]


def test_file_metadata_and_written_heading_frame_have_distinct_coordinates(counter):
    text = '---\nname: Atlas\ndescription: file summary\n---\n# Café\n  ## *Nœud*  \n\nété🦊\n'
    raw = codecs.BOM_UTF16_BE + text.replace('\n', '\r\n').encode('utf-16-be')
    file = read_import_markdown(raw, 'file.md')
    assert (file.title, file.description, file.outline.text) == ('Atlas', 'file summary', text)
    assert file.document.input_digest == sha256(raw).digest()
    member, = members(file, counter)
    frame = '# Café\n\n  ## *Nœud*  \n\n'
    assert (member.content, member.header_length, member.section_path) == (
        frame + 'été🦊', len(frame), '# Café >   ## *Nœud*  ')
    start = text.encode().index('été'.encode())
    assert (member.words_start, member.words_end) == (start, start + len('été🦊'.encode()))
    assert [file.document.text[r.origin.start:r.origin.end] for r in member.passage.runs if r.kind == 'generated'] == [
        '# Café', '  ## *Nœud*  ']


@pytest.mark.parametrize('text', [
    '# Empty\n## Also empty\n##### Still empty\n',
    '---\ntitle: File alone\ndescription: Only file metadata\n---\n',
    '\n',
])
def test_no_member_for_headings_or_metadata_alone(text, counter):
    assert members(read_import_markdown(text.encode(), 'f.md'), counter) == ()


@pytest.mark.parametrize(('text', 'title'), [
    # A field written twice names nothing, and a blank description is no description.
    ('---\ntitle: One\ntitle: Two\nname: Named\ndescription: "  "\n---\n# Heading\n\nwords\n', 'Named'),
    # Only a top-level heading can name the file.
    ('---\ndescription: a\ndescription: b\n---\n## Second\n\nwords\n', 'notes'),
])
def test_repeated_or_blank_fields_and_lower_headings_never_name_the_file(text, title):
    file = read_import_markdown(text.encode(), 'notes.md')
    assert (file.title, file.description) == (title, None)


def test_title_falls_back_to_first_h1_then_file_stem():
    assert read_import_markdown(b'# Notes\n\nA fact.\n', 'MEMORY.md').title == 'Notes'
    assert read_import_markdown(b'No heading at all.\n', 'MEMORY.md').title == 'MEMORY'


def test_overlong_heading_is_source_and_never_frames_a_child(counter):
    heading = '# ' + 'é' * 510
    file = read_import_markdown((heading + '\n\n## B\n\none\n').encode(), 'f.md')
    *parts, child = members(file, counter, 80)
    assert len(parts) > 1 and all(p.header_length == 0 for p in parts)
    assert ''.join(p.content for p in parts) == heading
    assert child.content == '## B\n\none' and child.section_path == '## B'
    alone = read_import_markdown((heading + '\n').encode(), 'f.md')
    assert [p.content for p in members(alone, counter, 80)] == [p.content for p in parts]


def test_frame_cap_keeps_only_complete_written_headings(counter):
    file = read_import_markdown(b'# A\n## second long title\n\ntiny\n', 'f.md')
    member, = members(file, counter, 64)
    assert member.content == '# A\n\ntiny'
    assert member.section_path == '# A > ## second long title'


def test_old_member_fields_survive_a_task_group_inserted_before_equal_words(counter):
    path = PurePath('MEMORY.md')

    def group(name):
        return f'# {name}\n\nscope {name}.\n\n## Facts\n\nsame.\n\n## Facts\n\nsame.\n\n'

    def project(text):
        file = read_import_markdown(text.encode(), path)
        return members(file, counter)

    original = group('A') + group('B')
    prior = project(original)
    assert [(m.section_path, m.content[m.header_length:]) for m in prior] == [
        ('# A', 'scope A.'),
        ('# A > ## Facts', 'same.'),
        ('# A > ## Facts', 'same.'),
        ('# B', 'scope B.'),
        ('# B > ## Facts', 'same.'),
        ('# B > ## Facts', 'same.'),
    ]
    assert prior[1].chunk_hash == prior[2].chunk_hash and prior[1].words_end < prior[2].words_start
    inserted = group('Préface')
    after = project(inserted + original)
    assert len(after) == len(prior) + 3
    for old, new in zip(prior, after[3:], strict=True):
        assert (new.content, new.header_length, new.chunk_hash) == (old.content, old.header_length, old.chunk_hash)
        assert new.words_start == old.words_start + len(inserted.encode())


@pytest.mark.parametrize(('gap', 'expected'), [('\n\n', 'x\n\n'), ('\n\n---\n\n', '')])
def test_a_repeat_can_travel_only_across_its_actual_source_gap(gap, expected, counter):
    text = 'a' * 20 + '\n\nx' + gap + 'b' * 16
    one, two = members(read_import_markdown(text.encode(), 'f.md'), counter, 24)
    assert one.content == 'a' * 20 + '\n\nx'
    assert two.content == expected + 'b' * 16
    assert (two.words_start < one.words_end) == bool(expected)
    # With room for everything a thematic break still cuts the two exact ranges.
    all_fit = members(read_import_markdown(text.encode(), 'f.md'), counter, 512)
    assert len(all_fit) == (1 if expected else 2)


@pytest.mark.parametrize('block', ['~~~py\n' + 'print(12345)\n' * 15 + '~~~',
                                   '| left | right |\n|---|---|\n' + '| x | y |\n' * 18])
def test_only_the_opening_frame_can_be_generated_in_split_blocks(block, counter):
    file = read_import_markdown(('# H\n\n' + block).encode(), 'f.md')
    pieces = members(file, counter, 44)
    assert len(pieces) > 2
    assert ''.join(p.content[p.header_length:] for p in pieces) == block.rstrip()
    assert all(p.content[:p.header_length] in ('# H\n\n', '') for p in pieces)


@pytest.mark.parametrize('bad', [b'\xff', codecs.BOM_UTF16_LE + b'x', b'# Good\n\nok\n\x00'])
def test_bad_tail_refuses_the_complete_capture(bad):
    with pytest.raises(ValueError):
        read_import_markdown(bad, 'f.md')


def test_file_size_refusal_precedes_decoding():
    with pytest.raises(DocumentLimitExceeded, match='byte limit for one file'):
        read_import_markdown(b'\xff' * (MAX_NATIVE_MEMORY_BYTES + 1), 'f.md')


def test_a_late_no_fit_and_an_expired_deadline_expose_no_members(counter):
    raw = '## A\nok\n\n## B\nz🦊'.encode()
    file = read_import_markdown(raw, 'f.md')
    byte = Tokenizer(BPE(vocab={c: i for i, c in enumerate(ByteLevel.alphabet())}, merges=[]))
    byte.pre_tokenizer = ByteLevel(add_prefix_space=False)
    meter = CompositeTotalTokenCounter(encoders={'bytes': byte}, artifact_sha256={'bytes': 'b'})
    bad = pack_import(file, counter=meter, max_total_tokens=3,
                      member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert bad.members == () and bad.limit.cause == 'file_limit'
    assert bad.limit.position == file.document.text.index('🦊')
    with parsing_budget(file.path) as budget:
        budget.deadline = 0
        timed = pack_import(file, counter=counter, max_total_tokens=80,
                            member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert timed.members == () and timed.limit.cause == 'time_limit'


def test_deep_heading_in_a_fitting_subtree_becomes_a_frame_only_after_it_splits(counter):
    text = '## A\n\nown words\n\n### B\n\n' + 'b' * 24
    file = read_import_markdown(text.encode(), 'f.md')
    whole, = members(file, counter, 256)
    assert whole.content[whole.header_length:] == 'own words\n\n### B\n\n' + 'b' * 24
    before, below = members(file, counter, 32)
    assert [(p.section_path, p.content[p.header_length:]) for p in (before, below)] == [
        ('## A', 'own words'), ('## A > ### B', 'b' * 24)]


def test_last_fitting_words_stay_together_after_a_cut(counter):
    file = read_import_markdown(b'a' * 15 + b' ' + b'b' * 11 + b'. tail', 'f.md')
    assert [p.content for p in members(file, counter, 20)] == ['a' * 15 + ' ', 'b' * 11 + '. tail']


def test_a_member_that_fits_tokens_but_exceeds_the_stored_byte_ceiling_refuses_its_file():
    # This encoder counts an entire unrecognized input as one token.
    token = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    meter = CompositeTotalTokenCounter(encoders={'one': token}, artifact_sha256={'one': 'b'})
    prefix = '# Earlier\nsound\n## Later\n'
    raw = (prefix + 'é' * (MAX_MEMORY_CONTENT_BYTES // 2 + 1)).encode()
    file = read_import_markdown(raw, 'f.md')
    result = pack_import(file, counter=meter, max_total_tokens=16,
                         member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert not result.members and result.limit.cause == 'file_limit'
    assert result.limit.position == len(prefix) and 'byte' in result.limit.reason


def test_stored_byte_limit_includes_the_written_frame(counter):
    file = read_import_markdown('## É\n\nx'.encode(), 'f.md')
    size = len('## É\n\nx'.encode())

    def packed(cap):
        return pack_import(file, counter=counter, max_total_tokens=512,
                           member_byte_limit=cap)

    assert packed(size).members[0].content == '## É\n\nx'
    over = packed(size - 1)
    assert over.members == () and over.limit.cause == 'file_limit'


def test_many_small_sections_still_spend_the_importers_file_work_budget(counter):
    raw = ''.join(f'## S{i}\n\nword\n' for i in range(200)).encode()
    file = read_import_markdown(raw, 'f.md')
    with parsing_budget(file.path) as budget:
        budget.work = 50
        result = pack_import(file, counter=counter, max_total_tokens=512,
                             member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
    assert not result.members and result.limit.cause == 'file_limit' and 'work limit' in result.limit.reason


def test_heading_inside_fence_is_text_and_leading_indentation_is_preserved(counter):
    fenced = members(read_import_markdown(b'## Usage\n\n```\n# not a heading\n```\n\nAfter the block.\n', 'f.md'), counter)
    assert len(fenced) == 1 and '# not a heading' in fenced[0].content[fenced[0].header_length:]
    indented = members(read_import_markdown(b'## Usage\n\n    pip install daecore\n\nThen run it.\n', 'f.md'), counter)
    assert [m.content[m.header_length:] for m in indented] == ['    pip install daecore\n\nThen run it.']


def test_empty_and_eof_front_matter_keep_following_words_and_file_metadata(counter):
    kept = members(read_import_markdown(b'---\n---\n\n## Keep\n\nKeep this.\n\n---\n\nTail.\n', 'f.md'), counter)
    assert [(m.section_path, m.content[m.header_length:]) for m in kept] == [
        ('## Keep', 'Keep this.'),
        ('## Keep', 'Tail.'),
    ]
    ended = read_import_markdown(b'---\nname: trace\ndescription: Where it ran\n---', 'f.md')
    assert (ended.title, ended.description, members(ended, counter)) == ('trace', 'Where it ran', ())


@pytest.mark.parametrize('block', ['```\ncode one\ncode two\n```', '| a | b |\n|---|---|\n| 1 | 2 |'])
def test_a_fitting_fence_or_table_stays_whole_after_earlier_text(block, counter):
    line = 'x' * 50
    file = read_import_markdown(f'## S\n\n{line}\n\n{block}\n'.encode(), 'f.md')
    first, second = members(file, counter, 70)
    assert (first.content[first.header_length:], second.content[second.header_length:]) == (line, block)


def test_utf8_bom_and_crlf_produce_identical_members(counter):
    plain = members(read_import_markdown('# Notes\n\n## A\n\nWords with é.\n'.encode(), 'f.md'), counter)
    windows = members(
        read_import_markdown(codecs.BOM_UTF8 + '# Notes\r\n\r\n## A\r\n\r\nWords with é.\r\n'.encode(), 'f.md'),
        counter,
    )
    assert [(m.content, m.header_length, m.words_start, m.words_end) for m in windows] == [
        (m.content, m.header_length, m.words_start, m.words_end) for m in plain
    ]
