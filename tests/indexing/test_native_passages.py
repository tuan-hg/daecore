"""Agent memory files are cut into passages along their own headings, each placed exactly in the file."""
from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath

import pytest

from daecore.chunking.structural import MAX_SECTION_CHARS
from daecore.parsers.native import native_file

PATH = PurePosixPath('MEMORY.md')


def _cut(text: str):
    parsed = native_file(text, PATH)
    data = parsed.text.encode('utf-8')
    for passage in parsed.passages:
        # Each passage's words lie exactly where it says in the file text.
        assert data[passage.start:passage.end].decode('utf-8') == passage.words
        assert passage.body[passage.header_length:] == passage.words
    return parsed


def _group(name: str) -> str:
    return (f'# Task Group: {name}\nscope: {name} work.\n\n## User preferences\n\n- {name} prefers short replies.\n\n'
            f'## Reusable knowledge\n\n- {name} knowledge.\n\n## Failures and how to do differently\n\n'
            f'- {name} failures.\n\n')


def test_top_level_headings_and_their_sections_each_start_a_passage_framed_by_the_headings_above():
    parsed = _cut(_group('Alpha'))
    assert [(passage.headings, passage.words) for passage in parsed.passages] == [
        (('# Task Group: Alpha',), 'scope: Alpha work.'),
        (('# Task Group: Alpha', '## User preferences'), '- Alpha prefers short replies.'),
        (('# Task Group: Alpha', '## Reusable knowledge'), '- Alpha knowledge.'),
        (('# Task Group: Alpha', '## Failures and how to do differently'), '- Alpha failures.'),
    ]
    assert parsed.passages[1].body == '# Task Group: Alpha\n\n## User preferences\n\n- Alpha prefers short replies.'


def test_a_group_added_at_the_top_changes_no_earlier_passage():
    """The incident's shape: a group repeating the common subheadings, added above the others."""
    before = Counter(passage.body for passage in _cut(_group('Alpha') + _group('Beta')).passages)
    after = Counter(passage.body for passage in _cut(_group('Gamma') + _group('Alpha') + _group('Beta')).passages)
    assert before - after == Counter() and sum((after - before).values()) == 4


def test_the_file_title_and_description_stay_out_of_every_passage():
    text = '---\nname: retrieval-trace\ndescription: Where the recall path was traced\n---\n\nThe recall path reads twice.\n'
    parsed = _cut(text)
    assert (parsed.title, parsed.description) == ('retrieval-trace', 'Where the recall path was traced')
    assert [passage.body for passage in parsed.passages] == ['The recall path reads twice.']
    assert _cut('# Notes\n\nA fact.\n').title == 'Notes'
    assert _cut('No heading at all.\n').title == 'MEMORY'


def test_a_deeper_heading_stays_in_its_section_until_the_section_is_too_long():
    short = _cut('## Task 1\n\nDid it.\n\n### keywords\n\n- one\n')
    assert [passage.words for passage in short.passages] == ['Did it.\n\n### keywords\n\n- one']
    filler = ('A sentence of durable detail. ' * 120).strip()
    long = _cut(f'## Task 1\n\n{filler}\n\n### keywords\n\n{filler}\n')
    assert [passage.headings for passage in long.passages] == [('## Task 1',), ('## Task 1', '### keywords')]


def test_a_heading_in_a_fence_is_text_and_long_text_is_cut_between_paragraphs():
    fenced = _cut('## Usage\n\n```\n# not a heading\n```\n\nAfter the block.\n')
    assert len(fenced.passages) == 1 and '# not a heading' in fenced.passages[0].words
    paragraphs = '\n\n'.join(f'Paragraph {index} ' + 'holds a finding. ' * 60 for index in range(12))
    parsed = _cut(f'## Findings\n\n{paragraphs}\n')
    assert len(parsed.passages) > 1
    assert all(len(passage.body) <= MAX_SECTION_CHARS for passage in parsed.passages)
    assert all(passage.words.startswith('Paragraph ') for passage in parsed.passages)


def test_a_passage_keeps_its_first_lines_indentation_and_a_line_cut_in_two_starts_at_a_word():
    indented = _cut('## Usage\n\n    pip install daecore\n\nThen run it.\n')
    assert [passage.words for passage in indented.passages] == ['    pip install daecore\n\nThen run it.']
    line = ' '.join(f'word{index}' for index in range(2_000))
    parsed = _cut(f'## Long\n\n{line}\n')
    assert len(parsed.passages) > 1
    assert all(passage.words.startswith('word') for passage in parsed.passages)


def test_a_heading_too_long_to_frame_others_stays_text_and_a_heading_alone_is_no_passage():
    giant = '# ' + 'T' * 20_000
    parsed = _cut(f'{giant}\n\n## Body\n\nshort body line\n')
    assert ('## Body',) in [passage.headings for passage in parsed.passages]
    assert all(len(passage.body) <= MAX_SECTION_CHARS for passage in parsed.passages)
    assert _cut('# Only a heading\n').passages == ()


def test_an_empty_front_matter_hides_nothing_and_one_at_the_end_still_names_the_file():
    parsed = _cut('---\n---\n\n## Keep\n\nKeep this.\n\n---\n\nTail.\n')
    assert [(passage.headings, passage.words) for passage in parsed.passages] == [
        (('## Keep',), 'Keep this.\n\n---\n\nTail.')]
    ended = _cut('---\nname: trace\ndescription: Where it ran\n---')
    assert (ended.title, ended.description, ended.passages) == ('trace', 'Where it ran', ())


def test_a_fence_or_table_that_fits_a_passage_is_never_cut_inside():
    budget = MAX_SECTION_CHARS - len('## S') - 2
    line = 'x' * (budget - 15)
    for block in ('```\ncode one\ncode two\n```', '| a | b |\n|---|---|\n| 1 | 2 |'):
        assert [passage.words for passage in _cut(f'## S\n\n{line}\n{block}\n').passages] == [line, block]


def test_heading_lines_frame_as_written_and_headings_alone_are_no_passage():
    assert _cut('  ## Topic  \n\nWords under it.\n').passages[0].headings == ('  ## Topic  ',)
    assert _cut('# Group\n\n### Empty\n').passages == ()
    assert [passage.words for passage in _cut('# Group\n\nProse.\n\n### Sub\n\nMore.\n').passages] == [
        'Prose.\n\n### Sub\n\nMore.']


def test_a_file_past_its_parsing_limits_is_refused_whole(monkeypatch):
    from daecore import input_budget

    monkeypatch.setattr(input_budget, 'PARSE_WORK_UNITS', 50)
    text = ''.join(f'## Section {index}\n\nWords {index}.\n\n' for index in range(200))
    with pytest.raises(input_budget.DocumentLimitExceeded):
        native_file(text, PATH)


def test_crlf_and_a_byte_order_mark_are_the_same_file():
    plain = _cut('# Notes\n\n## A\n\nWords with é.\n')
    windows = _cut('﻿# Notes\r\n\r\n## A\r\n\r\nWords with é.\r\n')
    assert [passage.body for passage in windows.passages] == [passage.body for passage in plain.passages]
