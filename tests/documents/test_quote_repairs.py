"""What names one copy of a repeated quote alone, and the part of a missing quote that stands."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from daecore.documents.locators import quote_spans
from daecore.documents.outline import outline_document
from daecore.documents.quote_repairs import WiderQuotes, placed_copies, standing_part

GUIDE = (
    '# Guide\n\nLook twice.\n\n'
    '## Step 1\n\nPress Go.\n\n### Checks\n\nPress Go.\n\n'
    '## Step 2\n\nPress Go.\n\n### Checks\n\nRest.\n'
)
CODE = 'class Upload:\n    MAX_RETRIES = 3\n    TIMEOUT = 30\n\n\nclass Download:\n\n    MAX_RETRIES = 3\n    CHUNK = 4096\n'


def _outline(text):
    return outline_document(text, markdown=True)


def _headings(text, quote):
    copies = placed_copies(_outline(text), list(quote_spans(text, quote)))
    return [[entry.path[-1] for entry in copy.headings] for copy in copies]


def _around(text, quote, most=512):
    copies = list(quote_spans(text, quote))
    wider = WiderQuotes(text, copies, most=most)
    return [wider.around(copy, (0, len(text))) for copy in copies]


def test_a_copy_is_named_by_the_headings_that_hold_no_other() -> None:
    # Step 1 holds one copy itself and one in its section Checks, so it names neither.
    assert _headings(GUIDE, 'Press Go.') == [[], ['Checks'], ['Step 2']]
    # Words before the first section stand under the title, which holds every other copy too.
    assert _headings(GUIDE + '\nLook twice.\n', 'Look twice.') == [[], ['Checks', 'Step 2']]
    assert _headings('Go.\n\nGo.\n', 'Go.') == [[], []]


def test_words_that_run_from_one_section_into_the_next_belong_to_the_one_over_both() -> None:
    text = '# A\n\n## One\n\nend\n\n## Two\n\nend\n\n# B\n\n## One\n\nend\n\n## Two\n'
    assert _headings(text, 'end ## Two') == [['A'], ['B']]


def test_the_fewest_lines_that_tell_a_copy_apart_are_added() -> None:
    assert _around(CODE, 'MAX_RETRIES = 3') == ['class Upload: MAX_RETRIES = 3', 'class Download: MAX_RETRIES = 3']
    # Its own line is enough when no other line holds it.
    assert _around('retry = 3  # upload\nretry = 3  # download\n', 'retry = 3') == [
        'retry = 3 # upload', 'retry = 3 # download']


def test_a_copy_that_no_lines_tell_apart_is_left_out() -> None:
    page = 'row one\nrow two\nrow three\n'
    assert _around(f'first\n{page}{page}{page}last\n', 'row two', most=20) == [None, None, None]
    # The same words, spaced differently, are the same lines.
    assert _around('a:\n  x = 1\n\na:\n      x  =  1\n', 'x = 1', most=12) == [None, None]


def test_a_line_the_files_reader_wrote_ends_the_lines_a_quote_can_take() -> None:
    text = '## Page 1\n\nTotal 5\n\nTax 1\n\nTotal 5\n\nLinks on this page: a.html\n\nEnd 1\n'
    written = [(text.index(line), text.index(line) + len(line)) for line in ('## Page 1', 'Links on this page: a.html')]
    outline = replace(_outline(text), generated=tuple(written))
    first, second = placed_copies(outline, list(quote_spans(text, 'Total 5')))
    assert [text[slice(*copy.around)].split() for copy in (first, second)] == [['Total', '5', 'Tax', '1', 'Total', '5']] * 2
    wider = WiderQuotes(text, [first.span, second.span], most=512)
    assert wider.around(first.span, first.around) == 'Total 5 Tax 1'


def test_lines_are_added_inside_the_bounds_alone() -> None:
    copies = list(quote_spans(CODE, 'MAX_RETRIES = 3'))
    own_line = (CODE.index('    MAX'), CODE.index('    TIMEOUT'))
    assert WiderQuotes(CODE, copies, most=512).around(copies[0], own_line) is None


@given(st.lists(st.sampled_from(['a = 1', '  a = 1', 'b', '', 'c a = 1', 'if x:']), min_size=2, max_size=14))
def test_every_wider_quote_stands_once_and_holds_its_copy(lines) -> None:
    text = '\n'.join(lines)
    copies = list(quote_spans(text, 'a = 1'))
    wider = WiderQuotes(text, copies, most=30)
    for copy in copies:
        if (quote := wider.around(copy, (0, len(text)))) is not None:
            ((start, end),) = quote_spans(text, quote)
            assert start <= copy[0] and copy[1] <= end and end - start <= 30


@pytest.mark.parametrize(('quote', 'part'), [
    ('MAX_RETRIES = 4', 'MAX_RETRIES ='),
    ('MAX_RETRIES = 3  # per upload', 'MAX_RETRIES = 3'),
    ('class Upload:\n    MAX_RETRIES = 5', 'class Upload: MAX_RETRIES ='),
    # Half a word is no part of it: the file says 30.
    ('TIMEOUT = 3 s', 'TIMEOUT ='),
    ('the CHUNK of every single download', None),
    ('nothing of the kind', None),
], ids=['other-value', 'words-added', 'across-lines', 'half-a-word', 'too-little', 'nothing'])
def test_the_part_of_a_missing_quote_that_stands_is_its_longest_run_of_whole_words(quote, part) -> None:
    assert standing_part(CODE, quote, until=math.inf) == part


def test_the_search_for_a_part_ends_when_its_time_is_up() -> None:
    assert standing_part(CODE, 'MAX_RETRIES = 4', until=-math.inf) is None
