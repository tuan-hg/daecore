"""Citation locators: where cited words sit in a document, written once when cited."""

from __future__ import annotations

import re

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from daecore.documents.locators import (
    LocatorError,
    locate_citation,
    locator_from_binding,
    mapped_place,
    mapped_span,
    quote_spans,
)
from daecore.documents.outline import outline_document
from tests._helpers.document_targets import placed

GUIDE = (
    'Opening words before any heading.\n\n'
    '# Guide\n\nThe guide explains the install.\n\n'
    '## Install\n\nRun the installer once. Repeated words.\n\n'
    '### Checks\n\nVerify the checksum. Repeated words.\n\n'
    '## Upgrade\n\nRun the upgrade later.\n'
)


@pytest.fixture(scope='module')
def outline():
    return outline_document(GUIDE, markdown=True)


def _locate(outline, **kwargs):
    return locate_citation(outline, scope='ws-a', path='docs/guide.md', **kwargs)


@given(st.text('a}\n ', max_size=20), st.text('a}\n ', max_size=6), st.integers(0, 6), st.none() | st.integers(0, 20))
@example('aaaa', 'aa', 0, None)
@example('}\n}\n  }', '} }', 0, None)
def test_every_copy_of_a_quote_is_found_even_where_two_overlap(text, words, start, end) -> None:
    copy = re.compile(r'\s+'.join(map(re.escape, words.split())))
    stop = len(text) if end is None else end
    each = (copy.match(text, at, stop) for at in range(start, len(text))) if words.split() else ()
    assert list(quote_spans(text, words, start, end)) == [match.span() for match in each if match]


def test_a_unique_quote_is_placed_in_the_section_holding_it(outline) -> None:
    locator = _locate(outline, quote='Verify the checksum.')
    encoded = GUIDE.encode('utf-8')

    assert locator.heading.path == ('Guide', 'Install', 'Checks')
    assert locator.cited == 'section'
    assert encoded[locator.span[0]:locator.span[1]] == b'Verify the checksum.'
    checks = next(entry for entry in outline.headings if entry.title == 'Checks')
    # The section's words without its heading line: a rename moves them, never changes them.
    assert locator.scope_fingerprint == checks.body_text_fingerprint != checks.own_fingerprint
    # Context stays inside the section's own text.
    assert locator.prefix.endswith('### Checks\n\n')
    assert locator.suffix == ' Repeated words.\n\n'


@pytest.mark.parametrize(('hint', 'expected'), [
    ({'entry': 3}, ('Guide', 'Install', 'Checks')),
    ({'passage': placed(GUIDE, 'Run the installer once. Repeated words.')}, ('Guide', 'Install')),
])
def test_a_repeated_quote_is_placed_by_the_cited_heading_or_passage(outline, hint, expected) -> None:
    assert _locate(outline, quote='Repeated words.', **hint).heading.path == expected


@pytest.mark.parametrize(('kwargs', 'code'), [
    ({'quote': 'Repeated words.'}, 'ambiguous_quote'),
    ({'quote': 'Not in the guide.'}, 'quote_not_found'),
    ({'passage': (len(GUIDE), len(GUIDE) + 10)}, 'stale_id'),
    ({'entry': 9}, 'stale_id'),
])
def test_words_that_cannot_be_placed_are_refused(outline, kwargs, code) -> None:
    with pytest.raises(LocatorError) as refused:
        _locate(outline, **kwargs)
    assert refused.value.code == code


@pytest.mark.parametrize('kwargs', [{'passage': (len(GUIDE), len(GUIDE) + 10)}, {'entry': 9}])
def test_words_gone_from_a_document_say_how_to_recover(outline, kwargs) -> None:
    with pytest.raises(LocatorError, match='find the passage again with recall or browse'):
        _locate(outline, **kwargs)


def test_a_quote_matches_whatever_whitespace_separates_its_words(outline) -> None:
    locator = _locate(outline, quote='Verify  the\r\nchecksum.')
    assert GUIDE.encode('utf-8')[locator.span[0]:locator.span[1]] == b'Verify the checksum.'
    assert locator.heading.path == ('Guide', 'Install', 'Checks')


def test_an_ambiguous_quote_is_refused_with_where_it_occurs(outline) -> None:
    with pytest.raises(LocatorError) as refused:
        _locate(outline, quote='Repeated\nwords.')
    assert str(refused.value) == (
        'target_quote occurs 2 times in the cited document, under Guide > Install and under '
        'Guide > Install > Checks; name the heading that holds yours, or quote more of the surrounding words, '
        'so it occurs once'
    )
    # A cited heading narrows the search; words outside it are not there.
    with pytest.raises(LocatorError, match='occurs 2 times in the cited heading, under Guide > Install and'):
        _locate(outline, quote='Repeated words.', entry=1)
    with pytest.raises(LocatorError, match='target_quote does not occur in the cited heading;'):
        _locate(outline, quote='Repeated words.', entry=4)
    # Text outside any heading is placed by its line.
    plain = outline_document('one two\nthree one two\n', markdown=False)
    with pytest.raises(LocatorError, match='in the cited document, on line 1 and on line 2; quote more of the'):
        locate_citation(plain, scope='ws-a', path='notes.txt', quote='one two')


def _renewed(text: str, bound, quote: str):
    """The locator a renewal of ``bound`` finds for ``quote`` in ``text``."""
    return _locate(outline_document(text, markdown=True), quote=quote, renewing=bound)


_NOT_THERE = 'target_quote does not occur in the section that held the quoted words;'


def test_a_renewal_finds_words_only_in_the_heading_own_text_they_were_bound_in(outline) -> None:
    # A heading citation binds a quote the file holds once wherever it lies; a renewal keeps it where it was bound.
    assert _locate(outline, quote='Verify the checksum.', entry=4).heading.path == ('Guide', 'Install', 'Checks')
    bound = _locate(outline, quote='Run the installer once.')
    assert bound.heading.path == ('Guide', 'Install') and bound.cited == 'section'
    assert _renewed(GUIDE, bound, 'Run the installer once.').heading.path == ('Guide', 'Install')
    # Moved to another heading, or into a child of the one it was bound in: not where it was bound.
    elsewhere = GUIDE.replace('Run the installer once. ', '').replace('Run the upgrade later.',
                                                                    'Run the upgrade later. Run the installer once.')
    with pytest.raises(LocatorError, match=_NOT_THERE):
        _renewed(elsewhere, bound, 'Run the installer once.')
    child = GUIDE.replace('Run the installer once. ', '').replace('Verify the checksum.',
                                                               'Verify the checksum. Run the installer once.')
    with pytest.raises(LocatorError, match=_NOT_THERE):
        _renewed(child, bound, 'Run the installer once.')


def test_a_renewal_of_words_before_the_first_heading_keeps_them_there(outline) -> None:
    bound = _locate(outline, quote='Opening words before any heading.')
    assert (bound.heading, bound.cited) == (None, 'section')
    moved = GUIDE.replace('Opening words before any heading.\n\n', '').replace(
        'The guide explains the install.', 'The guide explains the install. Opening words before any heading.')
    with pytest.raises(LocatorError, match=_NOT_THERE):
        _renewed(moved, bound, 'Opening words before any heading.')
    # In a file with no headings, the text before the first heading is the whole file.
    plain = outline_document('First line.\n\nOpening words before any heading.\n', markdown=True)
    assert _locate(plain, quote='Opening words before any heading.', renewing=bound).cited == 'section'


def test_a_renewal_finds_its_heading_by_its_words_and_refuses_one_it_cannot_tell_apart() -> None:
    text = '# Notes\n\nKeep the backup offsite.\n\n# Later\n\nRotate it weekly.\n'
    bound = _locate(outline_document(text, markdown=True), quote='Keep the backup offsite.')
    # A new heading of the same title before it: its unchanged words still name the heading it was.
    inserted = '# Notes\n\nA newer note.\n\n' + text
    assert _renewed(inserted, bound, 'Keep the backup offsite.').heading.duplicate == 1
    # With its words changed too, only the duplicate number is left, and it names the new heading.
    changed = inserted.replace('Keep the backup offsite.', 'Keep the backup offsite, encrypted.')
    with pytest.raises(LocatorError, match=_NOT_THERE):
        _renewed(changed, bound, 'Keep the backup offsite')
    # A renamed heading whose words stayed is the same section; one gone, with its words changed, refuses.
    renamed = text.replace('# Notes', '# Backups')
    assert _renewed(renamed, bound, 'Keep the backup offsite.').heading.path == ('Backups',)
    with pytest.raises(LocatorError, match='the section that held the quoted words is no longer in the document'):
        _renewed('# Other\n\nKeep the backup offsite, always.\n', bound, 'Keep the backup offsite')


def test_a_quote_repeated_on_one_line_is_placed_with_bounded_work(monkeypatch):
    from daecore.documents.text import TextPositions

    plain = outline_document('word ' * 50_000, markdown=False)
    lookups = []
    char_to_byte = TextPositions.char_to_byte
    monkeypatch.setattr(TextPositions, 'char_to_byte',
                        lambda positions, offset: lookups.append(offset) or char_to_byte(positions, offset))
    with pytest.raises(LocatorError, match='occurs 50000 times in the cited document, on line 1;'):
        locate_citation(plain, scope='ws-a', path='notes.txt', quote='word')
    # Every match is counted, but only the first few are placed: the work does not grow with the count.
    assert len(lookups) < 100


def test_a_quote_the_file_repeats_is_placed_inside_the_cited_passage(outline) -> None:
    passage = 'Run the installer once. Repeated words.\n\n### Checks\n\nVerify the checksum.'
    located = _locate(outline, passage=placed(GUIDE, passage), quote='Repeated words.')
    assert located.heading.path == ('Guide', 'Install')

    text = GUIDE + '\n## Appendix\n\nVerify the checksum.\n'
    located = _locate(outline_document(text, markdown=True), passage=placed(text, passage), quote='Verify the checksum.')
    assert located.heading.path == ('Guide', 'Install', 'Checks')
    # A quote the file holds only outside the cited passage is not in that passage.
    with pytest.raises(LocatorError, match='target_quote does not occur in the cited passage'):
        _locate(outline, passage=placed(GUIDE, passage), quote='Run the upgrade later.')


def test_a_quote_must_lie_on_the_passages_own_runs() -> None:
    """A passage that leaves out the quote markers between its paragraphs does not hold them."""
    text = '# Notes\n\n> first line\n>\n> second line\n'
    outline = outline_document(text, markdown=True)
    runs = (placed(text, 'first line'), placed(text, 'second line'))
    passage = (runs[0][0], runs[1][1])
    with pytest.raises(LocatorError) as refused:
        _locate(outline, passage=passage, runs=runs, quote='line\n>\n> second')
    assert refused.value.code == 'quote_not_found'
    # Without its runs the passage's range held those words.
    assert _locate(outline, passage=passage, quote='line\n>\n> second').quote == 'line\n>\n> second'
    assert _locate(outline, passage=passage, runs=runs, quote='second line').quote == 'second line'


@pytest.mark.parametrize('runs', [
    '[[8,1,0,18]]',               # a passage range run backwards
    '[[0,5,0,3]]',                # a literal run of another length in the document
    '[[0,3,0,3],[1,2,3,4]]',      # runs out of passage order
    '[[0,3,0,99]]',               # a run past the document
])
def test_a_stored_source_map_the_writer_would_refuse_is_refused_on_read(runs) -> None:
    import json

    from daecore.documents.source_maps import places

    with pytest.raises(ValueError):
        places(json.loads(runs), 18)


def test_a_source_map_gives_the_byte_range_its_runs_cover() -> None:
    text = 'Café notes.\n\n# Naïve\n\nOne run. Two run.\n'
    document = outline_document(text, markdown=True)
    start = text.index('One run.')
    end = text.index('Two run.') + len('Two run.')
    # Runs in characters of the document text, a decoded value among them; the range runs from the first to the last.
    runs = f'[[0,8,{start},{start + 8}],[8,9,{start + 8},{start + 9}],[9,17,{end - 8},{end},"value"]]'
    assert mapped_span(document, runs) == placed(text, 'One run. Two run.')
    # A line the decoder wrote places the passage, but only the passage's own runs take a quote.
    heading = text.index('Naïve')
    marked = (f'[[0,5,{heading},{heading + 5},"generated"],[5,13,{start},{start + 8}],'
              f'[13,17,{end - 8},{end - 4},"value"]]')
    place = mapped_place(document, marked)
    assert place.span == placed(text, 'Naïve\n\nOne run. Two ')
    assert place.own == (placed(text, 'One run.'), placed(text, 'Two '))
    alone = mapped_place(document, f'[[0,5,{heading},{heading + 5},"generated"]]')
    assert (alone.span, alone.own) == (placed(text, 'Naïve'), ())
    # No run with a place, no map, or a run past the text: the passage has no place.
    assert mapped_span(document, '[]') is None
    assert mapped_span(document, None) is None
    assert mapped_span(document, f'[[0,4,{len(text) - 2},{len(text) + 2}]]') is None
    # A stored place that is not whole numbers is no place, however near it lies.
    assert mapped_span(document, '[[0,3,1.0,4]]') is None
    for damaged in ('[[]]', '[null]', '[[0,3,0,3,"kind"]]'):
        assert mapped_span(document, damaged) is None


def test_a_renamed_heading_does_not_vouch_for_words_it_no_longer_holds() -> None:
    from daecore.documents.locators import read_locator

    before = outline_document('# Owner\n\nAlpha beta gamma.\n\n# Notes\n\nDelta.\n', markdown=True)
    locator = locate_citation(before, scope='ws', path='team.md', quote='Owner')
    # The heading is renamed and its words now lie twice under another heading: the renamed heading, found by the
    # words beneath it, holds no copy, so it cannot keep the citation current.
    after = outline_document('# Manager\n\nAlpha beta gamma.\n\n# Notes\n\nOwner one. Owner two.\n',
                             markdown=True)
    assert read_locator(locator, after, b'\x01' * 32).status == 'modified'


def test_a_fingerprint_of_decoder_lines_is_no_text_an_author_can_write() -> None:
    from daecore.documents.text import fingerprint

    text = 'Header\n\nWords.'
    assert fingerprint(text, ((0, 6),)) not in {fingerprint(text), fingerprint('decoder-lines 0-6\n' + text)}
    assert fingerprint(text, ((0, 6),)) != fingerprint(text, ((0, 5),))


def test_quoteless_citations_cover_a_heading_subtree_a_passage_section_or_the_file(outline) -> None:
    install = next(entry for entry in outline.headings if entry.title == 'Install')

    heading = _locate(outline, entry=install.ordinal)
    assert (heading.cited, heading.heading.path) == ('subtree', ('Guide', 'Install'))
    assert heading.scope_fingerprint == install.subtree_fingerprint

    passage = _locate(outline, passage=placed(GUIDE, 'Run the upgrade later.'))
    assert (passage.cited, passage.heading.path) == ('section', ('Guide', 'Upgrade'))

    preamble = _locate(outline, passage=placed(GUIDE, 'Opening words before any heading.'))
    assert (preamble.cited, preamble.heading) == ('section', None)
    assert preamble.scope_fingerprint == outline.entries[0].body_text_fingerprint

    for whole in (_locate(outline), _locate(outline, entry=0)):
        assert (whole.cited, whole.heading, whole.quote) == ('file', None, None)
        assert whole.scope_fingerprint == whole.file_fingerprint


def test_a_locator_round_trips_through_its_stored_binding(outline) -> None:
    plain = outline_document('A file with no headings.\n\nIts second paragraph.\n', markdown=True)
    for locator in (
        _locate(outline, quote='Verify the checksum.'),
        _locate(outline, quote='Opening words'),
        _locate(outline, entry=2),
        _locate(outline, passage=placed(GUIDE, 'Run the upgrade later.')),
        # The text before the first heading is a section without a heading.
        _locate(outline, passage=placed(GUIDE, 'Opening words before any heading.')),
        locate_citation(plain, scope='ws-a', path='docs/plain.md',
                        passage=placed('A file with no headings.\n\nIts second paragraph.\n', 'Its second paragraph.')),
        _locate(outline),
    ):
        span = list(locator.span) if locator.span is not None else None
        assert locator_from_binding(locator.to_binding(), quote=locator.quote, span=span) == locator


@pytest.mark.parametrize('mutate', [
    lambda binding: binding.pop('fingerprint_kind'),
    lambda binding: binding.update(fingerprint_kind='words'),
    lambda binding: binding.pop('scope'),
    lambda binding: binding.update(extra=1),
    lambda binding: binding.update(cited='chapter'),
    lambda binding: binding.update(file_fingerprint='zz'),
    lambda binding: binding['heading'].update(path=[]),
    lambda binding: binding.update(cited='file'),
    lambda binding: binding.update(heading=None),
    lambda binding: binding['heading'].update(ordinal=0),
    lambda binding: binding['heading'].update(ordinal=binding['heading']['heading_count'] + 1),
    lambda binding: binding['heading'].update(duplicate=binding['heading']['heading_count']),
])
def test_a_malformed_stored_locator_is_refused(outline, mutate) -> None:
    binding = _locate(outline, entry=2).to_binding()
    mutate(binding)
    with pytest.raises(ValueError):
        locator_from_binding(binding, quote=None, span=None)


def test_the_same_words_in_two_sections_are_two_citations() -> None:
    document = outline_document('# A\n\nShared words.\n\n# B\n\nIntro.\n\n## B1\n\nShared words.\n', markdown=True)

    def cite(entry):
        return locate_citation(document, scope='ws-a', path='docs/twice.md', quote='Shared words.', entry=entry)

    in_a, in_b1 = cite(1), cite(3)
    assert (in_a.heading.path, in_b1.heading.path) == (('A',), ('B', 'B1'))
    assert in_a.durable_identity != in_b1.durable_identity
    # One occurrence reached through a heading above its section is the same citation.
    assert cite(2).durable_identity == in_b1.durable_identity


@pytest.mark.parametrize('heading', ['# !!!', '# \U0001f680'])
def test_a_heading_without_slug_characters_can_be_cited(heading) -> None:
    document = outline_document(f'{heading}\n\nEvidence.\n', markdown=True)
    assert document.entries[1].slug == ''
    for locator in (
        locate_citation(document, scope='ws-a', path='docs/bare.md', quote='Evidence.'),
        locate_citation(document, scope='ws-a', path='docs/bare.md', entry=1),
    ):
        span = list(locator.span) if locator.span is not None else None
        assert locator_from_binding(locator.to_binding(), quote=locator.quote, span=span) == locator


def test_the_durable_identity_ignores_fingerprints_and_positions(outline) -> None:
    before = _locate(outline, quote='Verify the checksum.')
    edited = outline_document(GUIDE.replace('Run the upgrade later.', 'Upgrade whenever.'), markdown=True)
    after = locate_citation(edited, scope='ws-a', path='docs/guide.md', quote='Verify the checksum.')

    assert before.file_fingerprint != after.file_fingerprint
    assert before.durable_identity == after.durable_identity
    assert _locate(outline, entry=2).durable_identity != _locate(outline, entry=3).durable_identity
    # The text before the first heading is not the whole file.
    preamble = _locate(outline, passage=placed(GUIDE, 'Opening words before any heading.'))
    assert preamble.durable_identity != _locate(outline).durable_identity
