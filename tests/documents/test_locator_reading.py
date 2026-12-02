"""Reading a citation locator against its document as indexed now: current, modified or stale."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from daecore.documents.locators import (
    LocatorError,
    locate_citation,
    locate_records_file,
    read_locator,
)
from daecore.documents.outline import outline_document
from tests._helpers.document_targets import placed

GUIDE = (
    'Opening words.\n\n'
    '# Guide\n\nThe guide explains the install.\n\n'
    '## Install\n\nRun the installer once.\n\n'
    '### Checks\n\nVerify the checksum.\n\n'
    '## Upgrade\n\nRun the upgrade later.\n'
)
INSTALL = ('Guide', 'Install')


def _cite(**kwargs):
    return locate_citation(outline_document(GUIDE, markdown=True), scope='ws-a', path='docs/guide.md', **kwargs)


def _read(locator, text):
    return read_locator(locator, outline_document(text, markdown=True), b'')


@pytest.mark.parametrize('kwargs', [
    {'quote': 'Verify the checksum.'}, {'passage': placed(GUIDE, 'Run the upgrade later.')}, {'passage': placed(GUIDE, 'Opening words.')},
    {'entry': 2}, {},
])
def test_an_unchanged_document_keeps_every_citation_current(kwargs) -> None:
    assert _read(_cite(**kwargs), GUIDE).status == 'current'


@pytest.mark.parametrize('edit', [
    ('Run the upgrade later.', 'Upgrade whenever convenient.'),
    ('The guide explains the install.', 'The guide covers everything.'),
    ('Opening words.', 'Different opening.'),
])
def test_an_edit_outside_the_cited_scope_leaves_the_citation_current(edit) -> None:
    """A sibling section, the parent section's own text and the text before
    the first heading are all outside the Install section."""
    edited = GUIDE.replace(*edit)
    for kwargs in ({'quote': 'Run the installer once.'}, {'passage': placed(GUIDE, 'Run the installer once.')}, {'entry': 2}):
        reading = _read(_cite(**kwargs), edited)
        assert (reading.status, reading.heading) == ('current', INSTALL)


def test_an_edit_beside_the_quoted_words_modifies_and_removing_them_stales() -> None:
    quoted = _cite(quote='Run the installer once.')
    assert _read(quoted, GUIDE.replace('once.', 'once. Then reboot.')).status == 'modified'
    assert _read(quoted, GUIDE.replace('Run the installer once.', 'Run the setup tool.')).status == 'stale'


def test_a_subsection_edit_modifies_a_heading_citation_but_not_the_section_of_a_passage() -> None:
    edited = GUIDE.replace('Verify the checksum.', 'Verify the signature.')
    assert _read(_cite(entry=2), edited).status == 'modified'
    assert _read(_cite(passage=placed(GUIDE, 'Run the installer once.')), edited).status == 'current'


@pytest.mark.parametrize('quoted', [False, True])
def test_a_passage_spanning_sections_tracks_every_section_it_contains(quoted) -> None:
    passage = 'Run the installer once.\n\n### Checks\n\nVerify the checksum.'
    citation = _cite(**({'quote': passage} if quoted else {'passage': placed(GUIDE, passage)}))
    assert citation.cited == 'subtree'
    assert _read(citation, GUIDE).status == 'current'
    assert _read(citation, GUIDE.replace('Verify the checksum.', 'Verify the signature.')).status == (
        'stale' if quoted else 'modified'
    )
    # An edit beside the surviving quote in its child section also changes support.
    assert _read(citation, GUIDE.replace('Verify the checksum.', 'Verify the checksum. Then reboot.')).status == 'modified'
    assert _read(citation, GUIDE.replace('Run the upgrade later.', 'Run it next week.')).status == 'current'


def test_a_passage_crossing_top_level_sections_covers_the_file() -> None:
    text = '# First\n\nFirst words.\n\n# Second\n\nSecond words.\n'
    passage = 'First words.\n\n# Second\n\nSecond words.'
    citation = locate_citation(outline_document(text, markdown=True), scope='ws-a', path='a.md',
                               passage=placed(text, passage))
    assert citation.cited == 'file'
    assert _read(citation, text.replace('Second words.', 'Other words.')).status == 'modified'


def test_a_renamed_heading_keeps_quoteless_citations_and_reads_show_the_new_title() -> None:
    renamed = GUIDE.replace('## Install', '## Installation')
    for kwargs in ({'passage': placed(GUIDE, 'Run the installer once.')}, {'entry': 2}):
        reading = _read(_cite(**kwargs), renamed)
        assert (reading.status, reading.heading) == ('current', ('Guide', 'Installation'))
    # The headings above quoted words are part of what they say.
    quoted = _read(_cite(quote='Run the installer once.'), renamed)
    assert (quoted.status, quoted.heading) == ('modified', ('Guide', 'Installation'))


NOTES = ('# Notes\n\nThe index must be rebuilt before every deploy.\n\n'
         'Unrelated: the build cache is cleared weekly, and backups run nightly.\n')


def test_an_edit_away_from_quoted_words_leaves_them_current() -> None:
    """The quoted words, the context stored beside them and the headings above
    them decide; a quoteless citation of the same section still reads the edit."""
    outline = outline_document(NOTES, markdown=True)
    quoted = locate_citation(outline, scope='ws-a', path='docs/notes.md', quote='rebuilt before every deploy.')
    section = locate_citation(outline, scope='ws-a', path='docs/notes.md', entry=1)
    edited = NOTES.replace('nightly', 'hourly')
    assert _read(quoted, edited).status == 'current'
    assert _read(section, edited).status == 'modified'


@pytest.mark.parametrize(('text', 'edited'), [
    # Nothing follows the quote, so any words added right after it are new context.
    ('# Notes\n\nDeployment is safe.', '# Notes\n\nDeployment is safe. Except on production.'),
    # Only a line break follows it before the next section.
    ('# Notes\n\nDeployment is safe.\n# Next\n\nOther.\n',
     '# Notes\n\nDeployment is safe.\nExcept on production.\n# Next\n\nOther.\n'),
])
def test_words_added_beside_a_quote_at_the_end_of_its_section_are_a_change(text, edited) -> None:
    quoted = locate_citation(outline_document(text, markdown=True), scope='ws-a', path='docs/notes.md',
                             quote='Deployment is safe.')
    assert _read(quoted, text).status == 'current'
    assert _read(quoted, edited).status == 'modified'


def test_a_quote_typed_with_other_spacing_keeps_the_documents_and_is_judged_like_any_quote() -> None:
    wrapped = NOTES.replace('rebuilt before', 'rebuilt\nbefore')
    quoted = locate_citation(outline_document(wrapped, markdown=True), scope='ws-a', path='docs/notes.md',
                             quote='rebuilt before every deploy.')
    assert quoted.quote == 'rebuilt\nbefore every deploy.'
    assert _read(quoted, wrapped).status == 'current'
    assert _read(quoted, wrapped.replace('nightly', 'hourly')).status == 'current'
    assert _read(quoted, NOTES).status == 'modified'
    # A stored quote spaced unlike its document cannot tell a re-wrap from its
    # own spacing, so it falls back to its section.
    typed = dataclasses.replace(quoted, quote='rebuilt before every deploy.')
    assert _read(typed, wrapped).status == 'current'
    assert _read(typed, wrapped.replace('nightly', 'hourly')).status == 'modified'


def test_a_section_moved_within_the_file_is_found_where_it_went() -> None:
    moved = (
        'Opening words.\n\n# Guide\n\nThe guide explains the install.\n\n'
        '## Upgrade\n\nRun the upgrade later.\n\n'
        '## Install\n\nRun the installer once.\n\n### Checks\n\nVerify the checksum.\n'
    )
    quoted = _read(_cite(quote='Run the installer once.'), moved)
    assert (quoted.status, quoted.heading) == ('current', INSTALL)
    assert moved.encode()[quoted.span[0]:quoted.span[1]] == b'Run the installer once.'


def test_rewrapped_quoted_words_are_found_but_marked_modified() -> None:
    text = '# Notes\n\nThe index must be rebuilt\nbefore every deploy.\n'
    quoted = locate_citation(
        outline_document(text, markdown=True), scope='ws-a', path='docs/notes.md',
        quote='rebuilt\nbefore every deploy.',
    )
    reading = _read(quoted, '# Notes\n\nThe index must be rebuilt before every deploy.\n')
    assert (reading.status, reading.heading) == ('modified', ('Notes',))


def test_a_copy_of_the_quoted_words_elsewhere_is_told_apart_by_their_section() -> None:
    copied = GUIDE + '\n## Appendix\n\nRun the installer once.\n'
    reading = _read(_cite(quote='Run the installer once.'), copied)
    assert (reading.status, reading.heading) == ('current', INSTALL)


def test_words_whose_place_cannot_be_told_are_modified_not_stale() -> None:
    """The cited section is gone and two new sections hold the words: they
    still exist, but which copy the citation meant is unconfirmed."""
    split = (
        'Opening words.\n\n# Guide\n\nThe guide explains the install.\n\n'
        '## Setup A\n\nRun the installer once.\n\n## Setup B\n\nRun the installer once.\n'
    )
    reading = _read(_cite(quote='Run the installer once.'), split)
    assert (reading.status, reading.heading, reading.span) == ('modified', None, None)


def test_a_cited_heading_that_is_gone_is_stale() -> None:
    removed = GUIDE.replace('\n\n## Upgrade\n\nRun the upgrade later.\n', '\n')
    assert _read(_cite(entry=4), removed).status == 'stale'


def test_a_whole_file_citation_is_modified_by_words_or_spacing() -> None:
    whole = _cite()
    assert _read(whole, GUIDE.replace('later', 'soon')).status == 'modified'
    assert _read(whole, GUIDE.replace('\n\n## Upgrade', '\n\n\n## Upgrade')).status == 'modified'


def test_a_records_file_is_judged_by_its_bytes() -> None:
    digest = hashlib.sha256(b'{"id": 1}\n').digest()
    whole = locate_records_file(scope='ws-a', path='data/r.jsonl', input_digest=digest, quote=None)
    assert read_locator(whole, None, digest).status == 'current'
    assert read_locator(whole, None, hashlib.sha256(b'{"id": 2}\n').digest()).status == 'modified'
    # A text file that became a records file keeps no words to find.
    assert read_locator(_cite(quote='Verify the checksum.'), None, digest).status == 'stale'
    across = _cite(quote='Opening words.\n\n# Guide')
    assert across.cited == 'file'
    assert read_locator(across, None, digest).status == 'stale'


def test_overlapping_rewrapped_quotes_have_no_confirmed_location():
    document = outline_document('a a', markdown=False)
    locator = locate_citation(document, scope='ws-a', path='a.txt', quote='a a')
    reading = read_locator(locator, outline_document('a\na\na', markdown=False), b'')
    assert (reading.status, reading.heading, reading.span, reading.entry) == ('modified', None, None, None)


def test_repeated_quotes_keep_context_search_bounded_and_find_a_late_match():
    class CountedText(str):
        copied = 0

        def __getitem__(self, key):
            value = super().__getitem__(key)
            if isinstance(key, slice):
                type(self).copied += len(value)
            return value

    original = '# Gone\n\nleft evidence right\n'
    locator = locate_citation(outline_document(original, markdown=True), scope='ws-a', path='a.md', quote='evidence')
    text = CountedText(('other evidence context\n' * 4000) + original)
    document = outline_document(text, markdown=False)
    CountedText.copied = 0
    reading = read_locator(locator, document, b'')
    assert reading.status == 'modified'
    expected = text.rindex('evidence')
    assert reading.span == (expected, expected + len('evidence'))
    assert CountedText.copied <= 4 * len(text)


def test_a_rewrapped_copy_counts_beside_an_exact_one() -> None:
    """Quoted words are found as written and re-wrapped alike, so an exact copy
    never hides a re-wrapped one that neither section nor context tells apart."""
    quoted = locate_citation(
        outline_document('# A\n\nEvidence words.\n', markdown=True), scope='ws-a', path='docs/a.md',
        quote='Evidence words.',
    )
    reading = _read(quoted, '# B\n\nEvidence words.\n\n# C\n\nEvidence\nwords.\n')
    assert (reading.status, reading.heading, reading.span) == ('modified', None, None)
    # Such copies make a new quote ambiguous, but a citation stored when quotes
    # matched only as written still reads in the unchanged file by its context.
    unchanged = '# N\n\nEvidence words.\nEvidence\nwords.\n'
    with pytest.raises(LocatorError, match='occurs 2 times'):
        locate_citation(outline_document(unchanged, markdown=True), scope='ws-a', path='docs/n.md',
                        quote='Evidence words.')
    longer = locate_citation(
        outline_document(unchanged, markdown=True), scope='ws-a', path='docs/n.md', quote='Evidence words.\nEvidence',
    )
    start = unchanged.index('Evidence words.')
    stored = dataclasses.replace(longer, quote='Evidence words.', suffix=unchanged[start + len('Evidence words.'):],
                                 span=(start, start + len('Evidence words.')))
    reading = _read(stored, unchanged)
    assert (reading.status, reading.span) == ('current', stored.span)


def test_a_heading_joined_into_the_text_above_modifies_the_section_it_joined() -> None:
    """Every word of the file is kept, but the cited section's own text now
    holds the former heading and its paragraph."""
    text = '# A\n\nEvidence.\n\n# B\n\nOther.\n'
    outline = outline_document(text, markdown=True)
    joined = text.replace('\n\n# B', ' # B')
    for kwargs in ({'quote': 'Evidence.'}, {'passage': placed(text, 'Evidence.')}):
        cited = locate_citation(outline, scope='ws-a', path='docs/a.md', **kwargs)
        assert _read(cited, joined).status == 'modified', kwargs
    whole = locate_citation(outline, scope='ws-a', path='docs/a.md')
    assert _read(whole, joined).status == 'modified'


@pytest.mark.parametrize('quote', [None, 'if authorized:\n    act()\n    commit()'])
def test_code_indentation_changes_support_even_when_its_words_still_match(quote):
    before = '# Policy\n\n```python\nif authorized:\n    act()\n    commit()\n```\n'
    citation = locate_citation(outline_document(before, markdown=True), scope='ws-a', path='policy.md', entry=1, quote=quote)
    after = before.replace('    commit()', 'commit()')
    reading = _read(citation, after)
    assert (reading.status, reading.heading) == ('modified', ('Policy',))
    if quote is not None:
        assert after.encode()[reading.span[0]:reading.span[1]].decode() == 'if authorized:\n    act()\ncommit()'


def test_normalized_line_endings_and_initial_bom_do_not_change_support():
    from daecore.documents.text import normalize_document_text

    original = '# Policy\n\n    meaningful indentation\n'
    cited = locate_citation(outline_document(original, markdown=True), scope='ws-a', path='policy.md')
    normalized = normalize_document_text('\ufeff' + original.replace('\n', '\r\n'))
    assert _read(cited, normalized).status == 'current'
    assert _read(cited, original.replace('    meaningful', 'meaningful')).status == 'modified'


def _passage(text: str, words: str) -> tuple[int, int]:
    start = text.encode().index(words.encode())
    return start, start + len(words.encode())


def test_a_heading_outside_the_passage_does_not_vouch_for_copies_the_passage_cannot_tell_apart() -> None:
    """The cited memory's passage held its quote under a subheading; the subheading became a memory of its own and
    the passage now holds two copies it cannot tell apart. The subheading, unchanged but outside the passage, does
    not make them current."""
    sentence = 'Many words come first, and these words lead up to the needle and these words follow it all the way.'
    before = f'# Notes\n\n## Rules\n\nIntro.\n\n### Alpha\n\n{sentence}\n'
    after = f'# Notes\n\n## Rules\n\nIntro. {sentence}\n\n{sentence}\n\n### Alpha\n\n{sentence}\n'
    locator = locate_citation(outline_document(before, markdown=True), scope='src', path='MEMORY.md',
                              quote='needle', passage=_passage(before, f'Intro.\n\n### Alpha\n\n{sentence}'))
    assert locator.heading.path == ('Notes', 'Rules', 'Alpha')
    reading = read_locator(locator, outline_document(after, markdown=True), b'',
                           passage=_passage(after, f'Intro. {sentence}\n\n{sentence}'))
    assert (reading.status, reading.span) == ('modified', None)


def test_a_passage_bounds_its_quote_and_the_heading_still_tells_copies_inside_it_apart() -> None:
    """A quote is judged only inside the cited passage, and where the passage holds two copies under two headings
    with the same words around them, the heading the quote was cited under still names the cited copy."""
    sentence = 'Many words come first, and these words lead up to the needle and these words follow it all the way.'
    before = f'# Notes\n\n## Long\n\n### Alpha\n\n{sentence}\n'
    after = f'{before}\n### Beta\n\n{sentence}\n'
    locator = locate_citation(outline_document(before, markdown=True), scope='src', path='MEMORY.md',
                              quote='needle', passage=_passage(before, f'### Alpha\n\n{sentence}'))
    cited = after.encode().index(b'needle')
    reading = read_locator(locator, outline_document(after, markdown=True), b'',
                           passage=_passage(after, f'### Alpha\n\n{sentence}\n\n### Beta\n\n{sentence}'))
    assert (reading.status, reading.span) == ('current', (cited, cited + len('needle')))
    # Outside the passage, the same copies do not count.
    elsewhere = f'# Notes\n\n## Long\n\n### Alpha\n\nThese words are left.\n\n### Beta\n\n{sentence}\n'
    gone = read_locator(locator, outline_document(elsewhere, markdown=True), b'',
                        passage=_passage(elsewhere, '### Alpha\n\nThese words are left.'))
    assert gone.status == 'stale'
