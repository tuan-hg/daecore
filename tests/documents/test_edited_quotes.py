"""Finding what replaced a document's quoted words after an edit, and saying what they were and are now."""

from __future__ import annotations

from dataclasses import replace

import pytest

from daecore.documents.edited_quotes import compare_quote, read_edited_quote
from daecore.documents.locators import locate_citation, read_locator
from daecore.documents.outline import outline_document
from daecore.documents.replaced_words import COMPARED_CHARS

NOTES = (
    '# Limits\n\nRequests time out after 30 seconds by default. Uploads have no limit.\n\n'
    '## Retries\n\nA failed request is retried three times.\n'
)
QUOTE = 'Requests time out after 30 seconds by default.'


def _outline(text):
    return outline_document(text, markdown=True)


def _cite(quote=QUOTE, text=NOTES):
    return locate_citation(_outline(text), scope='ws-a', path='docs/limits.md', quote=quote)


def _shown(locator, text):
    """What a reply shows for a quote the document no longer holds: its words then and now, or None once it is gone."""
    outline = _outline(text)
    assert read_locator(locator, outline, b'').status == 'stale'
    reading = read_edited_quote(locator, outline)
    return None if reading is None else (reading.status, reading.heading, *compare_quote(locator, outline, reading.span))


@pytest.mark.parametrize('now', [
    'Requests time out after 60 seconds by default.',
    'Requests now time out after 30 seconds by default, unless the client asks for more.',
    'By default, requests time out\nafter 45 seconds.',
    # Other words took the sentence's place: the reader sees both and decides.
    'There is no timeout.',
])
def test_words_between_the_same_neighbors_replaced_the_quote(now) -> None:
    edited = 'Moved up.\n\n' + NOTES.replace(QUOTE, now)
    assert _shown(_cite(), edited) == ('modified', ('Limits',), QUOTE, ' '.join(now.split()))


@pytest.mark.parametrize('text', [
    NOTES.replace(QUOTE + ' ', ''),
    NOTES.replace('# Limits\n\nRequests time out after 30 seconds by default. Uploads have no limit.\n\n', ''),
    '',
], ids=['sentence', 'section', 'everything'])
def test_a_removed_sentence_is_gone(text) -> None:
    assert _shown(_cite(), text) is None


@pytest.mark.parametrize(('now', 'found'), [
    ('Requests time out after 60 seconds by default. Uploads stop at 2 GB.', 'Requests time out after 60 seconds by default.'),
    ('See the reference. Uploads stop at 2 GB.', None),
], ids=['keeps-its-words', 'other-words'])
def test_beside_one_neighbor_a_sentence_must_keep_half_of_the_words(now, found) -> None:
    edited = NOTES.replace(QUOTE + ' Uploads have no limit.', now)
    assert _shown(_cite(), edited) == (None if found is None else ('modified', ('Limits',), QUOTE, found))


def test_the_only_sentence_of_a_section_is_replaced_within_it() -> None:
    locator = _cite('A failed request is retried three times.')
    edited = NOTES.replace('retried three times', 'never retried') + '\n## Next\n\nOther text.\n'
    assert _shown(locator, edited) == (
        'modified', ('Limits', 'Retries'), 'A failed request is retried three times.', 'A failed request is never retried.')


def test_a_line_the_decoder_wrote_never_replaces_the_quote() -> None:
    now = 'Requests time out after 60 seconds by default.'
    text = NOTES.replace(QUOTE, now)
    start = text.index(now)
    assert read_edited_quote(_cite(), _outline(text)) is not None
    assert read_edited_quote(_cite(), replace(_outline(text), generated=((start, start + len(now)),))) is None


def test_words_that_still_stand_are_compared_with_what_surrounds_them() -> None:
    edited = _outline(NOTES.replace(QUOTE, QUOTE + ' Except on Windows.'))
    reading = read_locator(_cite(), edited, b'')
    assert reading.status == 'modified'
    was, now = compare_quote(_cite(), edited, reading.span)
    assert 'Except on Windows.' in now and 'Except' not in was
    renamed = _outline(NOTES.replace('# Limits', '# Limits before version 2', 1))
    reading = read_locator(_cite(), renamed, b'')
    was, now = compare_quote(_cite(), renamed, reading.span)
    assert 'Limits before version 2' in now and 'version 2' not in was


def test_a_change_of_spacing_alone_has_nothing_to_show() -> None:
    respaced = _outline(NOTES.replace('time out after', 'time out\nafter'))
    reading = read_locator(_cite(), respaced, b'')
    assert reading.status == 'modified'
    assert compare_quote(_cite(), respaced, reading.span) is None


def test_a_long_sentence_is_cut_at_words_around_the_part_that_differs() -> None:
    long = 'word ' * 80 + 'waits for 30 seconds before it stops.'
    text = f'# A\n\n{long}\n'
    _status, _heading, was, now = _shown(_cite(long, text), text.replace('30', '45'))
    assert was.startswith('word ') and 'waits for 30' in was and 'waits for 45' in now
    assert max(len(was), len(now)) <= COMPARED_CHARS
