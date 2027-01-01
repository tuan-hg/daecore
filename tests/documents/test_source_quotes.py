"""Judging a quote of a source file against the file as it is now, and binding it to the file again."""

from __future__ import annotations

import pytest

from daecore.documents.locators import LocatorError
from daecore.documents.replaced_words import SOUGHT_MAX
from daecore.documents.source_quotes import SourceReading, locate_source_quote, read_source_quote

QUOTE, EDITED = 'MAX_RETRIES = 3', 'MAX_RETRIES = 5'
CODE = f'class Upload:\n    {QUOTE}\n    TIMEOUT = 30\n\n\nclass Download:\n    CHUNK = 4096\n'
COPIED = f'{CODE}    {QUOTE}\n'
BLOCK = 'class {}:\n    {}\n    TIMEOUT = 30\n    CHUNK = 4096\n'
TABLES = 'from app.storage.index.tables import metadata'


def _cite(text=CODE, **renewing):
    return locate_source_quote(text, QUOTE, scope='ws-a', path='src/client.py', **renewing)


@pytest.mark.parametrize('text', [
    COPIED,
    CODE.replace('TIMEOUT = 30', 'TIMEOUT = 60'),
    CODE.replace(QUOTE, f'if fast:\n        {QUOTE}'),
    COPIED.replace(QUOTE, f'{QUOTE} if fast else 5', 1),
    COPIED.replace(f'    {QUOTE}\n', '', 1),
], ids=['copied', 'other-code-beside-it', 'indented', 'code-added-on-its-line', 'moved'])
def test_a_quote_is_current_while_its_words_stand(text) -> None:
    assert read_source_quote(_cite(), text) == SourceReading('current')


@pytest.mark.parametrize('text', [CODE, COPIED], ids=['alone', 'beside-a-copy'])
def test_an_edited_quote_shows_what_stands_in_its_place(text) -> None:
    """A copy elsewhere in the file is not the place the memory cited."""
    assert read_source_quote(_cite(), text.replace(QUOTE, EDITED, 1)) == SourceReading('modified', (QUOTE, EDITED))


def test_a_changed_value_is_noticed_in_a_block_that_was_copied_whole() -> None:
    """The lines after the quote now stand twice, so only the line before it tells the two blocks apart."""
    cited = _cite(BLOCK.format('Upload', QUOTE))
    now = f"{BLOCK.format('Upload', EDITED)}\n\n{BLOCK.format('Download', QUOTE)}"
    assert read_source_quote(cited, now) == SourceReading('modified', (QUOTE, EDITED))


@pytest.mark.parametrize(('quote', 'was', 'now'), [
    ('RETRIES = 3', 'import time\n\nRETRIES = 3\nTIMEOUT = 30\nCHUNK = 4096\n',
     'import time\n\nUPLOAD_TIMEOUT = 30\nCHUNK = 4096\n\n\nclass Client:\n    RETRIES = 3\n'),
    ('RETRIES = 3', 'TIMEOUT = 30\nRETRIES = 3\n\n\ndef upload(data):\n    pass\n',
     'TIMEOUT = 30  # seconds\n\n\ndef upload(data):\n    pass\n\n\nclass Client:\n    RETRIES = 3\n'),
    ('retries,', 'def upload(retries, timeout):\n    pass\n',
     'def upload(max_timeout):\n    pass\n\n\ndef download(retries, chunk):\n    pass\n'),
    ('from app.profile import (', 'import json\nfrom app.profile import (\n    CPU_PROVIDER,\n    CUDA_PROVIDER,\n    Profile,\n)\n',
     'import json\nfrom app.hardware import CPU_PROVIDER, CUDA_PROVIDER\nfrom app.profile import (\n    Profile,\n)\n'),
    (TABLES, f'import app\n{TABLES}\nfrom app.storage.index.tables import key\n',
     f'import app\nfrom app.keys import master\n{TABLES}\nfrom app.storage.payloads import verify\n'),
    ('if plan.live:', 'def check(plan):\n    if plan.live:\n        raise ValueError("no plan is allowed")\n',
     'def check(plan):\n    if plan.offline:\n        raise ValueError("no plan is open")\n'
     '    if plan.live:\n        raise ValueError("no plan is allowed")\n'),
], ids=['a-longer-name-after-it', 'a-comment-on-the-line-before-it', 'a-longer-name-on-its-line', 'the-same-names-in-a-new-import',
        'its-own-first-words', 'new-code-like-it-above'])
def test_an_untouched_or_moved_line_is_not_called_changed_by_what_its_neighbors_became(quote, was, now) -> None:
    cited = locate_source_quote(was, quote, scope='ws-a', path='src/client.py')
    assert read_source_quote(cited, now) == SourceReading('current')


@pytest.mark.parametrize(('comment', 'status'), [('# Raised in March.', 'modified'), ('# Raised in March.' * 20, 'current')],
                         ids=['short', 'long'])
def test_a_text_far_longer_than_the_quote_is_not_taken_for_its_edit(comment, status) -> None:
    assert read_source_quote(_cite(), COPIED.replace(QUOTE, f'{comment}\n    {EDITED}', 1)).status == status


def test_a_place_is_not_sought_among_too_many_copies() -> None:
    copies = f'    {QUOTE}\n' * SOUGHT_MAX
    assert read_source_quote(_cite(), CODE.replace(QUOTE, EDITED) + copies).status == 'modified'
    assert read_source_quote(_cite(), CODE.replace(QUOTE, EDITED) + copies + f'    {QUOTE}\n').status == 'current'


def test_words_that_run_into_their_neighbor_still_stand_in_place() -> None:
    """A bracket fewer after the quote leaves the text stored after it starting inside the quote."""
    cited = locate_source_quote('if (ready(plan)):\n    start()\n', 'ready(plan)', scope='ws-a', path='src/run.py')
    assert cited.suffix.startswith('):')
    assert read_source_quote(cited, 'if (quick\n        or ready(plan):\n    start()\n') == SourceReading('current')


def test_the_edge_of_the_file_is_a_neighbor_too() -> None:
    cited = _cite(f'{QUOTE}\nTIMEOUT = 30\n')
    assert cited.prefix is None
    assert read_source_quote(cited, f'{EDITED}\nTIMEOUT = 30\n\n{QUOTE}\n') == SourceReading('modified', (QUOTE, EDITED))
    # No text is stored before it, so the words themselves must show that a longer name took their place.
    assert read_source_quote(cited, f'UPLOAD_{QUOTE}\nTIMEOUT = 30\n').words == (QUOTE, f'UPLOAD_{QUOTE}')


def test_a_renewal_never_moves_to_a_copy_once_the_cited_words_were_edited() -> None:
    with pytest.raises(LocatorError, match=f'{EDITED!r} now stands in src/client.py') as refused:
        _cite(COPIED.replace(QUOTE, EDITED, 1), renewing=_cite())
    assert refused.value.code == 'quote_not_found'
    # Asked for as new, the copy is a place like any other.
    assert _cite(COPIED.replace(QUOTE, EDITED, 1)).prefix.endswith('CHUNK = 4096\n    ')


def test_a_renewal_stores_the_text_beside_the_words_as_it_is_now() -> None:
    renewed = _cite(CODE.replace('TIMEOUT = 30', 'TIMEOUT = 60'), renewing=_cite())
    assert 'TIMEOUT = 60' in renewed.suffix and renewed.quote == QUOTE
