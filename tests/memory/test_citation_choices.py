"""Which refused citations get choices, judged against the target each one named."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory import citation_choices as choosing
from daecore.memory.citation_choices import citation_choices, part_found
from daecore.memory.citation_resolution import CitationTargets, RefusedCitation
from daecore.memory.records.citations import (
    CitationError,
    CitationInput,
    CitationTarget,
    DocumentTarget,
    bind_target,
)
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import corp_ref, imp_ref, mem_ref

NOTES = (
    '# Notes\n\nKeep the logs.\n\n## Weekly\n\nKeep the logs.\nThen rest.\n\nThen keep on.\nKeep the logs.\n\n'
    '## Monthly\n\nKeep the logs.\n'
)
WEEKLY = 'Keep the logs.\nThen rest.\n\nThen keep on.\nKeep the logs.'
QUOTE, CLAIM = 'Keep the logs.', 'The logs are kept.'
PATH = 'docs/notes.md'
FILE, PASSAGE = document_id('ws-docs', PATH), corp_ref('weekly')
MONTHLY = heading_id('ws-docs', PATH, ('Notes', 'Monthly'), 0)


def _found(target_id, text=NOTES, **placed):
    found = document_target(target_id, text, **placed)
    return CitationTarget(found.pop('id'), found.pop('content'), document=DocumentTarget(**found))


def _refused(target_id, *, quote=QUOTE, code='ambiguous_quote', text=NOTES, **placed):
    return RefusedCitation(CitationInput(target_id, target_quote=quote), CitationError(code, 'refused'), CLAIM,
                           _found(target_id, text, **placed))


def _index(paths=None, text=NOTES):
    """What finds the notes, their headings and one passage by id, and as ``paths`` says what a path names."""
    entries = outline_document(text, markdown=True).headings
    places = {FILE: {'entry': 0}, PASSAGE: {'words': WEEKLY},
              **{heading_id('ws-docs', PATH, entry.path, entry.duplicate): {'entry': entry.ordinal} for entry in entries}}

    def resolve(reference):
        if isinstance(reference, str):
            return document_target(reference, text, **places[reference])
        if reference[1] not in (paths or {}):
            raise CitationError('not_indexed', 'no such file', field='target_path')
        return paths[reference[1]]

    return lambda _inputs: resolve


def _choices(refused, *, index=None, until=math.inf):
    return list(citation_choices(refused, index or _index(), until=until))


def _quotes(refused):
    return [(choice.target_id, choice.target_quote) for choice in _choices(refused)]


def test_a_passage_is_quoted_by_its_own_lines_alone() -> None:
    """The copy above the passage is not one of its words, and a heading over it would hold that copy too."""
    refused = _refused(PASSAGE, words=WEEKLY)
    assert _quotes(refused) == [(PASSAGE, 'Keep the logs. Then rest.'), (PASSAGE, 'Then keep on. Keep the logs.')]
    for choice in _choices(refused):
        bind_target(refused.target, choice.target_quote)


@pytest.mark.parametrize('elsewhere', [
    {},
    {f'{PATH}#Monthly': document_target(FILE, NOTES, entry=2), f'{PATH}#monthly': document_target(FILE, NOTES, entry=0)},
    {f'{PATH}#Monthly': document_target(FILE, NOTES, path='docs/other.md', entry=3)},
], ids=['refused', 'another-section', 'another-file'])
def test_a_path_that_does_not_lead_to_the_copy_is_never_offered(elsewhere) -> None:
    """A title can also be the name of an anchor, or read as a way to another file. The heading's id is left then."""
    refused = _refused(FILE, entry=0)
    by_path = replace(refused, item=replace(refused.item, target_id=None, target_path=PATH))
    offered = _choices(by_path, index=_index({PATH: document_target(FILE, NOTES, entry=0), **elsewhere}))
    assert [(choice.target_id, choice.target_path) for choice in offered] == [(None, PATH)] * 3 + [(MONTHLY, None)]


def test_a_title_that_leads_to_another_copy_of_the_words_is_not_offered_for_this_one() -> None:
    text = '# Notes\n\n## A\n\nKeep the logs.\n\n## B\n\nKeep the logs.\n'
    refused = _refused(FILE, entry=0, text=text)
    by_path = replace(refused, item=replace(refused.item, target_id=None, target_path=PATH))
    first = document_target(FILE, text, entry=2)
    offered = _choices(by_path, index=_index({f'{PATH}#A': first, f'{PATH}#B': first}, text=text))
    assert [(choice.target_path, choice.target_id) for choice in offered] == [
        (f'{PATH}#A', None), (None, heading_id('ws-docs', PATH, ('Notes', 'B'), 0))]


def test_a_path_whose_title_leads_to_the_copy_is_offered_first() -> None:
    refused = _refused(FILE, entry=0)
    by_path = replace(refused, item=replace(refused.item, target_id=None, target_path=f'{PATH}#Notes'))
    offered = _choices(by_path, index=_index({f'{PATH}#Notes': document_target(FILE, NOTES, entry=1),
                                              f'{PATH}#Monthly': document_target(FILE, NOTES, entry=3)}))
    assert offered[-1] == replace(by_path.item, target_path=f'{PATH}#Monthly')


def test_an_index_that_fails_ends_the_search_instead_of_being_asked_for_each_copy() -> None:
    asked = []

    def broken(reference):
        asked.append(reference)
        raise CitationError('citation_lookup_failed', 'locked', retryable=True)

    with pytest.raises(CitationError, match='locked'):
        _choices(_refused(FILE, entry=0), index=lambda _inputs: broken)
    assert len(asked) == 1


@pytest.mark.parametrize('target_id', [mem_ref('owned'), imp_ref('imported')], ids=['saved-memory', 'imported-memory'])
def test_a_memorys_words_are_never_repeated(target_id) -> None:
    refused = _refused(target_id, words=WEEKLY)
    if target_id.startswith('mem_'):
        refused = replace(refused, target=CitationTarget(target_id, NOTES, binding={}))
    assert _quotes(refused) == []
    missing = replace(refused, item=replace(refused.item, target_quote='Keep the logs forever.'),
                      error=CitationError('quote_not_found', 'refused'))
    assert part_found(missing, until=math.inf) is None


def test_a_renewal_is_offered_nothing_since_its_words_belong_to_one_place() -> None:
    refused = _refused(FILE, entry=0)
    assert _quotes(refused) != []
    bound = object()
    renewal = replace(refused.target, document=replace(refused.target.document, renewing=bound))
    assert _quotes(replace(refused, target=renewal)) == []


def test_only_a_quote_that_was_refused_for_its_place_is_searched_for() -> None:
    # The words stand once, so it is something else that was wrong, such as the memory's own quote.
    assert _quotes(_refused(FILE, entry=0, quote='Then rest.')) == []
    assert _quotes(_refused(FILE, entry=0, quote=None, code='quote_required')) == []
    # The quote was refused for another reason.
    assert part_found(_refused(FILE, entry=0, quote='Keep the logs forever.'), until=math.inf) is None


@pytest.mark.parametrize(('placed', 'quote', 'part'), [
    ({'entry': 0}, 'Keep the logs forever.', 'Keep the logs'),
    ({'words': 'Then rest.'}, 'Then rest and keep the logs.', None),
    ({'words': 'Then keep on.'}, 'Then keep on and on.', 'Then keep on'),
], ids=['file', 'outside-the-passage', 'inside-the-passage'])
def test_the_part_found_stands_where_the_quote_was_sought(placed, quote, part) -> None:
    refused = _refused(FILE if 'entry' in placed else PASSAGE, quote=quote, code='quote_not_found', **placed)
    assert part_found(refused, until=math.inf) == part
    assert part_found(refused, until=-math.inf) is None


def test_a_line_the_files_reader_wrote_is_no_part_of_a_quote() -> None:
    refused = _refused(FILE, entry=0, quote='Links on this page: b.html', code='quote_not_found',
                       text='# Report\n\nLinks on this page: a.html\n\nReal words stand here.\n')
    line = refused.target.document.outline.text.index('Links'), refused.target.document.outline.text.index('\n\nReal')
    outline = replace(refused.target.document.outline, generated=(line,))
    assert part_found(refused, until=math.inf) == 'Links on this page:'
    written = replace(refused.target, document=replace(refused.target.document, outline=outline))
    assert part_found(replace(refused, target=written), until=math.inf) is None


@pytest.mark.parametrize(('source_quote', 'kept'), [('logs', 'logs'), ('no such words', None)])
def test_a_choice_leaves_out_a_quote_of_the_memory_that_would_get_it_refused_again(source_quote, kept) -> None:
    refused = _refused(FILE, entry=0)
    refused = replace(refused, item=replace(refused.item, source_quote=source_quote))
    assert {choice.source_quote for choice in _choices(refused)} == {kept}


def test_a_line_that_holds_the_words_twice_is_offered_once() -> None:
    text = '# Notes\n\nsave = save or None\n\nload = None\n'
    offered = _choices(_refused(FILE, entry=0, quote='save', text=text), index=_index(text=text))
    assert [choice.target_quote for choice in offered] == ['save = save or None']


def test_the_search_ends_when_its_time_is_up() -> None:
    assert _choices(_refused(FILE, entry=0), until=-math.inf) == []


def test_words_too_common_to_help_are_not_searched_for(monkeypatch) -> None:
    refused = _refused(FILE, entry=0)
    assert len(_quotes(refused)) == 4
    # Among many copies only headings are offered, since the lines around each are compared with those of every other.
    monkeypatch.setattr(choosing, 'WIDENED_MAX', 3)
    assert _quotes(refused) == [(MONTHLY, QUOTE)]
    monkeypatch.setattr(choosing, 'COPIES_MAX', 3)
    assert _quotes(refused) == []


def test_every_copy_is_sought_however_many_are_looked_up_together(monkeypatch) -> None:
    refused, together = _refused(FILE, entry=0), _quotes(_refused(FILE, entry=0))
    monkeypatch.setattr(choosing, 'LOOKED_UP_TOGETHER', 1)
    assert _quotes(refused) == together


def test_a_requests_targets_are_found_without_a_memory_store() -> None:
    """The search looks up files alone, after the write has let go of the store."""
    assert CitationTargets(None, _index()(())).resolve(CitationInput(MONTHLY)).document.entry == 3
