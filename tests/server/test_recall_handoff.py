"""Recall's handoff to exact search names one valid browse call in the request's own scope."""
from __future__ import annotations

import json
import re

import pytest

from daecore.server.recall_handoff import recall_next
from daecore.storage.index.text_match import QueryLimits, TextMatcher, compile_query

_LINE = re.compile(r"No confident match\. browse\(filters=(\{.*?\})(?:, workspaces=(.+))?\) searches each "
                   r"record's text for these words; an empty result is not proof\.")


def _browse_arguments(line: str) -> dict:
    """The arguments the `next` line hands to browse, read back as an agent would."""
    match = _LINE.fullmatch(line)
    assert match, line
    return {'filters': json.loads(match[1]), **({'workspaces': json.loads(match[2])} if match[2] else {})}


def _contains(query: str) -> str:
    return _browse_arguments(recall_next(query, workspaces='current', result_type=None))['filters']['contains']


def test_the_query_identifiers_are_searched_whole():
    line = recall_next('Why does as_of skip retired revisions in MemoryStore?', workspaces='current',
                       result_type=None)

    assert _browse_arguments(line) == {'filters': {'contains': 'as_of MemoryStore', 'match': 'all'}}


def test_without_identifiers_the_four_longest_topic_words_keep_their_order():
    assert _contains('Why was the retry limit for the payment gateway chosen at three?') == (
        'retry payment gateway chosen')


def test_terms_keep_their_spelling_since_folding_can_change_an_indexed_word():
    assert _contains('Where is the Straße depot, or the STRASSE?') == 'Straße depot'
    assert _contains('Is x_y read before a_b_c?') == 'x_y a_b_c'


def test_topic_words_are_the_index_words_with_any_symbol_they_join():
    brain = '\U0001f9e0'
    with TextMatcher() as matcher:
        # The premise: the native tokenizer joins this symbol to the word beside it.
        assert [word for word, _ in matcher.tokens(f'brain{brain}')] == [f'brain{brain}']
    assert _contains(f'Where is the brain{brain} note?') == f'brain{brain} note'
    # An identifier keeps a symbol the index reads as its own word.
    assert _contains(f'Where is foo_{brain} set?') == f'foo_{brain}'


def test_paths_and_abbreviations_are_not_searched_as_identifiers():
    assert _contains('Does src/daecore/server/recall.py read as_of?') == 'as_of'
    assert _contains('Where is C:\\projects\\daecore configured') == 'configured'
    assert _contains('Why back off, e.g. between retries?') == 'back retries'


@pytest.mark.parametrize(('workspaces', 'result_type', 'expected'), [
    ('current', None, {}),
    ('all', None, {'workspaces': 'all'}),
    (['alpha-docs', 'beta-notes'], 'corpus', {'workspaces': ['alpha-docs', 'beta-notes'],
                                              'id_prefix': ['corp_']}),
    ('current', 'memory', {'id_prefix': ['mem_', 'imp_']}),
])
def test_the_search_keeps_the_request_scope(workspaces, result_type, expected):
    arguments = _browse_arguments(recall_next('retry budget', workspaces=workspaces, result_type=result_type))

    assert arguments.get('workspaces') == expected.get('workspaces')
    assert arguments['filters'].get('id_prefix') == expected.get('id_prefix')


def test_the_terms_form_one_valid_search_within_the_contains_bound():
    query = ' '.join(f'module_{index}.setting_name_{index}' for index in range(30))

    contains = _contains(query)

    assert 0 < len(contains) <= 200 and contains.split() == query.split()[:len(contains.split())]
    compile_query(contains, mode='all', limits=QueryLimits(max_chars=200))


def test_a_query_without_a_topic_term_names_no_search():
    assert recall_next('What is it, and why?', workspaces='all', result_type=None) is None
