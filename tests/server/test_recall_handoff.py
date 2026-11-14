"""Recall's handoff to exact search names one valid browse call in the request's own scope."""
from __future__ import annotations

import re

import pytest

from daecore.server.recall_handoff import recall_next
from daecore.storage.index.text_match import QueryLimits, TextMatcher, compile_query

_REASON = re.compile(r"(?:Nothing matched by relevance|No result reached the relevance threshold|Relevance is "
                     r"unconfirmed|Recall shows only its best 20 results)\. This lists records whose text "
                     r"contains all these words; it cannot apply the question's meaning, so an empty result "
                     r"is not proof\.")


def _browse_arguments(call: dict) -> dict:
    """The arguments the `next` entry hands to browse, with the reason that says what it can show."""
    assert set(call) == {'tool', 'arguments', 'reason'} and call['tool'] == 'browse', call
    assert _REASON.fullmatch(call['reason']), call['reason']
    return call['arguments']


def _contains(query: str) -> str:
    return _browse_arguments(recall_next(query, workspaces='current', id_prefix=None))['query']['where']['contains']


def test_identifiers_and_distinctive_spellings_lead_the_search():
    line = recall_next('Why does as_of skip retired revisions in MemoryStore?', workspaces='current',
                       id_prefix=None)

    assert _browse_arguments(line) == {'query': {'where': {'contains': 'as_of MemoryStore', 'match': 'all'}}}
    # Capitals past the first letter and digits mark a name even without an identifier.
    assert _contains('When did the LongMemEval decision change?') == 'LongMemEval'
    assert _contains('Why did BM25 lose to the dense lane?') == 'BM25'
    # A word already inside an identifier is not searched again.
    assert _contains('Is MemoryStore.get slower than MemoryStore?') == 'MemoryStore.get'


@pytest.mark.parametrize(('state', 'lead'), [
    ('empty', 'Nothing matched by relevance.'),
    ('low_confidence', 'No result reached the relevance threshold.'),
    ('unconfirmed', 'Relevance is unconfirmed.'),
    ('full', 'Recall shows only its best 20 results.'),
])
def test_the_reason_says_what_the_recall_delivered(state, lead):
    call = recall_next('retry budget', workspaces='current', id_prefix=None, state=state)
    assert call['reason'].startswith(lead + ' ') and _browse_arguments(call)


def test_the_search_keeps_the_request_date_bounds():
    line = recall_next('retry budget', workspaces='current', id_prefix=None,
                       recorded_from='2026-09-01', recorded_to='2026-09-30')

    assert _browse_arguments(line)['query']['where'] == {'contains': 'retry budget', 'match': 'all',
                                                  'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30'}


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


@pytest.mark.parametrize(('workspaces', 'id_prefix', 'expected'), [
    ('current', None, {}),
    ('all', None, {'workspaces': 'all'}),
    (['alpha-docs', 'beta-notes'], ('corp_',), {'workspaces': ['alpha-docs', 'beta-notes'],
                                                'id_prefix': ['corp_']}),
    ('current', ('mem_', 'imp_'), {'id_prefix': ['mem_', 'imp_']}),
    ('current', ('imp_',), {'id_prefix': ['imp_']}),
])
def test_the_search_keeps_the_request_scope(workspaces, id_prefix, expected):
    arguments = _browse_arguments(recall_next('retry budget', workspaces=workspaces, id_prefix=id_prefix))

    assert arguments.get('workspaces') == expected.get('workspaces')
    assert arguments['query']['where'].get('id_prefix') == expected.get('id_prefix')


def test_the_terms_form_one_valid_search_within_the_contains_bound():
    query = ' '.join(f'module_{index}.setting_name_{index}' for index in range(30))

    contains = _contains(query)

    assert 0 < len(contains) <= 200 and contains.split() == query.split()[:len(contains.split())]
    compile_query(contains, mode='all', limits=QueryLimits(max_chars=200))


def test_a_query_without_a_topic_term_names_no_search():
    assert recall_next('What is it, and why?', workspaces='all', id_prefix=None) is None


def test_handoff_names_a_listing_and_discloses_the_lost_semantic_constraint():
    call = recall_next('Which BM25 regressions were caused by MemoryStore?', workspaces='current',
                       id_prefix=('mem_',), recorded_from='2026-09-01', recorded_to='2026-09-30')
    assert 'lists' in call['reason'] and 'meaning' in call['reason']
    assert _browse_arguments(call)['query']['where'] == {
        'contains': 'BM25 MemoryStore', 'match': 'all', 'id_prefix': ['mem_'],
        'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30'}
    assert 'count' not in call['reason'] and call['reason'].endswith('an empty result is not proof.')
