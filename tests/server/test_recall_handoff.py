"""Recall's handoff to exact search names one valid browse call in the request's own scope."""
from __future__ import annotations

import re

import pytest

from daecore.server.recall_handoff import recall_next
from daecore.storage.index.text_match import QueryLimits, TextMatcher, compile_query

_REASON = re.compile(r"(?:Nothing matched by relevance|No result reached the relevance threshold|Relevance is "
                     r"unconfirmed|Recall shows only its best results)\. This lists (?:records whose text "
                     r"contains all these words|memories that name this file(?: and contain all these words)?); "
                     r"it cannot apply the question's meaning, so an empty result means no such record exists, not that the "
                     r"question has no answer\.")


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
    ('full', 'Recall shows only its best results.'),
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


def test_a_name_of_several_words_is_searched_instead_of_the_longest_words():
    # The longest words here describe the question, and no saved memory holds them all.
    assert _contains("What is Alex's usual Park Slope cafe, including its identifying location details?") == 'Park Slope'
    # The longest name wins, the first of two equally long ones, and never more than four of its words.
    assert _contains('Where did Alex and Riley meet Sam Ortiz at Park Slope Cafe?') == 'Park Slope Cafe'
    assert _contains('Did Sam Ortiz visit Park Slope?') == 'Sam Ortiz'
    assert _contains('Who runs the Greater New York Harbor Trust today?') == 'Greater New York Harbor'
    # Words a mark or another word parts are not one name.
    assert _contains('Was the supplier Acme, Borealis or Cobalt chosen?') == 'supplier Borealis Cobalt chosen'
    # An identifier or a distinctive spelling still narrows more than a name.
    assert _contains('Why did Sam Ortiz replace BM25?') == 'BM25'


def test_the_capital_that_opens_a_sentence_names_nothing():
    assert _contains('Summarize Riley notes about the budget') == 'Summarize Riley notes budget'
    assert _contains('It moved. Find Riley notes about the budget') == 'moved Riley notes budget'
    assert _contains('Summarize Sam Ortiz notes') == 'Sam Ortiz'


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
    # A web address is neither words to search nor a file a memory names.
    assert recall_next('Is the retry budget at https://example.com/page.html current?', workspaces='current',
                       id_prefix=None)['arguments'] == {'query': {'where': {'contains': 'retry budget current',
                                                                           'match': 'all'}}}
    assert recall_next('Why do www.example.com/page.html redirects fail?', workspaces='current',
                       id_prefix=None)['arguments'] == {'query': {'where': {'contains': 'redirects fail',
                                                                           'match': 'all'}}}


def _where(query: str, id_prefix=None) -> dict | None:
    call = recall_next(query, workspaces='current', id_prefix=id_prefix)
    return _browse_arguments(call)['query']['where'] if call is not None else None


def test_a_file_path_selects_the_memories_that_name_the_file():
    assert _where('Does src/daecore/server/recall.py read as_of?') == {
        'contains': 'as_of', 'match': 'all', 'named_file': 'src/daecore/server/recall.py'}
    # The punctuation around a path is the sentence's; only the first of two paths is searched.
    assert _where('what about "docs/guides/setup.md", and tests/server/test_x.py?') == {
        'named_file': 'docs/guides/setup.md'}
    assert _where('Why does C:\\projects\\daecore\\relay.py retry?') == {
        'contains': 'retry', 'match': 'all', 'named_file': 'C:\\projects\\daecore\\relay.py'}
    # A quoted path keeps its spaces. Unquoted, a space cuts it, and its tail is not offered as a file of its own.
    assert _where('Why does "C:\\Program Files\\Daecore\\config.toml" retry?') == {
        'contains': 'retry', 'match': 'all', 'named_file': 'C:\\Program Files\\Daecore\\config.toml'}
    assert _where('Why does `docs/Release Notes/plan.md` retry?')['named_file'] == 'docs/Release Notes/plan.md'
    assert _where('Why does C:\\Program Files\\Daecore\\config.toml retry?') == {'contains': 'retry', 'match': 'all'}
    call = recall_next('What changed in docs/runbook.md?', workspaces='current', id_prefix=None)
    assert 'memories that name this file and contain all these words' in call['reason']
    assert 'memories that name this file;' in recall_next('docs/runbook.md?', workspaces='all', id_prefix=None)['reason']


def test_a_search_of_source_passages_alone_names_no_file():
    """Only memory names files, so browse refuses the condition for a request that reads none."""
    assert _where('Does src/daecore/server/recall.py read as_of?', ('corp_',)) == {
        'contains': 'as_of', 'match': 'all', 'id_prefix': ['corp_']}
    assert _where('docs/runbook.md?', ('corp_',)) is None
    assert _where('What changed in docs/runbook.md?', ('corp_', 'imp_'))['named_file'] == 'docs/runbook.md'


def test_a_word_with_a_slash_is_searched_and_is_no_file():
    assert _where('How does TCP/IP keepalive interact with the client/server timeout?') == {
        'contains': 'TCP/IP client/server', 'match': 'all'}
    assert _where('Is read/write I/O slower on v1.2/v1.3?') == {'contains': 'read/write I/O v1.2/v1.3', 'match': 'all'}
    # A folder has no file name to match.
    assert _where('Which decision covers src/daecore/server?') == {'contains': 'src/daecore/server', 'match': 'all'}


@pytest.mark.parametrize('query', [
    'Does src/daecore/server/recall.py read as_of?', 'docs/runbook.md?',
    'Why does C:\\projects\\daecore\\relay.py retry?', 'How does TCP/IP keepalive interact with client/server?',
    'Is read/write I/O slower on v1.2/v1.3?', 'Which decision covers src/daecore/server?',
])
@pytest.mark.parametrize('id_prefix', [None, ('mem_',), ('corp_',), ('corp_', 'imp_')])
def test_every_suggestion_is_a_selection_browse_accepts(query, id_prefix):
    from daecore.memory.filter_request import compile_filters

    where = _where(query, id_prefix)
    if where is not None:
        compile_filters(where, resolve_workspace=lambda name: name)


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
    assert 'count' not in call['reason'] and call['reason'].endswith('not that the question has no answer.')
