"""Recall's handoff to exact search when relevance falls short.

A recall without a confident selection, or with nothing to return, suggests
first the ``browse`` call that searches each record's own text for the
query's terms: its identifiers and distinctive spellings, else its longest
topic words. Its reason reports a limit of this one result. The call keeps
the request's workspaces and date bounds, reads no session state and never
follows a confident result, nor results from a profile without a reranker,
whose unconfirmed ranking is its normal state.
"""
from __future__ import annotations

import re

from daecore.server.next_calls import NextCall

# Function words name no topic; a search for them matches nearly everything.
_STOP_WORDS = frozenset("""
    a about above after again against all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each either for from further had has have
    having he her here hers him his how i if in into is it its itself just me might more most must my no
    nor not now of off on once only or other our out over own same she should so some such than that the
    their them then there these they this those through to too under until up very was we were what when
    where which while who whom whose why will with would you your
""".split())
# Dotted single letters such as "e.g." are spelled like identifiers but name nothing.
_ABBREVIATION = re.compile(r'(?:[^\W\d_]\.)+[^\W\d_]')
_FALLBACK_WORDS = 4
# How the line opens, by what the recall delivered.
_LEADS = {
    'empty': 'Nothing matched by relevance.',
    'low_confidence': 'No result reached the relevance threshold.',
    'unconfirmed': 'Relevance is unconfirmed.',
    'full': 'Recall shows only its best 20 results.',
}


def _distinctive(word: str) -> bool:
    """A spelling that names one thing: a capital past its first letter, or a digit."""
    return any(char.isupper() for char in word[1:]) or any(char.isdigit() for char in word)


def _terms(query: str) -> list[str]:
    from daecore.storage.index.text_match import TextMatcher, identifier_terms

    # A path names where something lives, which a record's own text rarely spells.
    text = ' '.join(token for token in query.split() if '/' not in token and '\\' not in token)
    # Spellings stay as written: folding them here could change the words
    # the index holds (Straße is not strasse); repeats differ only in case.
    identifiers: dict[str, str] = {}
    for term in identifier_terms(text):
        if not _ABBREVIATION.fullmatch(term):
            identifiers.setdefault(term.casefold(), term)
    # The index's own words, as written: a symbol the tokenizer joins to a
    # word stays with it, so the search names what the index holds.
    with TextMatcher() as matcher:
        spans = [span for _, span in matcher.tokens(text)]
    words: dict[str, str] = {}
    for word in (text[span.start:span.end] for span in spans):
        if len(word) > 1 and word.casefold() not in _STOP_WORDS:
            words.setdefault(word.casefold(), word)
    # Identifiers and distinctive spellings such as MemoryStore or BM25 narrow
    # an all-words search most; words inside an identifier are not repeated.
    named = [*identifiers.values(), *(word for key, word in words.items()
                                      if _distinctive(word) and not any(key in name for name in identifiers))]
    if named:
        return named[:_FALLBACK_WORDS]
    # A stable sort keeps the earlier of two equally long words.
    longest = set(sorted(words.values(), key=len, reverse=True)[:_FALLBACK_WORDS])
    return [word for word in words.values() if word in longest]


def _contains(terms: list[str]) -> str | None:
    from daecore.read_vocabulary import WHERE, field
    from daecore.storage.index.text_match import QueryError, QueryLimits, compile_query

    limit = field(WHERE, 'contains').limit
    chosen: list[str] = []
    for term in terms:
        if len(' '.join([*chosen, term])) <= limit:
            chosen.append(term)
    # The suggestion must itself be a valid search, word limit included.
    while chosen:
        try:
            compile_query(' '.join(chosen), mode='all', limits=QueryLimits(max_chars=limit))
        except QueryError:
            chosen.pop()
        else:
            return ' '.join(chosen)
    return None


def recall_next(query: str, *, workspaces: str | list[str], id_prefix: tuple[str, ...] | None,
                recorded_from: str | None = None, recorded_to: str | None = None,
                state: str = 'empty') -> NextCall | None:
    """The exact-search call for a recall that fell short, or None without a usable term.

    ``state`` says what the recall delivered: nothing, items below the
    relevance threshold, items whose relevance could not be confirmed, or a
    full set of results that more may follow.
    """
    contains = _contains(_terms(query))
    if contains is None:
        return None
    where: dict = {'contains': contains, 'match': 'all'}
    if id_prefix is not None:
        where['id_prefix'] = list(id_prefix)
    # Browse reads both bounds as recall does: the day a memory was saved, a
    # passage's own or document date, undated passages left out.
    if recorded_from is not None:
        where['recorded_from'] = recorded_from
    if recorded_to is not None:
        where['recorded_to'] = recorded_to
    arguments: dict = {'query': {'where': where}}
    if workspaces != 'current':
        arguments['workspaces'] = workspaces
    return {'tool': 'browse', 'arguments': arguments,
            'reason': (f'{_LEADS[state]} This lists records whose text contains all these words; it cannot '
                       "apply the question's meaning, so an empty result is not proof.")}


__all__ = ['recall_next']
