"""Recall's handoff to exact search when relevance falls short.

A recall without a confident selection, or with nothing to return, ends with
one ``next`` line naming the ``browse`` call that searches each record's own
text for the query's terms: its identifiers, else its longest topic words.
The line reports a limit of this one result. It keeps the request's
workspaces, reads no session state and never follows a confident result.
"""
from __future__ import annotations

import json
import re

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
# What `filters.contains` accepts.
_CONTAINS_CHARS = 200
_LANES = {'memory': ['mem_', 'imp_'], 'corpus': ['corp_']}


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
    if identifiers:
        return list(identifiers.values())
    # The index's own words, as written: a symbol the tokenizer joins to a
    # word stays with it, so the search names what the index holds.
    with TextMatcher() as matcher:
        spans = [span for _, span in matcher.tokens(text)]
    words: dict[str, str] = {}
    for word in (text[span.start:span.end] for span in spans):
        if len(word) > 1 and word.casefold() not in _STOP_WORDS:
            words.setdefault(word.casefold(), word)
    # A stable sort keeps the earlier of two equally long words.
    longest = set(sorted(words.values(), key=len, reverse=True)[:_FALLBACK_WORDS])
    return [word for word in words.values() if word in longest]


def _contains(terms: list[str]) -> str | None:
    from daecore.storage.index.text_match import QueryError, QueryLimits, compile_query

    chosen: list[str] = []
    for term in terms:
        if len(' '.join([*chosen, term])) <= _CONTAINS_CHARS:
            chosen.append(term)
    # The suggestion must itself be a valid search, word limit included.
    while chosen:
        try:
            compile_query(' '.join(chosen), mode='all', limits=QueryLimits(max_chars=_CONTAINS_CHARS))
        except QueryError:
            chosen.pop()
        else:
            return ' '.join(chosen)
    return None


def recall_next(query: str, *, workspaces: str | list[str], result_type: str | None) -> str | None:
    """The ``next`` line for a recall that fell short, or None without a usable term."""
    contains = _contains(_terms(query))
    if contains is None:
        return None
    filters: dict = {'contains': contains, 'match': 'all'}
    if result_type in _LANES:
        filters['id_prefix'] = _LANES[result_type]
    arguments = f'filters={json.dumps(filters, ensure_ascii=False)}'
    if workspaces != 'current':
        arguments += f', workspaces={json.dumps(workspaces, ensure_ascii=False)}'
    return (f"No confident match. browse({arguments}) searches each record's text for these words; "
            'an empty result is not proof.')


__all__ = ['recall_next']
