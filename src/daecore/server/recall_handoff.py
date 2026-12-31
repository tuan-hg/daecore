"""Recall's handoff to exact search when relevance falls short.

The suggested ``browse`` call keeps the request's workspaces and date bounds. It never follows a confident
result, nor one ranked with reranking turned off, whose unconfirmed ranking is its normal state.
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
# The last part of a file path: a name whose extension begins with a letter,
# which a version such as 1.2 or a ratio such as 24/7 does not have.
_FILE_NAME = re.compile(r'[^/\\]*[^/\\.]\.[^\W\d_][^\W_]*')
# The question's words, with a double-quoted or backticked span kept as one.
_TOKEN = re.compile(r'"[^"]*"\S*|`[^`]*`\S*|\S+')
# What stands before a word that opens the text or a sentence, whose capital says nothing about it.
_SENTENCE_START = re.compile(r'(?:^|[.?!]["\')\]]*\s)["\'`(\[\s]*$')
# How the line opens, by what the recall delivered.
_LEADS = {
    'empty': 'Nothing matched by relevance.',
    'low_confidence': 'No result reached the relevance threshold.',
    'unconfirmed': 'Relevance is unconfirmed.',
    'full': 'Recall shows only its best results.',
    'exhausted': 'No ranked result is left to show.',
}


def _distinctive(word: str) -> bool:
    """A spelling that names one thing: a capital past its first letter, or a digit."""
    return any(char.isupper() for char in word[1:]) or any(char.isdigit() for char in word)


def _name(text: str, spans) -> list[str]:
    """The first longest run of two or more neighboring capitalized words, such as Park Slope, or nothing.

    One capitalized word alone does not count: it is often who asks, whom the record calls "the user".
    """
    longest, run, end = [], [], 0
    for span in spans:
        word = text[span.start:span.end]
        if (len(word) < 2 or not word[0].isupper() or word.casefold() in _STOP_WORDS
                or _SENTENCE_START.search(text[:span.start])):
            run = []
            continue
        run = [*run, word] if run and text[end:span.start].isspace() else [word]
        end = span.end
        if len(run) > max(1, len(longest)):
            longest = run
    return longest


def _file_path(token: str) -> str | None:
    """``token`` as the file path it writes, without the punctuation around it, or None.

    A word that only holds a slash, such as TCP/IP, is no path.
    """
    path = token.lstrip('"\'`([{<').rstrip('"\'`)]}>.,;:!?')
    if ('/' in path or '\\' in path) and _FILE_NAME.fullmatch(re.split(r'[/\\]', path)[-1]):
        return path
    return None


def _without_paths(query: str) -> tuple[str, str | None]:
    """The question's words without its paths, and the first file path it names.

    A path's own parts are not searched as words: a record's text rarely
    spells where something lives the way the question did. That holds for a
    web address and a folder written with backslashes too; a word that only
    holds a slash, such as TCP/IP, stays.
    """
    words, named, broken = [], None, False
    # A path in double quotes or backticks may hold spaces, so it is read whole.
    for token in _TOKEN.findall(query):
        path = _file_path(token)
        # After a backslash folder a space cut short, this is the rest of one unquoted path, not a file of its own.
        cut, broken = broken, path is None and '\\' in token
        if '://' in token or token.lstrip('"`(').lower().startswith('www.'):
            continue
        if path is not None:
            named = named or (path if not cut else None)
        elif '\\' not in token:
            words.append(token)
    return ' '.join(words), named


def _terms(text: str) -> list[str]:
    from daecore.storage.index.text_match import TextMatcher, identifier_terms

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
    if named := named or _name(text, spans):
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
    relevance threshold, items whose relevance could not be confirmed, a
    full set of results that more may follow, or the last of the ranked
    results a cursor read.
    """
    from daecore.read_vocabulary import MEMORY, WHERE, field

    text, path = _without_paths(query)
    contains = _contains(_terms(text))
    # Only memory names files, and the condition is refused when the request reads none.
    names_memory = id_prefix is None or any(kind in MEMORY for kind in id_prefix)
    named_file = path if path and names_memory and len(path) <= field(WHERE, 'named_file').limit else None
    if contains is None and named_file is None:
        return None
    where: dict = {}
    if contains is not None:
        where.update(contains=contains, match='all')
    if named_file is not None:
        where['named_file'] = named_file
    if id_prefix is not None:
        where['id_prefix'] = list(id_prefix)
    # Browse reads both bounds as recall does: the day a memory was saved, a
    # passage's document date, undated passages left out.
    if recorded_from is not None:
        where['recorded_from'] = recorded_from
    if recorded_to is not None:
        where['recorded_to'] = recorded_to
    arguments: dict = {'query': {'where': where}}
    if workspaces != 'current':
        arguments['workspaces'] = workspaces
    listed = ('records whose text contains all these words' if named_file is None else
              'memories that name this file' + (' and contain all these words' if contains is not None else ''))
    return {'tool': 'browse', 'arguments': arguments,
            'reason': (f"{_LEADS[state]} This lists {listed}; it cannot apply the question's meaning, so an "
                       'empty result means no such record exists, not that the question has no answer.')}


__all__ = ['recall_next']
