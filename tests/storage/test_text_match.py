"""Literal identifiers and native words share one confirmation contract."""
import time
import tracemalloc

import pytest

from daecore.storage.index.text_match import (
    QueryError,
    QueryLimits,
    TextMatcher,
    compile_query,
    identifier_terms,
)


def test_long_repeated_phrase_uses_query_sized_matching_state():
    query = compile_query(' '.join(['word'] * 400 + ['end']), mode='phrase', limits=QueryLimits(3000))
    body = 'word ' * 10000 + 'end'
    tracemalloc.start()
    try:
        with TextMatcher() as matcher:
            span = matcher.first_span(query, body)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert span is not None and body[span.start:span.end] == query.text
    assert peak < 12 * 1024 * 1024


def test_repeated_phrase_prefix_mismatch_keeps_overlapping_candidates():
    query = compile_query('a a b a a c', mode='phrase', limits=QueryLimits(100))
    body = 'a a b a a b a a c'
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    assert span is not None and body[span.start:span.end] == query.text


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
@pytest.mark.parametrize(('query', 'body', 'expected'), [
    ('as_of', 'prefix AS_OF suffix', 'AS_OF'),
    ('as_of', 'my_as_of as_of_date as of', None),
    ('foo.bar', 'foo bar', None),
    ('foo/bar', 'x foo/bar y', 'foo/bar'),
    ('foo-bar', 'x FOO-BAR y', 'FOO-BAR'),
    ('fooBar', 'foo bar foobars', None),
    ('fooBar', 'FOOBAR', 'FOOBAR'),
    # Capitalization never makes a whole identifier, so a joined spelling still matches.
    ('LongMemEval', 'the LongMemEval-S run', 'LongMemEval'),
    ('longmemeval', 'the LongMemEval-S run', 'LongMemEval'),
    ('résumé', 'a RESUME entry', 'RESUME'),
    ('as_of', 'café 😀 e\u0301 AS_OF.', 'AS_OF'),
    ('STRASSE_name', 'Straße_name', 'Straße_name'),
    ('ffi_name', 'ﬃ_name', 'ﬃ_name'),
    ('a\u0345_name', 'a\u03b9_name', 'a\u03b9_name'),
    ('café_name', 'cafe_name', None),
    ('/src/a.py', '/src/a.py', '/src/a.py'),
    ('as_of', '`as_of`', 'as_of'),
])
def test_matches_and_python_spans(mode, query, body, expected):
    compiled = compile_query(query, mode=mode, limits=QueryLimits(200))
    with TextMatcher() as matcher:
        span = matcher.first_span(compiled, body)
    assert (body[span.start:span.end] if span else None) == expected


@pytest.mark.parametrize(('mode', 'body', 'matches'), [
    ('any', 'as elsewhere', False), ('any', 'of elsewhere', False),
    ('any', 'unrelated anchor', True), ('any', 'AS_OF', True),
    ('all', 'AS_OF elsewhere anchor', True), ('all', 'as of anchor', False),
    ('phrase', 'as of anchor, then as_of elsewhere', False),
    ('phrase', 'AS_OF anchor', True), ('phrase', 'anchor AS_OF', False),
    ('phrase', 'as of anchor then AS_OF anchor', True),
])
def test_identifiers_are_units_and_phrases_confirm_the_same_occurrence(mode, body, matches):
    query = compile_query('as_of anchor', mode=mode, limits=QueryLimits(200))
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    assert (span is not None) is matches
    if mode == 'phrase' and matches:
        assert body[span.start:span.end] == 'AS_OF anchor'


def test_compilation_preserves_native_tokens_and_refuses_truncation():
    query = compile_query('fooBar as_of café CAFE', mode='all', limits=QueryLimits(200))
    assert [part.words for part in query.parts] == [('foobar',), ('as', 'of'), ('cafe',), ('cafe',)]
    assert identifier_terms('fooBar as_of ./src/a.py as_of') == ('as_of', './src/a.py')
    for value in (None, '', '!!!', 'a' * 201, ' '.join(f'w{i}' for i in range(33))):
        with pytest.raises(QueryError):
            compile_query(value, mode='all', limits=QueryLimits(200))
    with pytest.raises(QueryError):
        compile_query('anchor', mode='ALL', limits=QueryLimits(200))
    assert len(compile_query(' '.join(['a'] * 40), mode='all', limits=QueryLimits(200)).parts) == 40


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
@pytest.mark.parametrize(('query', 'body'), [
    ('retry budget', 'The retry budget is three'),
    ('retry budget', 'budget — then retry'),
    ('résumé naive', 'a NAÏVE résumé… reviewed'),
    ('retry budget', 'retry only'),
    ('retry budget', ''),
    ('as_of anchor', 'AS_OF anchor'),
])
def test_matching_without_a_span_agrees_with_the_span_search(mode, query, body):
    compiled = compile_query(query, mode=mode, limits=QueryLimits(200))
    with TextMatcher() as matcher:
        assert matcher.matches(compiled, body) is (matcher.first_span(compiled, body) is not None)


@pytest.mark.parametrize(('mode', 'expected'), [('any', 'RÉSUMÉ'), ('all', 'RÉSUMÉ'), ('phrase', 'résumé naïve')])
def test_word_spans_count_characters_after_multibyte_text(mode, expected):
    body = '😀 — RÉSUMÉ then naïve; résumé naïve ✓'
    query = compile_query('resume naive', mode=mode, limits=QueryLimits(200))
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    assert body[span.start:span.end] == expected


def test_identifiers_keep_every_character_their_native_tokens_join():
    brain = '\U0001f9e0'
    with TextMatcher() as matcher:
        # The premise: the native tokenizer joins this symbol to the letters beside it.
        assert [word for word, _ in matcher.tokens(f'as_of{brain}')] == ['as', f'of{brain}']
        assert identifier_terms(f'see as_of{brain} now') == (f'as_of{brain}',)
        for mode in ('all', 'any', 'phrase'):
            joined = compile_query(f'as_of{brain}', mode=mode, limits=QueryLimits(200))
            assert [(part.text, part.identifier) for part in joined.parts] == [(f'as_of{brain}', True)]
            assert matcher.first_span(joined, 'x as_of y') is None
            body = f'x AS_OF{brain} y'
            span = matcher.first_span(joined, body)
            assert span is not None and body[span.start:span.end] == f'AS_OF{brain}'
        # A body's identifier widens the same way, so the shorter literal is not inside it.
        plain = compile_query('as_of', mode='all', limits=QueryLimits(200))
        assert matcher.first_span(plain, f'x as_of{brain} y') is None
        # Runs the tokenizer joins merge; sentence punctuation still ends one.
        assert matcher.runs(f'as_of{brain}x_y') == [(0, 9)]
        assert matcher.runs('a.b. c') == [(0, 3), (5, 6)]


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
@pytest.mark.parametrize('connector', ['_', '.', '/', '-'])
def test_a_symbol_the_index_reads_as_its_own_word_stays_inside_the_identifier(connector, mode):
    brain = '\U0001f9e0'
    # Each identifier, and bodies holding its words without the whole identifier.
    cases = {
        f'foo{connector}{brain}': [f'foo{connector} {brain}', f'foo {connector}{brain}',
                                    f'foo{connector} elsewhere {brain}', brain],
        f'{brain}{connector}foo': [f'{brain}{connector} foo', f'{brain} {connector}foo', brain],
        f'{connector}{brain}': [f'{connector} {brain}', brain],
    }
    with TextMatcher() as matcher:
        # The premise: the native tokenizer reads this symbol alone as a word.
        assert [word for word, _ in matcher.tokens(f'a {brain} b')] == ['a', brain, 'b']
        for term, apart in cases.items():
            assert identifier_terms(f'see {term} now') == (term,)
            query = compile_query(term, mode=mode, limits=QueryLimits(200))
            assert [(part.text, part.identifier) for part in query.parts] == [(term, True)]
            body = f'x {term.upper()} y'
            span = matcher.first_span(query, body)
            assert span is not None and body[span.start:span.end] == term.upper()
            for text in apart:
                assert matcher.first_span(query, f'x {text} y') is None, text


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_many_identifiers_after_multibyte_text_are_confirmed_in_linear_time(mode):
    body = '😀 ' + 'as_of ' * 30_000 + 'é AS_OF anchor'
    query = compile_query('as_of anchor' if mode == 'phrase' else 'as_of', mode=mode, limits=QueryLimits(200))
    started = time.perf_counter()
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    assert body[span.start:span.end] == ('AS_OF anchor' if mode == 'phrase' else 'as_of')
    assert time.perf_counter() - started < 2


def test_a_phrase_late_in_a_long_body_is_found_without_rescanning_occurrences():
    body = 'retry then limit. ' * 12_000 + 'the retry limit'
    query = compile_query('retry limit', mode='phrase', limits=QueryLimits(200))
    started = time.perf_counter()
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    assert (span.start, span.end) == (len(body) - len('retry limit'), len(body))
    assert time.perf_counter() - started < 2


def test_token_spans_count_characters_after_multibyte_text():
    body = 'naïve — 😀 AS_OF résumé, x'
    with TextMatcher() as matcher:
        assert [body[span.start:span.end] for _, span in matcher.tokens(body)] == [
            'naïve', 'AS', 'OF', 'résumé', 'x']
