"""Literal identifiers and native words share one confirmation contract."""
import pytest

from daecore.retrieval.text_match import (
    QueryError,
    QueryLimits,
    TextMatcher,
    compile_query,
    identifier_terms,
)


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
@pytest.mark.parametrize(('query', 'body', 'expected'), [
    ('as_of', 'prefix AS_OF suffix', 'AS_OF'),
    ('as_of', 'my_as_of as_of_date as of', None),
    ('foo.bar', 'foo bar', None),
    ('foo/bar', 'x foo/bar y', 'foo/bar'),
    ('foo-bar', 'x FOO-BAR y', 'FOO-BAR'),
    ('fooBar', 'foo bar foobars', None),
    ('fooBar', 'FOOBAR', 'FOOBAR'),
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
    assert identifier_terms('fooBar as_of ./src/a.py as_of') == ('fooBar', 'as_of', './src/a.py')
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


def test_token_spans_count_characters_after_multibyte_text():
    body = 'naïve — 😀 AS_OF résumé, x'
    with TextMatcher() as matcher:
        assert [body[span.start:span.end] for _, span in matcher.tokens(body)] == [
            'naïve', 'AS', 'OF', 'résumé', 'x']
