"""Empty intersections stop posting reads even within a shared bitmap block."""
import pytest

from daecore.retrieval import lexical


def test_an_empty_conjunction_does_not_read_remaining_postings(monkeypatch):
    calls = []

    class Reader:
        def matching(self, terms, block_rows):
            calls.extend(terms)
            assert len(calls) <= 2, 'an empty intersection must stop subsequent posting reads'
            return [(0, b'\x01' if terms == ['alpha'] else b'\x02')]

    monkeypatch.setattr(lexical, '_terms', lambda *_args, **_kwargs: [['alpha', 'beta', 'gamma']])
    monkeypatch.setattr(lexical, '_reader', lambda *_args: (Reader(), 0, 0))
    assert lexical.matching_every(lambda: None, 'alpha beta gamma') == []
    assert calls == ['alpha', 'beta']


@pytest.mark.parametrize('conjunction', [False, True])
def test_keyword_limits_are_enforced_before_reading_postings(native_text_searcher, monkeypatch, conjunction):
    query = ' '.join(f'word{index}' for index in range(lexical.MAX_TERMS + 1))
    monkeypatch.setattr(lexical, '_reader', lambda *_args: pytest.fail('oversized query reached postings'))
    with pytest.raises(ValueError, match='at most 32'):
        if conjunction:
            lexical.matching_every(lambda: native_text_searcher.conn, query)
        else:
            lexical.matching(lambda: native_text_searcher.conn, [query])
