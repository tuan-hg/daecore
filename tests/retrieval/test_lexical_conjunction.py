"""Candidate posting work is bounded through the native reader's public seam."""
import pytest

from daecore.retrieval import lexical
from daecore.retrieval.text_match import QueryError, QueryLimits, compile_query
from daecore.storage.index import lexical as storage
from tests.retrieval.test_unique_text_ranking import _put


def test_an_empty_conjunction_does_not_read_remaining_postings(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'one.md', 'alpha gamma')
    _put(searcher, 'two.md', 'beta gamma')
    query = compile_query('gamma beta alpha', mode='all', limits=QueryLimits(200))
    native = storage.native_module()
    calls = []

    class Reader:
        def __init__(self, *args):
            self.reader = native.Reader(*args)

        def matching(self, terms, block_rows):
            calls.extend(terms)
            return self.reader.matching(terms, block_rows)

    class Native:
        def __getattr__(self, name):
            return Reader if name == 'Reader' else getattr(native, name)

    monkeypatch.setattr(storage, 'native_module', Native)
    assert lexical.matching_query(lambda: searcher.conn, query) == []
    assert calls == ['alpha', 'beta']


def test_keyword_limits_are_enforced_before_reading_postings(monkeypatch):
    native = storage.native_module()

    class Native:
        def __getattr__(self, name):
            if name == 'Reader':
                pytest.fail('oversized query reached postings')
            return getattr(native, name)

    monkeypatch.setattr(storage, 'native_module', Native)
    with pytest.raises(QueryError, match='at most 32'):
        compile_query(' '.join(f'word{i}' for i in range(33)), mode='all', limits=QueryLimits(2000))
