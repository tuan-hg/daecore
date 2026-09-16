"""Performance state yields to lane degradation, pressure and concurrent loads."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event

import pytest

from daecore.retrieval import dense
from daecore.retrieval.searcher import _DenseCacheOwner
from tests.retrieval.test_dense_codes import _put


@pytest.mark.parametrize('kind', ['lexical-reader', 'rows'])
def test_a_load_crossing_a_shrink_cannot_restore_the_old_allocation(kind):
    cache, owner = dense._ByteCache(100), _DenseCacheOwner()
    key = (owner, kind, 0, 1)
    entered, release = Event(), Event()

    def load():
        bound = cache.capacity
        entered.set()
        assert release.wait(5)
        return bound

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(cache.get, key, load, lambda _: 1)
        try:
            assert entered.wait(5)
            cache.resize(50)
            if kind == 'lexical-reader':
                cache.drop_kind(kind)
        finally:
            release.set()
        assert pending.result(timeout=5) == 100, 'an in-flight caller may finish its own load'
    assert key not in cache._entries, 'the obsolete allocation must not be retained'
    assert cache.get(key, lambda: cache.capacity, lambda _: 1) == 50




def test_a_waiter_retry_cannot_republish_after_its_kind_is_dropped(monkeypatch):
    from concurrent.futures import Future

    entered, waiting, fail, retrying, finish = (Event() for _ in range(5))

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    monkeypatch.setattr(dense, 'Future', ObservedFuture)
    cache, owner = dense._ByteCache(100), _DenseCacheOwner()
    key = (owner, 'lexical-reader', 0, 1)

    def failed():
        entered.set()
        assert fail.wait(5)
        raise OSError('first snapshot failed')

    def retry():
        retrying.set()
        assert finish.wait(5)
        return 'retry allocation'

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.get, key, failed, len)
        assert entered.wait(5)
        second = pool.submit(cache.get, key, retry, len)
        try:
            assert waiting.wait(5)
            fail.set()
            assert retrying.wait(5)
            cache.drop_kind('lexical-reader')
        finally:
            fail.set()
            finish.set()
        with pytest.raises(OSError, match='first snapshot failed'):
            first.result(timeout=5)
        assert second.result(timeout=5) == 'retry allocation'
    assert key not in cache._entries


def test_hydration_uses_the_digest_covering_index(native_text_searcher):
    searcher = native_text_searcher
    atom = _put(searcher, 'covered.md', 'covering identity read')
    statements = []
    searcher.conn.set_trace_callback(statements.append)
    try:
        rows = searcher._fetch_rows([atom])
    finally:
        searcher.conn.set_trace_callback(None)
    assert rows[0]['content'] == 'covering identity read'
    query = next(sql for sql in statements if sql.startswith('SELECT atom_id,'))
    plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + query)]
    assert any('COVERING INDEX search_atom_hash_lookup' in step for step in plan), plan
    assert rows[0]['text_sha256'] == sha256(rows[0]['content'].encode()).hexdigest()


@pytest.mark.parametrize('logical,expected', [(4, 1), (16, 4)])
def test_thread_probe_failure_uses_a_conservative_logical_estimate(monkeypatch, logical, expected):
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '0')
    # The process owns one topology reading. Exercise its public entry in a
    # fresh interpreter instead of resetting the private cache from a test.
    script = (
        'import os, psutil\n'
        'from daecore.retrieval import dense\n'
        'def unavailable(**kwargs):\n'
        '    raise OSError("topology unavailable")\n'
        'psutil.cpu_count = unavailable\n'
        f'os.cpu_count = lambda: {logical}\n'
        'print(dense.sweep_threads())\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) == expected
