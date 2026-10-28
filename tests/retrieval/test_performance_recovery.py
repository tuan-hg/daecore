"""Performance state yields to lane degradation, pressure and concurrent loads."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Event

import pytest

from daecore.retrieval import dense
from daecore.retrieval.searcher import _DenseCacheOwner
from daecore.storage.index.profiles import _OK_REPORT
from tests.retrieval.test_dense_codes import _put


@pytest.mark.parametrize('unusable', ['keyword', 'dense'])
def test_preload_warms_each_usable_lane_independently(native_text_searcher, monkeypatch, unusable):
    searcher = native_text_searcher
    monkeypatch.setattr(dense, 'DENSE_CACHE', dense.ByteCache(8 << 20))
    _put(searcher, 'evidence.md', 'independent lane evidence')
    if unusable == 'keyword':
        searcher.conn.execute('UPDATE lexical_state SET documents=documents+1')
        searcher.conn.commit()
        searcher._drift = replace(_OK_REPORT, bm25_usable=False)
    else:
        searcher._drift = replace(_OK_REPORT, dense_usable=False)
    report = searcher.preload_search_state()
    kinds = {key[1] for key in dense.DENSE_CACHE._entries}
    if unusable == 'keyword':
        assert report['code_blocks'] == report['row_blocks'] == 1
        assert 'lexical-reader' not in kinds
    else:
        assert report is None
        assert kinds == {'lexical-reader'}


@pytest.mark.parametrize('kind', ['lexical-reader', 'rows'])
def test_a_load_crossing_a_shrink_cannot_restore_the_old_allocation(kind):
    cache, owner = dense.ByteCache(100), _DenseCacheOwner()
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


def test_preload_yields_when_pressure_arrives_between_batches(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    cache = dense.ByteCache(8 << 20)
    monkeypatch.setattr(dense, 'DENSE_CACHE', cache)
    _put(searcher, 'warm.md', 'yield to pressure')
    with searcher.read_snapshot():
        expected = searcher._dense_retrieve([1., 0., 0.], 1)
    cache.discard(searcher._dense_cache_owner)

    from contextlib import contextmanager

    @contextmanager
    def snapshot():
        with searcher.read_snapshot():
            yield searcher.conn

    report = dense.preload(snapshot, searcher._dense_cache_owner, 3,
                           on_batch=lambda: cache.resize(1024))
    assert report['stopped'] and report['row_blocks'] == 0
    assert not any(key[1] == 'rows' for key in cache._entries)
    with searcher.read_snapshot():
        assert searcher._dense_retrieve([1., 0., 0.], 1) == expected


def test_a_waiter_retry_cannot_republish_after_its_kind_is_dropped(monkeypatch):
    from concurrent.futures import Future

    entered, waiting, fail, retrying, finish = (Event() for _ in range(5))

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    monkeypatch.setattr(dense, 'Future', ObservedFuture)
    cache, owner = dense.ByteCache(100), _DenseCacheOwner()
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
        rows = searcher.result_rows.fetch([atom])
    finally:
        searcher.conn.set_trace_callback(None)
    assert rows[0]['content'] == 'covering identity read'
    query = next(sql for sql in statements if sql.startswith('SELECT atom_id,'))
    plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + query)]
    assert any('COVERING INDEX search_atom_hash_lookup' in step for step in plan), plan
    assert rows[0]['text_sha256'] == sha256(rows[0]['content'].encode()).hexdigest()


@pytest.mark.parametrize('size', [1, 10, 32, 50, 65])
def test_canonical_provenance_is_hydrated_in_bounded_batches(native_text_searcher, size):
    searcher = native_text_searcher
    atoms = [_put(searcher, f'{i}.md', f'anchor passage {i}') for i in range(size)]
    # Repeated text adds references without adding candidates or rank.
    for i in range(12):
        _put(searcher, f'copy-{i}.md', 'anchor passage 0')
    ranked = atoms[::-1]
    statements = []
    with searcher.read_snapshot():
        searcher.conn.set_trace_callback(statements.append)
        try:
            rows = searcher.result_rows.fetch(ranked)
        finally:
            searcher.conn.set_trace_callback(None)
    assert [row['rowid'] for row in rows] == ranked
    assert [row['content'] for row in rows] == [f'anchor passage {i}' for i in reversed(range(size))]
    assert [row['text_sha256'] for row in rows] == [sha256(row['content'].encode()).hexdigest() for row in rows]
    assert rows[-1]['provenance_count'] == 13
    assert len(rows[-1]['provenance']) == 8
    assert all(row['provenance_count'] == len(row['provenance']) == 1 for row in rows[:-1])
    metadata_reads = [sql for sql in statements if sql.startswith('SELECT c.rowid AS chunk_rowid, c.*')]
    assert len(metadata_reads) == (size + 63) // 64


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
