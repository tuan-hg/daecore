"""Native dense arithmetic, invalidation and bounded concurrent block reuse."""
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from daecore import storage
from daecore.retrieval import dense
from daecore.retrieval.searcher import _DenseCacheOwner
from daecore.storage.search_atoms import DENSE_BLOCK_ROWS, replace_chunk_vector
from tests.retrieval.test_unique_text_ranking import _put


def test_three_forms_match_reference_cosine_order_with_cutoff_ties(native_text_searcher):
    searcher = native_text_searcher
    rng = np.random.default_rng(1729)
    for i in range(70):
        vector = rng.normal(size=3).astype(np.float32) if i < 60 else np.array([1., 0., 0.], dtype=np.float32)
        _put(searcher, f'{i}.md', f'dense passage {i}', vector=vector)
    queries = np.array([[1., 0., 0.], [.3, -.7, .1], [-.6, .5, .8]], dtype=np.float32)
    references = []
    with searcher.read_snapshot():
        rows = searcher.conn.execute(
            'SELECT v.rowid, v.embedding, a.text_sha256 '
            'FROM vec_chunks v JOIN search_atoms a ON a.atom_id=v.rowid'
        ).fetchall()
        for vector in queries:
            expected = []
            for atom_id, payload, text_hash in rows:
                values = struct.unpack('<3f', payload)
                score = math.fsum(float(a) * b for a, b in zip(vector, values, strict=True))
                score /= math.hypot(*map(float, vector)) * math.hypot(*values)
                expected.append((atom_id, max(-1., min(1., score)), text_hash))
            expected.sort(key=lambda row: (-row[1], row[2]))
            references.append([(row[0], row[1]) for row in expected[:7]])
        actual = searcher._dense_retrieve_many(queries, 7)
    for expected, result in zip(references, actual, strict=True):
        assert [row[0] for row in result] == [row[0] for row in expected]
        assert [row[1] for row in result] == pytest.approx([row[1] for row in expected], abs=1e-6)
        assert all(-1. <= score <= 1. for _, score in result)


@pytest.mark.parametrize('invalid', [[0., 0., 0.], [float('inf'), 1., 0.], [float('nan'), 1., 0.]])
def test_invalid_query_cannot_become_a_perfect_or_zero_similarity_hit(native_text_searcher, invalid):
    _put(native_text_searcher, 'a.md', 'finite vector')
    assert native_text_searcher._dense_retrieve(invalid, 1) == []


def test_query_page_cache_and_full_vector_replacement_are_owned_by_the_reader(native_text_searcher):
    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'original vector')
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    with searcher.read_snapshot():
        assert searcher.conn.execute('PRAGMA query_only').fetchone()[0] == 1
        assert searcher.conn.execute('PRAGMA cache_size').fetchone()[0] == -32768
    storage.recreate_vec_chunks(searcher.conn, embed_dim=3)
    storage.insert_vector_batch(searcher.conn, [(rowid, storage.pack_float32([-1., 0., 0.]))])
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == -1.


def test_failed_block_load_is_not_cached_and_does_not_strand_waiters():
    cache = dense._BlockCache()
    key = (_DenseCacheOwner(), 0, 0, 1)

    def fail():
        raise OSError('encrypted block unavailable')

    with pytest.raises(OSError, match='encrypted block unavailable'):
        cache.get(key, fail)
    assert cache.bytes == 0
    block = _block()
    assert cache.get(key, lambda: block) is block


def test_only_changed_blocks_reload_and_rolled_back_writes_never_enter_the_cache(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'first text')
    searcher.conn.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (DENSE_BLOCK_ROWS, 'search_atoms'))
    second = _put(searcher, 'b.md', 'second text', vector=(0., 1., 0.))
    loads = []
    original = dense._load_block

    def load(conn, block_id):
        loads.append(block_id)
        return original(conn, block_id)

    monkeypatch.setattr(dense, '_load_block', load)
    query = [1., 0., 0.]
    initial = searcher._dense_retrieve(query, 2)
    assert searcher._dense_retrieve(query, 2) == initial
    assert loads == [0, 1]
    replace_chunk_vector(searcher.conn, first, storage.pack_float32([0., 0., 1.]))
    # A caller's writer transaction cannot poison the independent query cache.
    assert searcher._dense_retrieve(query, 2) == initial
    searcher.conn.rollback()
    replace_chunk_vector(searcher.conn, first, storage.pack_float32([-1., 0., 0.]))
    searcher.conn.commit()
    repaired = searcher._dense_retrieve(query, 2)
    assert sorted(score for _, score in repaired) == [-1., 0.]
    assert loads == [0, 1, 0]
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (second,))
    searcher.conn.commit()
    assert [score for _, score in searcher._dense_retrieve(query, 2)] == [-1.]


def _block():
    return dense._Block(np.array([1]), np.array([b'a'], dtype='S32'), np.array([[1.]], dtype=np.float32), np.array([1.]))


def test_cache_byte_bound_and_owner_retirement():
    block = _block()
    cache = dense._BlockCache(capacity=2 * block.nbytes)
    owner = _DenseCacheOwner()
    loaded = []

    def load():
        loaded.append(1)
        return block

    for number in range(3):
        cache.get((owner, number, 0, 1), load)
        assert cache.bytes <= cache.capacity
    cache.get((owner, 2, 0, 1), load)
    assert len(loaded) == 3
    cache.get((owner, 0, 0, 1), load)
    assert len(loaded) == 4
    owner.retired = True
    cache.discard(owner)
    assert cache.bytes == 0
    cache.get((owner, 0, 0, 1), load)
    assert cache.bytes == 0


def test_a_new_hot_working_set_can_replace_old_resident_blocks():
    block = _block()
    cache = dense._BlockCache(capacity=2 * block.nbytes)
    owner = _DenseCacheOwner()
    loads = []
    for batch in ((0, 1), (2, 3), (2, 3), (2, 3)):
        for block_id in batch:
            def load(block_id=block_id):
                loads.append(block_id)
                return block
            cache.get((owner, block_id, 0, 1), load)
    assert loads == [0, 1, 2, 3]
    assert cache.bytes <= cache.capacity


def test_direct_vector_writes_invalidate_cached_blocks_transactionally(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'direct.md', 'direct vector write')
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    searcher.conn.execute('UPDATE vec_chunks SET embedding=?', (storage.pack_float32([-1., 0., 0.]),))
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    searcher.conn.rollback()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    searcher.conn.execute('UPDATE vec_chunks SET embedding=?', (storage.pack_float32([-1., 0., 0.]),))
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == -1.


def test_block_revisions_are_read_in_one_statement(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'first.md', 'first revision block')
    searcher.conn.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (DENSE_BLOCK_ROWS, 'search_atoms'))
    _put(searcher, 'second.md', 'second revision block')
    statements = []
    with searcher.read_snapshot():
        searcher.conn.set_trace_callback(statements.append)
        try:
            searcher._dense_retrieve_many([[1., 0., 0.]], 2)
        finally:
            searcher.conn.set_trace_callback(None)
    revision_reads = [sql for sql in statements if sql.startswith('SELECT scope, revision FROM search_scope_revisions')]
    assert len(revision_reads) == 1


def test_concurrent_cold_readers_share_one_block_load():
    cache = dense._BlockCache()
    owner = _DenseCacheOwner()
    start = Barrier(4)
    entered, finish = Event(), Event()
    loads = []

    def load():
        loads.append(1)
        entered.set()
        assert finish.wait(3)
        return _block()

    def read():
        start.wait(timeout=3)
        return cache.get((owner, 0, 0, 1), load)

    with ThreadPoolExecutor(3) as executor:
        futures = [executor.submit(read) for _ in range(3)]
        start.wait(timeout=3)
        assert entered.wait(3)
        finish.set()
        blocks = [future.result(timeout=3) for future in futures]
    assert len(loads) == 1
    assert all(block is blocks[0] for block in blocks)


def test_old_inflight_load_cannot_displace_a_newer_block_or_repopulate_a_closed_owner():
    for close_owner in (False, True):
        cache = dense._BlockCache()
        owner = _DenseCacheOwner()
        entered, finish = Event(), Event()
        old, new = _block(), _block()

        def load_old(entered=entered, finish=finish, old=old):
            entered.set()
            assert finish.wait(3)
            return old

        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(cache.get, (owner, 0, 0, 1), load_old)
            assert entered.wait(3)
            cache.get((owner, 0, 0, 2), lambda new=new: new)
            if close_owner:
                owner.retired = True
                cache.discard(owner)
            finish.set()
            assert future.result(timeout=3) is old
        if close_owner:
            assert cache.bytes == 0
        else:
            assert cache.get((owner, 0, 0, 2), lambda: pytest.fail('newer block was discarded')) is new
