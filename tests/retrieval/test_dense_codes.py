"""Sign-code discovery, accurate rescoring, invalidation and bounded caches."""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from daecore.retrieval import (
    allowed_passages,
    capacity,
    dense,
    index_vectors,
    search_cache,
    search_preload,
)
from daecore.retrieval.searcher import _DenseCacheOwner
from daecore.retrieval.selection import ChunkSelection
from daecore.storage import native
from daecore.storage.index import chunk_projection, errors, metadata, vector_encoding
from daecore.storage.index.search_atoms import (
    replace_chunk_vector,
    search_integrity_faults,
)
from tests.retrieval.test_unique_text_ranking import _put


def _reference(searcher, queries, limit):
    """Exact cosine order over every stored vector, ties on the text hash."""
    references = []
    rows = searcher.conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256 FROM vec_chunks v JOIN search_atoms a ON a.atom_id=v.rowid'
    ).fetchall()
    vectors = searcher.conn.payloads.read(row[1] for row in rows)
    rows = [(row[0], vector, row[2]) for row, vector in zip(rows, vectors, strict=True)]
    for vector in queries:
        expected = []
        for atom_id, payload, text_hash in rows:
            values = vector_encoding.unpack_embedding(payload)
            score = math.fsum(float(a) * b for a, b in zip(vector, values, strict=True))
            score /= math.hypot(*map(float, vector)) * math.hypot(*values)
            expected.append((atom_id, max(-1., min(1., score)), text_hash))
        expected.sort(key=lambda row: (-row[1], row[2]))
        references.append([(row[0], row[1]) for row in expected[:limit]])
    return references


def test_three_forms_match_reference_cosine_order_with_cutoff_ties(native_text_searcher):
    searcher = native_text_searcher
    rng = np.random.default_rng(1729)
    for i in range(70):
        vector = rng.normal(size=3).astype(np.float32) if i < 60 else np.array([1., 0., 0.], dtype=np.float32)
        _put(searcher, f'{i}.md', f'dense passage {i}', vector=vector)
    queries = np.array([[1., 0., 0.], [.3, -.7, .1], [-.6, .5, .8]], dtype=np.float32)
    with searcher.read_snapshot():
        references = _reference(searcher, queries, 7)
        actual = searcher._dense_retrieve_many(queries, 7)
    for expected, result in zip(references, actual, strict=True):
        assert [row[0] for row in result] == [row[0] for row in expected]
        assert [row[1] for row in result] == pytest.approx([row[1] for row in expected], abs=1e-6)
        assert all(-1. <= score <= 1. for _, score in result)


def test_coarse_head_prunes_before_the_exact_rescore(native_text_searcher, monkeypatch):
    """A head that covers every atom at or inside the exact top-k's Hamming
    radius reproduces the exact result; a head below k returns only the head."""
    from daecore.storage.index.vector_encoding import sign_codes

    searcher = native_text_searcher
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(96, 3)).astype(np.float32)
    for i, vector in enumerate(vectors):
        _put(searcher, f'{i}.md', f'dense passage {i}', vector=vector)
    query = np.array([1., 1., -1.], dtype=np.float32)
    with searcher.read_snapshot():
        expected = _reference(searcher, [query], 10)[0]
        stored = searcher.conn.execute('SELECT rowid, embedding_ref FROM vec_chunks').fetchall()
        vectors = searcher.conn.payloads.read(row[1] for row in stored)
        rows = {int(row[0]): vector_encoding.unpack_embedding(vector) for row, vector in zip(stored, vectors, strict=True)}
    distances = {atom: int(np.bitwise_count(sign_codes(vector, 3).view('<u8') ^ sign_codes(query, 3).view('<u8')).sum())
                 for atom, vector in rows.items()}
    radius = max(distances[atom] for atom, _ in expected)
    head = sum(distance <= radius for distance in distances.values())
    assert 10 <= head < len(rows)
    monkeypatch.setattr(dense, 'coarse_head', lambda population: head)
    actual = searcher._dense_retrieve(query, 10)
    assert [row[0] for row in actual] == [row[0] for row in expected]
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    assert len(searcher._dense_retrieve(query, 10)) == 4


def test_coarse_head_ladder_grows_sublinearly_and_is_capped():
    assert dense.coarse_head(0) == dense.coarse_head(249_999) == 3200
    assert dense.coarse_head(250_000) == dense.coarse_head(2_499_999) == 6400
    assert dense.coarse_head(2_500_000) == 12800
    assert dense.coarse_head(25_000_000) == dense.HEAD_MAX == 16384


@pytest.mark.parametrize('native_text_searcher', [768], indirect=True)
def test_production_head_retains_close_matches_across_all_768_dimensions(native_text_searcher):
    """A fixed production head must beat noisy and blended distractors.

    This regression exercises real pruning and all twelve code words. It is
    deliberately a controlled margin case, not the real-corpus scale gate.
    """
    searcher = native_text_searcher
    dimensions, population, neighbors = 768, 4096, 50
    rng = np.random.default_rng(8301)
    queries = rng.normal(size=(3, dimensions)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    vectors = rng.normal(size=(population, dimensions)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for form, query in enumerate(queries):
        start = form * neighbors
        noise = np.linspace(0.04, 0.3, neighbors, dtype=np.float32)[:, None]
        vectors[start:start + neighbors] = query + noise * vectors[start:start + neighbors]
        start = 200 + form * 200
        vectors[start:start + 200] = 0.6 * query + 0.8 * vectors[start:start + 200]
    for index, vector in enumerate(vectors):
        _put(searcher, f'{index}.md', f'controlled margin passage {index}', vector=vector, commit=False)
    searcher.conn.commit()
    assert dense.coarse_head(population) == 3200 < population
    stats = {}
    with searcher.read_snapshot():
        references = _reference(searcher, queries, neighbors)
        actual = dense.retrieve(searcher.conn, searcher._dense_cache_owner, queries, neighbors,
                               ChunkSelection.corpus(), stats=stats)
    assert stats['head'] == 3200
    for expected, found in zip(references, actual, strict=True):
        assert [atom for atom, _ in found] == [atom for atom, _ in expected]
        assert [score for _, score in found] == pytest.approx([score for _, score in expected], abs=1e-6)


def test_workspaces_share_one_bounded_coarse_cut_per_block(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for i in range(40):
        _put(searcher, f'{i}.md', f'shared block evidence {i}', workspace=f'ws-{i % 8}', commit=False)
    searcher.conn.commit()
    expected = [row[0] for row in searcher.conn.execute('SELECT atom_id FROM search_atoms ORDER BY text_sha256 LIMIT 5')]
    original = dense._nearest
    cuts = []

    def counted(conn, distances, ids, limit, **kwargs):
        cuts.append(len(ids))
        return original(conn, distances, ids, limit, **kwargs)

    monkeypatch.setattr(dense, 'HEAD_MAX', 8)
    monkeypatch.setattr(dense, 'coarse_head', lambda _population: 5)
    monkeypatch.setattr(dense, '_nearest', counted)
    result = searcher._dense_retrieve([1., 0., 0.], 5)
    assert [atom for atom, _ in result] == expected
    assert cuts == [40, 8], 'workspace count must not multiply encrypted cutoff reads'


@pytest.mark.parametrize('invalid', [[0., 0., 0.], [float('inf'), 1., 0.], [float('nan'), 1., 0.]])
def test_invalid_query_cannot_become_a_perfect_or_zero_similarity_hit(native_text_searcher, invalid):
    _put(native_text_searcher, 'a.md', 'finite vector')
    assert native_text_searcher._dense_retrieve(invalid, 1) == []


def test_a_replaced_vector_is_what_the_next_search_reads(native_text_searcher):
    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'original vector')
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    with searcher.read_snapshot():
        assert searcher.conn.execute('PRAGMA query_only').fetchone()[0] == 1
    replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([-1., 0., 0.]))
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == -1.
    assert search_integrity_faults(searcher.conn) == []


def test_writer_replacements_invalidate_transactionally(native_text_searcher):
    searcher = native_text_searcher
    rowid = _put(searcher, 'direct.md', 'replaced vector')
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([-1., 0., 0.]))
    # A caller's open writer transaction cannot poison the independent query cache.
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    searcher.conn.rollback()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([-1., 0., 0.]))
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == -1.


def test_raw_vector_update_leaves_the_text_uncoded_and_flagged(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'raw.md', 'raw update')
    searcher.conn.execute('UPDATE vec_chunks SET embedding_ref=?', (searcher.conn.payloads.stage(vector_encoding.pack_embedding([-1., 0., 0.])),))
    searcher.conn.commit()
    assert searcher.conn.execute('SELECT count(*) FROM vec_codes').fetchone()[0] == 0
    assert searcher.conn.execute('SELECT count(*) FROM search_scope_codes').fetchone()[0] == 0
    assert searcher._dense_retrieve([1., 0., 0.], 1) == []
    assert search_integrity_faults(searcher.conn) == ['vector without sign code']


@pytest.mark.parametrize('damage', ['missing_code', 'wrong_code', 'missing_partition'])
def test_equal_vector_repair_restores_codes_and_invalidates_cached_candidates(native_text_searcher, damage):
    searcher = native_text_searcher
    rowid = _put(searcher, 'repair.md', 'repairable projection')
    if damage == 'missing_code':
        searcher.conn.execute('DELETE FROM vec_codes')
    elif damage == 'wrong_code':
        searcher.conn.execute('UPDATE vec_codes SET code=?', (bytes(8),))
    else:
        searcher.conn.execute('DELETE FROM search_scope_codes')
    searcher.conn.commit()
    before = metadata.get_meta(searcher.conn, 'search_revision')
    vector = vector_encoding.pack_embedding([1., 0., 0.])
    assert replace_chunk_vector(searcher.conn, rowid, vector) is True
    searcher.conn.commit()
    assert int(metadata.get_meta(searcher.conn, 'search_revision')) > int(before)
    assert search_integrity_faults(searcher.conn) == []
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    unchanged = searcher.conn.total_changes
    assert replace_chunk_vector(searcher.conn, rowid, vector) is False
    assert searcher.conn.total_changes == unchanged


def test_only_changed_partitions_reload_and_rolled_back_writes_never_enter_the_cache(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'first text')
    searcher.conn.payloads.catalog._conn.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (native.BLOCK_ROWS, 'text_atoms'))
    searcher.conn.payloads.catalog._conn.commit()
    second = _put(searcher, 'b.md', 'second text', vector=(0., 1., 0.))
    loads = []
    original = index_vectors.load_code_block

    def load(conn, scope, block, width):
        loads.append((scope, block))
        return original(conn, scope, block, width)

    monkeypatch.setattr(index_vectors, 'load_code_block', load)
    query = [1., 0., 0.]
    initial = searcher._dense_retrieve(query, 2)
    assert searcher._dense_retrieve(query, 2) == initial
    assert loads == [('corpus:a', 0), ('corpus:a', 1)]
    replace_chunk_vector(searcher.conn, first, vector_encoding.pack_embedding([0., 0., 1.]))
    assert searcher._dense_retrieve(query, 2) == initial
    searcher.conn.rollback()
    replace_chunk_vector(searcher.conn, first, vector_encoding.pack_embedding([-1., 0., 0.]))
    searcher.conn.commit()
    repaired = searcher._dense_retrieve(query, 2)
    assert sorted(score for _, score in repaired) == [-1., 0.]
    assert loads == [('corpus:a', 0), ('corpus:a', 1), ('corpus:a', 0)]
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (second,))
    searcher.conn.commit()
    assert [score for _, score in searcher._dense_retrieve(query, 2)] == [-1.]


def test_scoped_queries_scan_only_their_partitions(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'workspace a text', workspace='a')
    _put(searcher, 'b.md', 'workspace b text', workspace='b', vector=(0.9, 0.1, 0.))
    _put(searcher, 'retired.md', 'retired text', workspace='a', retired=True, vector=(0.99, 0.01, 0.))
    loads = []
    original = index_vectors.load_code_block

    def load(conn, scope, block, width):
        loads.append(scope)
        return original(conn, scope, block, width)

    monkeypatch.setattr(index_vectors, 'load_code_block', load)
    only_a = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    with searcher.read_snapshot():
        rows = searcher._dense_retrieve([1., 0., 0.], 10, selection=only_a)
    assert loads == ['corpus:a']
    assert [searcher.conn.payloads.read([bytes.fromhex(searcher.conn.execute('SELECT text_sha256 FROM search_atoms WHERE atom_id=?', (atom,)).fetchone()[0])])[0].decode()
            for atom, _ in rows] == ['workspace a text']
    assert searcher.conn.execute("SELECT count(*) FROM search_scope_codes WHERE scope='corpus:a'").fetchone()[0] == 1
    searcher.conn.execute("UPDATE chunks SET invalid_at=NULL WHERE source_path='retired.md'")
    searcher.conn.commit()
    with searcher.read_snapshot():
        rows = searcher._dense_retrieve([1., 0., 0.], 10, selection=only_a)
    assert len(rows) == 2
    assert search_integrity_faults(searcher.conn) == []


def test_partition_directory_is_read_in_one_statement(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'first.md', 'first revision block')
    searcher.conn.payloads.catalog._conn.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (native.BLOCK_ROWS, 'text_atoms'))
    searcher.conn.payloads.catalog._conn.commit()
    _put(searcher, 'second.md', 'second revision block')
    statements = []
    with searcher.read_snapshot():
        searcher.conn.set_trace_callback(statements.append)
        try:
            searcher._dense_retrieve_many([[1., 0., 0.]], 2)
        finally:
            searcher.conn.set_trace_callback(None)
    revision_reads = [sql for sql in statements if 'FROM search_scope_revisions' in sql]
    assert len(revision_reads) == 2  # the partition directory, then the touched accurate blocks
    assert sum('FROM search_scope_codes' in sql for sql in statements) == 2


def test_empty_partition_retires_its_directory_and_cannot_reuse_cached_codes(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'first.md', 'first scoped code')
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    before = index_vectors.code_directory(searcher.conn)[1]['corpus:a'][0]
    searcher.conn.execute("UPDATE chunks SET invalid_at='2026-09-09'")
    searcher.conn.commit()
    assert index_vectors.code_directory(searcher.conn)[1] == {}
    searcher.conn.execute('UPDATE chunks SET invalid_at=NULL')
    searcher.conn.commit()
    after = index_vectors.code_directory(searcher.conn)[1]['corpus:a'][0]
    assert after > before
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    searcher.conn.execute('DELETE FROM chunks')
    searcher.conn.commit()
    assert index_vectors.code_directory(searcher.conn)[1] == {}


@pytest.mark.parametrize('scope', ['codes:broken', 'codes:memory:-1', 'codes:other:1'])
def test_malformed_partition_directory_has_rebuild_guidance(native_text_searcher, scope):
    native_text_searcher.conn.execute('INSERT INTO search_scope_revisions VALUES(?,1)', (scope,))
    with pytest.raises(errors.SchemaMismatchError, match='directory is malformed.*refresh'):
        index_vectors.code_directory(native_text_searcher.conn)


def _cache_value():
    # ByteCache accepts caller-sized values; code-block layout has its own loader test.
    return np.zeros(1, dtype=np.uint8)


def test_failed_block_load_is_not_cached_and_does_not_strand_waiters():
    cache = search_cache.ByteCache(1 << 20)
    key = (_DenseCacheOwner(), 'memory', 0, 0, 1)

    def fail():
        raise OSError('encrypted block unavailable')

    with pytest.raises(OSError, match='encrypted block unavailable'):
        cache.get(key, fail, lambda value: value.nbytes)
    assert cache.bytes == 0
    block = _cache_value()
    assert cache.get(key, lambda: block, lambda value: value.nbytes) is block


def test_cache_byte_bound_and_owner_retirement():
    block = _cache_value()
    cache = search_cache.ByteCache(2 * block.nbytes)
    owner = _DenseCacheOwner()
    loaded = []

    def load():
        loaded.append(1)
        return block

    for number in range(3):
        cache.get((owner, 'memory', number, 0, 1), load, lambda value: value.nbytes)
        assert cache.bytes <= cache.capacity
    cache.get((owner, 'memory', 2, 0, 1), load, lambda value: value.nbytes)
    assert len(loaded) == 3
    cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)
    assert len(loaded) == 4
    owner.retired = True
    cache.discard(owner)
    assert cache.bytes == 0
    cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)
    assert cache.bytes == 0


def test_a_new_hot_working_set_can_replace_old_resident_blocks():
    block = _cache_value()
    cache = search_cache.ByteCache(2 * block.nbytes)
    owner = _DenseCacheOwner()
    loads = []
    for batch in ((0, 1), (2, 3), (2, 3), (2, 3)):
        for block_id in batch:
            def load(block_id=block_id):
                loads.append(block_id)
                return block
            cache.get((owner, 'memory', block_id, 0, 1), load, lambda value: value.nbytes)
    assert loads == [0, 1, 2, 3]
    assert cache.bytes <= cache.capacity


def test_concurrent_cold_readers_share_one_block_load():
    cache = search_cache.ByteCache(1 << 20)
    owner = _DenseCacheOwner()
    start = Barrier(4)
    entered, finish = Event(), Event()
    loads = []

    def load():
        loads.append(1)
        entered.set()
        assert finish.wait(3)
        return _cache_value()

    def read():
        start.wait(timeout=3)
        return cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)

    with ThreadPoolExecutor(3) as executor:
        futures = [executor.submit(read) for _ in range(3)]
        start.wait(timeout=3)
        assert entered.wait(3)
        finish.set()
        blocks = [future.result(timeout=3) for future in futures]
    assert len(loads) == 1
    assert all(block is blocks[0] for block in blocks)


@pytest.mark.parametrize('failure', ['reader', 'sizing'])
def test_a_waiter_retries_its_own_reader_after_a_shared_load_fails(monkeypatch, failure):
    from concurrent.futures import Future

    entered, waiting, release = Event(), Event(), Event()

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    monkeypatch.setattr(search_cache, 'Future', ObservedFuture)
    cache, owner = search_cache.ByteCache(1 << 20), _DenseCacheOwner()
    key = (owner, 'memory', 0, 0, 1)

    def failing_reader():
        entered.set()
        assert release.wait(3)
        if failure == 'reader':
            raise OSError('only this reader failed')
        return _cache_value()

    def failing_size(_):
        raise ValueError('sizing failed')

    healthy = _cache_value()
    with ThreadPoolExecutor(2) as pool:
        leader = pool.submit(cache.get, key, failing_reader, failing_size)
        assert entered.wait(3)
        waiter = pool.submit(cache.get, key, lambda: healthy, lambda value: value.nbytes)
        assert waiting.wait(3)
        release.set()
        with pytest.raises((OSError, ValueError)):
            leader.result(timeout=3)
        assert waiter.result(timeout=3) is healthy
    assert cache.get(key, lambda: pytest.fail('healthy load was not cached'), lambda value: value.nbytes) is healthy


def test_capacity_history_belongs_to_its_reader_owner(monkeypatch):
    left, right = _DenseCacheOwner(), _DenseCacheOwner()
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    capacity.observe_working_set(left, 20, 1)
    capacity.observe_working_set(right, 4, 1)
    assert capacity.capacity_snapshot(left)['blocked'] is True
    assert capacity.capacity_snapshot(left)['budget_misses'] == 1
    assert capacity.capacity_snapshot(right)['blocked'] is False
    assert capacity.capacity_snapshot(right)['budget_misses'] == 0
    assert capacity.capacity_snapshot(right)['peak_working_set_bytes'] == 4


def test_old_inflight_load_cannot_displace_a_newer_block_or_repopulate_a_closed_owner():
    for close_owner in (False, True):
        cache = search_cache.ByteCache(1 << 20)
        owner = _DenseCacheOwner()
        entered, finish = Event(), Event()
        old, new = _cache_value(), _cache_value()

        def load_old(entered=entered, finish=finish, old=old):
            entered.set()
            assert finish.wait(3)
            return old

        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(cache.get, (owner, 'memory', 0, 0, 1), load_old, lambda value: value.nbytes)
            assert entered.wait(3)
            cache.get((owner, 'memory', 0, 0, 2), lambda new=new: new, lambda value: value.nbytes)
            if close_owner:
                owner.retired = True
                cache.discard(owner)
            finish.set()
            assert future.result(timeout=3) is old
        if close_owner:
            assert cache.bytes == 0
        else:
            assert cache.get((owner, 'memory', 0, 0, 2), lambda: pytest.fail('newer block was discarded'),
                             lambda value: value.nbytes) is new
            assert cache.bytes == new.nbytes


def test_replaced_revision_retires_its_predecessor_at_once():
    cache = search_cache.ByteCache(1 << 20)
    owner = _DenseCacheOwner()
    cache.get((owner, 'memory', 0, 0, 1), _cache_value, lambda value: value.nbytes)
    cache.get((owner, 'memory', 0, 0, 2), _cache_value, lambda value: value.nbytes)
    assert cache.snapshot()['entries'] == 1
    assert cache.bytes == _cache_value().nbytes


def test_working_set_beyond_the_code_budget_is_reported_as_blocked(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is False
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is True
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['working_set_bytes'] > 8


def test_a_full_replacement_resets_the_capacity_latch(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is True
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', search_cache.DENSE_CACHE_BYTES)
    searcher.conn.execute("INSERT INTO search_scope_revisions VALUES('codes', 1)")
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    snapshot = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert snapshot['blocked'] is False and snapshot['budget_misses'] == 0
    assert native.BLOCK_ROWS <= snapshot['working_set_bytes'] <= native.BLOCK_ROWS + 8 * 1024


def _put_from_source(searcher, path, text, *, source, vector):
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = project_chunks([make_chunk(
        text, source=source, source_path=path, section_path=path, workspace_id='a',
    )], source_name=source)[0]
    rowid = chunk_projection.insert_chunk(searcher.conn, chunk=chunk, embedding=vector, now_epoch=1)
    searcher.conn.commit()
    return rowid


def test_narrow_predicate_is_applied_before_the_coarse_head(native_text_searcher, monkeypatch):
    """Better but excluded rows cannot crowd out any of the eligible texts."""
    searcher = native_text_searcher
    rng = np.random.default_rng(11)
    for i in range(96):
        _put(searcher, f'{i}.md', f'common passage {i}', vector=rng.normal(size=3).astype(np.float32))
    rare = {}
    for i, vector in enumerate(([-1., 0., 0.], [-1., .1, 0.], [-1., 0., .1])):
        rare[_put_from_source(searcher, f'rare-{i}.md', f'rare passage {i}', source='rare', vector=vector)] = vector
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 8)
    result = searcher._dense_retrieve([1., 0., 0.], 10, selection=ChunkSelection.source('rare'))
    assert sorted(atom for atom, _ in result) == sorted(rare)


def test_a_text_present_in_two_partitions_is_scored_once(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'shared.md', 'shared passage', workspace='a', vector=(1., 0., 0.))
    _put(searcher, 'shared.md', 'shared passage', workspace='b', vector=(1., 0., 0.))
    _put(searcher, 'other.md', 'other passage', vector=(0., 1., 0.))
    atoms = [atom for atom, _ in searcher._dense_retrieve([1., 0., 0.], 5)]
    assert len(atoms) == len(set(atoms)) == 2


def test_cross_workspace_copies_cannot_consume_the_coarse_head(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for i in range(8):
        _put(searcher, f'{i}.md', f'head passage {i}', vector=(1., i / 10, 0.))
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 4)
    before = searcher._dense_retrieve([1., 0., 0.], 2)
    duplicated = searcher.result_rows.fetch([before[0][0]])[0]['content']
    reference = searcher.conn.execute('SELECT embedding_ref FROM vec_chunks WHERE rowid=?', (before[0][0],)).fetchone()[0]
    vector = vector_encoding.unpack_embedding(searcher.conn.payloads.read([reference])[0])
    for i in range(6):
        _put(searcher, f'copy-{i}.md', duplicated, workspace=f'other-{i}', vector=vector)
    assert searcher._dense_retrieve([1., 0., 0.], 2) == before


def test_eligibility_cache_is_independent_of_query_and_obeys_both_revisions(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'eligible until metadata changes')
    loads = []
    original = allowed_passages.eligibility_mask

    def counted(conn, selection, block):
        loads.append(block)
        return original(conn, selection, block)

    monkeypatch.setattr(allowed_passages, 'eligibility_mask', counted)
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', search_cache.ByteCache(1 << 20))
    selection = ChunkSelection.source('docs')
    assert searcher._dense_retrieve_many([[1., 0., 0.]], 1, selection=selection, canonical_revision=1)[0]
    assert searcher._dense_retrieve_many([[0., 1., 0.]], 1, selection=selection, canonical_revision=1)[0]
    assert loads == [0], 'a different question reuses the exact eligibility snapshot'
    assert searcher._dense_retrieve_many([[1., 0., 0.]], 1, selection=selection, canonical_revision=2)[0]
    assert loads == [0, 0], 'a canonical write cannot reuse the old eligibility mask'
    searcher.conn.execute('UPDATE chunks SET source=? WHERE rowid=?', ('changed', rowid))
    searcher.conn.commit()
    assert searcher._dense_retrieve_many([[1., 0., 0.]], 1, selection=selection, canonical_revision=2) == [[]]
    assert loads == [0, 0, 0]
    searcher.close()
    assert search_cache.DENSE_CACHE.snapshot()['bytes'] == 0


def test_dense_ties_are_stable_when_an_index_is_rebuilt_in_reverse_order(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 4)

    def build_and_search(order):
        for i in order:
            _put(searcher, f'{i}.md', f'tied text {i}', vector=(1., 1., 1.))
        atoms = [atom for atom, _ in searcher._dense_retrieve([1., 1., 1.], 4)]
        return [row['content'] for row in searcher.result_rows.fetch(atoms)]

    before = build_and_search(range(40))
    searcher.conn.execute('DELETE FROM chunks')
    searcher.conn.commit()
    assert build_and_search(reversed(range(40))) == before


def test_query_dimension_mismatch_is_reported_as_a_mismatch(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'dim passage', vector=(1., 0., 0.))
    with pytest.raises(ValueError, match='dimensions differ'):   # a different sign-code width
        searcher._dense_retrieve([1.] + [0.] * 99, 1)
    with pytest.raises(ValueError, match='dimensions differ'):   # the same code width, another row width
        searcher._dense_retrieve([1., 0., 0., 0.], 1)


@pytest.mark.parametrize('populated', [False, True])
def test_exact_dimension_is_checked_before_any_code_scan(native_text_searcher, monkeypatch, populated):
    searcher = native_text_searcher
    if populated:
        _put(searcher, 'a.md', 'geometry before scanning')
    monkeypatch.setattr(index_vectors, 'load_code_block', lambda *args: pytest.fail('mismatched query scanned codes'))
    with pytest.raises(ValueError, match='dimensions differ'):
        searcher._dense_retrieve([1., 0., 0., 0.], 1)


def test_an_orphan_code_tie_reports_a_repairable_index_fault(native_text_searcher):
    from daecore.storage.index.errors import SchemaMismatchError

    with pytest.raises(SchemaMismatchError, match='orphan sign codes.*refresh'):
        dense._nearest(native_text_searcher.conn, np.array([0, 0]), np.array([9001, 9002]), 1,
                       prefixes=np.zeros(2, dtype=np.uint16), hashes={})


@pytest.mark.parametrize('atom', [2**16 - 1, 2**16, 10_000_000, 2**31 + 7, 2**53 + 7, 2**63 - 1])
def test_code_cache_offsets_preserve_every_sqlite_identity(native_text_searcher, atom):
    import hashlib

    conn = native_text_searcher.conn
    text = 'compact identity'
    digest = hashlib.sha256(text.encode()).hexdigest()
    conn.payloads.stage(text.encode())
    conn.execute('INSERT INTO search_atoms(atom_id,text_sha256_bytes,content_length) VALUES(?,?,?)',
                 (atom, bytes.fromhex(digest), len(text)))
    conn.execute('INSERT INTO search_scope_codes(scope,atom_id,code) VALUES(?,?,?)',
                 ('corpus:x', atom, bytes(8)))
    block = index_vectors.load_code_block(conn, 'corpus:x', atom // native.BLOCK_ROWS, 8)
    assert block.ids.tolist() == [atom]
    assert block.offsets.dtype.itemsize == block.prefixes.dtype.itemsize == 2
    assert block.prefixes.tolist() == [int(digest[:4], 16)]
    assert block.nbytes == 8 + 4 + 256


def test_code_loader_refuses_an_orphan_even_without_a_cutoff_tie(native_text_searcher):
    conn = native_text_searcher.conn
    conn.execute('INSERT INTO search_scope_codes(scope,atom_id,code) VALUES(?,?,?)', ('corpus:x', 42, bytes(8)))
    with pytest.raises(errors.SchemaMismatchError, match='without valid text identities.*refresh'):
        index_vectors.load_code_block(conn, 'corpus:x', 0, 8)


def test_coarse_prefix_collisions_preserve_full_hash_order(native_text_searcher):
    import hashlib

    searcher = native_text_searcher
    seen = {}
    for number in range(10_000):
        text = f'prefix collision {number}'
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest[:4] in seen:
            texts = [seen[digest[:4]], text]
            break
        seen[digest[:4]] = text
    else:
        pytest.fail('deterministic collision fixture did not find its pair')
    for number, text in enumerate([*texts, *(f'other text {i}' for i in range(62))]):
        _put(searcher, f'{number}.md', text, commit=False)
    searcher.conn.commit()
    rows = searcher.conn.execute('SELECT atom_id,text_sha256 FROM search_atoms ORDER BY atom_id').fetchall()
    ids = np.array([row[0] for row in rows])
    full = {row[0]: row[1] for row in rows}
    prefixes = np.array([int(row[1][:4], 16) for row in rows], dtype=np.uint16)
    distances = np.random.default_rng(27).integers(1, 5, len(ids))
    distances[:2] = 0
    assert prefixes[0] == prefixes[1]
    for limit in (1, 2, 7, 31):
        expected = sorted(range(len(ids)), key=lambda i: (distances[i], full[ids[i]]))[:limit]
        for permutation in (np.arange(len(ids)), np.random.default_rng(limit).permutation(len(ids))):
            actual = dense._nearest(searcher.conn, distances[permutation], ids[permutation], limit,
                                    prefixes=prefixes[permutation], hashes={})
            assert set(ids[permutation][actual]) == set(ids[expected])


def test_capacity_observations_cannot_revive_a_retired_or_older_generation(native_text_searcher):
    owner = native_text_searcher._dense_cache_owner
    capacity.observe_working_set(owner, 100, 2)
    before = capacity.capacity_snapshot(owner)
    capacity.observe_working_set(owner, 999, 1)
    assert capacity.capacity_snapshot(owner) == before
    owner.retired = True
    capacity.observe_working_set(owner, 999, 3)
    assert capacity.capacity_snapshot(owner)['working_set_bytes'] is None


def test_a_fitting_scan_clears_blocked_and_the_miss_stays_counted(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    missed = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert missed['blocked'] is True and missed['budget_misses'] >= 1
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', search_cache.DENSE_CACHE_BYTES)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    fitting = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert fitting['blocked'] is False, 'one oversized scan must not report every later query as reloading'
    assert fitting['budget_misses'] == missed['budget_misses']
    assert fitting['peak_working_set_bytes'] >= fitting['working_set_bytes'] > 0
    assert fitting['capacity_bytes'] == search_cache.DENSE_CACHE_BYTES


def test_code_retirement_looks_a_text_up_across_scopes_without_a_partition_scan(native_text_searcher):
    conn = native_text_searcher.conn
    _put(native_text_searcher, 'a.md', 'indexed retirement')

    def plan(sql):
        return ' ; '.join(str(row[3]) for row in conn.execute('EXPLAIN QUERY PLAN ' + sql, ('x',)))

    assert 'USING INDEX search_scope_code_atom' in plan('DELETE FROM search_scope_codes WHERE atom_id=?')


def test_a_shared_load_spends_only_its_waiters_deadline():
    import time

    from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline

    cache, owner = search_cache.ByteCache(1024), _DenseCacheOwner()
    entered, finish = Event(), Event()
    key = (owner, 'blocked', 0, 1)

    def loader():
        entered.set()
        assert finish.wait(3)
        return b'value'

    with ThreadPoolExecutor(1) as executor:
        first = executor.submit(cache.get, key, loader, len)
        try:
            assert entered.wait(1)
            with bind_deadline(RequestDeadline(time.perf_counter(), .02)):
                with pytest.raises(RequestDeadlineExceeded):
                    cache.get(key, lambda: pytest.fail('waiter started a duplicate load'), len)
            assert not first.done()
        finally:
            finish.set()
        assert first.result(timeout=1) == b'value'
    assert cache.get(key, lambda: pytest.fail('completed load was lost'), len) == b'value'


def test_codes_without_an_accurate_vector_are_a_typed_index_fault(native_text_searcher):
    from daecore.storage.index.errors import SchemaMismatchError

    searcher = native_text_searcher
    _put(searcher, 'orphan.md', 'orphan vector code')
    searcher.conn.execute('DROP TRIGGER vector_revision_delete')
    searcher.conn.execute('DELETE FROM vec_chunks')
    searcher.conn.commit()
    with pytest.raises(SchemaMismatchError, match='without matching vectors'):
        searcher._dense_retrieve([1., 0., 0.], 1)


def test_combined_capacity_includes_the_keyword_reader_once(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'budget.md', 'keyword reader budget')
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    initial = capacity.capacity_snapshot(searcher._dense_cache_owner)['working_set_bytes']
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', initial)
    with searcher.read_snapshot():
        *_, stages = searcher._first_stage([('keyword', [1., 0., 0.])], selection=ChunkSelection())
    snapshot = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert snapshot['working_set_bytes'] == stages['working_set_bytes'] > initial
    assert snapshot['blocked'] is True and snapshot['budget_misses'] == 1


@pytest.mark.parametrize('rows,forms', [(1, 1), (7, 3), (2048, 1), (2049, 3), (70_000, 3)])
def test_native_sweep_matches_the_array_chain_bit_for_bit(rows, forms):
    rng = np.random.default_rng(rows * 7 + forms)
    width = 96
    matrix = rng.integers(0, 2 ** 63, size=(rows, width // 8), dtype=np.int64).astype('<u8')
    queries = rng.integers(0, 2 ** 63, size=(forms, width // 8), dtype=np.int64).astype('<u8')
    expected = np.stack([np.bitwise_count(matrix ^ query).sum(axis=1) for query in queries])
    actual = native.hamming_distances(matrix, queries, width, dense.sweep_threads())
    assert actual.dtype == expected.dtype == np.dtype('<u8')
    assert actual.shape == (forms, rows)
    assert np.array_equal(actual, expected)


def test_native_sweep_refuses_a_ragged_or_misaligned_buffer():
    matrix = np.zeros((3, 12), '<u8')
    threads = dense.sweep_threads()
    with pytest.raises(ValueError, match='whole rows'):
        native.hamming_distances(matrix, np.zeros(95, np.uint8), 96, threads)
    with pytest.raises(ValueError, match='multiple of eight'):
        native.hamming_distances(matrix, np.zeros(12, np.uint8), 12, threads)
    with pytest.raises(ValueError, match=f'between one and {native.SWEEP_THREADS_MAX}'):
        native.hamming_distances(matrix, np.zeros((1, 12), '<u8'), 96, 0)


def test_native_sweep_refuses_buffers_that_can_change_while_the_interpreter_is_released():
    # A read-only view is still mutable through another alias of its owner.
    mutable = bytearray(8)
    for buffer in (mutable, memoryview(mutable).toreadonly(), np.zeros(8, dtype=np.uint8)):
        with pytest.raises(TypeError):
            native.load().hamming_distances(buffer, 8, bytes(8), 1)
    assert native.load().hamming_distances(bytes(8), 8, bytes(8), 1) == bytes(8)


def test_sweep_borrows_a_whole_immutable_block_and_copies_only_other_views(monkeypatch):
    data = bytes(range(64))
    matrix = np.frombuffer(data, dtype='<u8').reshape(4, 2)
    queries = np.zeros((1, 2), dtype='<u8')
    original = native.load().hamming_distances
    received = []

    def record(codes, width, query_codes, threads):
        received.append(codes)
        return original(codes, width, query_codes, threads)

    monkeypatch.setattr(native.load(), 'hamming_distances', record)
    for rows in (matrix, matrix[1:3], matrix[::2], matrix.copy()):
        actual = native.hamming_distances(rows, queries, 16, 1)
        assert np.array_equal(actual[0], np.bitwise_count(rows).sum(axis=1))
    assert received[0] is data, 'cached full blocks cross the native boundary without a copy'
    assert all(isinstance(value, bytes) for value in received)


def test_sweep_thread_policy_honours_the_override_and_a_physical_core_floor(monkeypatch):
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '3')
    assert dense.sweep_threads() == 3
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', str(native.SWEEP_THREADS_MAX + 10))
    assert dense.sweep_threads() == native.SWEEP_THREADS_MAX
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '0')
    automatic = dense.sweep_threads()
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)
    except ImportError:
        physical = max(1, (os.cpu_count() or 2) // 2)
    assert automatic == max(1, min(physical // 2, native.SWEEP_THREADS_MAX))
    assert dense.sweep_threads() == automatic


def test_resident_row_blocks_score_exactly_like_freshly_read_rows(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    rng = np.random.default_rng(4242)
    for i in range(90):
        vector = rng.normal(size=3).astype(np.float32) if i % 9 else np.array([1., 0., 0.], dtype=np.float32)
        _put(searcher, f'{i}.md', f'resident passage {i}', vector=vector)
    queries = np.array([[1., 0., 0.], [.2, -.9, .3], [-.5, .4, .7]], dtype=np.float32)
    with searcher.read_snapshot():
        before = searcher._dense_retrieve_many(queries, 9)
    assert search_preload.rows_resident(1, 3, search_preload.resident_codes_bytes(90, 1, 3))
    report = searcher.preload_search_state()
    # The query above already loaded the code blocks; the pass counts loads,
    # not visits, so only the row block is new work.
    assert report['rows_resident'] and report['row_blocks'] == 1 and report['code_blocks'] == 0
    assert not report['stopped']
    assert searcher.preload_search_state()['row_blocks'] == 0, 'a warm pass loads nothing'
    from daecore.storage.index.payloads import IndexPayloads

    def refuse(*args, **kwargs):
        raise AssertionError('resident blocks must serve the head without a row read')

    monkeypatch.setattr(IndexPayloads, 'read', refuse)
    with searcher.read_snapshot():
        after = searcher._dense_retrieve_many(queries, 9)
    assert after == before
    assert all(len(form) == 9 for form in after)


def test_residency_is_declined_when_rows_would_not_fit(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for i in range(12):
        _put(searcher, f'{i}.md', f'small passage {i}', vector=np.array([1., float(i) / 12, 0.], dtype=np.float32))
    # Rows that would each need a terabyte cannot fit beside the codes.
    monkeypatch.setattr(index_vectors, 'row_block_bytes', lambda dimension: 1 << 40)
    assert not search_preload.rows_resident(1, 3, 0)
    report = searcher.preload_search_state()
    assert report['codes_resident'] and report['code_blocks'] >= 1
    assert report['row_blocks'] == 0 and not report['rows_resident']
    with searcher.read_snapshot():
        result = searcher._dense_retrieve_many(np.array([[1., 0., 0.]], dtype=np.float32), 5)[0]
    assert len(result) == 5
    assert not any(key[1] == 'rows' for key in search_cache.DENSE_CACHE._entries if key[0] is searcher._dense_cache_owner)


def test_row_residency_charges_codes_at_their_measured_size_not_one_per_atom():
    """A text shared by several scopes holds one code per scope. The fit must
    count them all, or the preload over-commits and the blocks evict each other."""
    dimension, blocks = 768, 4
    atoms = blocks * index_vectors.DENSE_BLOCK_ROWS
    rows = blocks * (index_vectors.DENSE_BLOCK_ROWS * index_vectors.row_block_bytes(dimension) + 256)
    one_per_atom = search_preload.resident_codes_bytes(atoms, 1, dimension)
    capacity = int((rows + one_per_atom) / search_preload.RESIDENCY_FRACTION) + 1
    assert search_preload.rows_resident(blocks, dimension, one_per_atom, capacity)
    fanned_out = search_preload.resident_codes_bytes(3 * atoms, 1, dimension)
    assert search_preload.codes_resident(3 * atoms, 1, dimension, capacity), 'the codes alone still fit'
    assert not search_preload.rows_resident(blocks, dimension, fanned_out, capacity), 'the rows beside them do not'


def test_preload_stops_between_blocks_and_when_codes_would_not_fit(native_text_searcher):
    searcher = native_text_searcher
    for i in range(6):
        _put(searcher, f'{i}.md', f'mask passage {i}', vector=np.array([0., 1., 0.], dtype=np.float32))
    stopped = searcher.preload_search_state(should_stop=lambda: True)
    assert stopped['stopped'] and stopped['code_blocks'] == 0
    with pytest.MonkeyPatch.context() as declining:
        declining.setattr(search_preload, 'codes_resident', lambda atoms, blocks, dimension, capacity=None: False)
        declined = searcher.preload_search_state()
        halted = searcher.preload_search_state(should_stop=lambda: True)
    assert not declined['codes_resident'] and not declined['rows_resident']
    assert declined['code_blocks'] == declined['row_blocks'] == 0 and not declined['stopped']
    assert halted['stopped'], 'a stop before the first batch is reported even when nothing would load'
    hits = search_cache.DENSE_CACHE.snapshot()['hits']
    report = searcher.preload_search_state()
    assert report['codes_resident'] and report['code_blocks'] >= 1 and not report['stopped']
    with searcher.read_snapshot():
        searcher._dense_retrieve_many(np.array([[0., 1., 0.]], dtype=np.float32), 3, selection=ChunkSelection.corpus())
    assert search_cache.DENSE_CACHE.snapshot()['hits'] > hits


def test_preload_reports_malformed_vectors_as_index_faults(native_text_searcher):
    """Vectors of one wrong width are a dimension mismatch; mixed widths or
    missing bytes are index damage, the same distinction the per-row path draws."""
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import IndexPayloads

    searcher = native_text_searcher
    for i in range(2):
        _put(searcher, f'{i}.md', f'block passage {i}', vector=np.array([1., float(i), 0.], dtype=np.float32))
    vector_references = {row[0] for row in searcher.conn.execute('SELECT embedding_ref FROM vec_chunks')}
    original = IndexPayloads.read
    faults = (
        (lambda count: [bytes(5)] * count, ValueError, 'dimensions differ'),
        (lambda count: [bytes(5), bytes(7)][:count], SchemaMismatchError, 'malformed vector bytes'),
        (lambda count: [None] * count, SchemaMismatchError, 'malformed vector bytes'),
    )
    for payloads, expected, message in faults:
        def faulty_read(self, references, payloads=payloads):
            references = list(references)
            if references and all(reference in vector_references for reference in references):
                return payloads(len(references))
            return original(self, references)

        with pytest.MonkeyPatch.context() as faulty:
            faulty.setattr(IndexPayloads, 'read', faulty_read)
            with pytest.raises(expected, match=message):
                searcher.preload_search_state()


def test_a_resident_block_with_interior_gaps_serves_its_rows_and_refuses_a_code_without_one(native_text_searcher, monkeypatch):
    """Deleted vectors leave holes inside a block. The packed block stores only
    the rows it holds, serves every one of them without a row read, and treats
    a code that names a hole as the index fault the per-row path reports."""
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import IndexPayloads

    searcher = native_text_searcher
    for i in range(8):
        _put(searcher, f'{i}.md', f'gap passage {i}', vector=np.array([1., float(i) / 8, 0.], dtype=np.float32))
    atoms = [row[0] for row in searcher.conn.execute('SELECT rowid FROM vec_chunks ORDER BY rowid')]
    holes = [atoms[2], atoms[5]]
    searcher.conn.execute('DELETE FROM vec_chunks WHERE rowid IN (?, ?)', holes)
    searcher.conn.commit()

    report = searcher.preload_search_state()
    assert report['rows_resident'] and report['row_blocks'] == 1
    owner = searcher._dense_cache_owner
    block = next(value for key, (value, _) in search_cache.DENSE_CACHE._entries.items()
                 if key[0] is owner and key[1] == 'rows')
    assert len(block.values) == len(block.peaks) == len(block.hashes) == 6
    assert block.slots[[hole - block.start for hole in holes]].tolist() == [-1, -1]
    assert sorted(block.slots[block.slots >= 0].tolist()) == list(range(6))
    assert block.nbytes == block.slots.nbytes + 6 * (3 + 4 + 32) + 256

    def refuse(*args, **kwargs):
        raise AssertionError('resident blocks must serve the head without a row read')

    monkeypatch.setattr(IndexPayloads, 'read', refuse)
    with searcher.read_snapshot():
        served = searcher._dense_retrieve_many(np.array([[1., 0., 0.]], dtype=np.float32), 8)[0]
    assert len(served) == 6, 'every remaining row is served; the holes are not candidates'

    # A code naming a hole, as index damage would leave it, must not be served
    # as if the block held that row.
    searcher.conn.execute(
        'INSERT INTO search_scope_codes(scope, atom_id, code) '
        'SELECT scope, ?, code FROM search_scope_codes WHERE atom_id=? LIMIT 1', (holes[0], atoms[0]))
    searcher.conn.commit()
    with searcher.read_snapshot(), pytest.raises(SchemaMismatchError, match='without matching vectors'):
        searcher._dense_retrieve_many(np.array([[1., 0., 0.]], dtype=np.float32), 8)


def test_a_shared_load_outlasting_five_seconds_still_serves_its_waiter():
    import time
    from concurrent.futures import TimeoutError

    from daecore.request_deadline import RequestDeadline, bind_deadline

    cache, owner = search_cache.ByteCache(1024), _DenseCacheOwner()
    entered, finish = Event(), Event()
    key = (owner, 'slow', 0, 1)

    def loader():
        entered.set()
        assert finish.wait(10)
        return b'value'

    def join():
        with bind_deadline(RequestDeadline(time.perf_counter(), 10)):
            return cache.get(key, lambda: pytest.fail('coalesced request loaded twice'), len)

    with ThreadPoolExecutor(2) as workers:
        first = workers.submit(cache.get, key, loader, len)
        assert entered.wait(2)
        second = workers.submit(join)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=5.1)
            assert not second.done()
        finally:
            finish.set()
        assert first.result(2) == second.result(2) == b'value'
