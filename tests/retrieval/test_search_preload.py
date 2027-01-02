"""What the preload holds in memory, and that held vectors rank like vectors read one by one."""
import math

import numpy as np
import pytest

from daecore.retrieval import (
    index_vectors,
    search_cache,
    search_preload,
)
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS
from tests.retrieval.test_unique_text_ranking import _put


def test_resident_row_blocks_score_exactly_like_freshly_read_rows(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    rng = np.random.default_rng(4242)
    for i in range(90):
        vector = rng.normal(size=3).astype(np.float32) if i % 9 else np.array([1., 0., 0.], dtype=np.float32)
        _put(searcher, f'{i}.md', f'resident passage {i}', vector=vector)
    queries = np.array([[1., 0., 0.], [.2, -.9, .3], [-.5, .4, .7]], dtype=np.float32)
    with searcher.read_snapshot():
        before = searcher._dense_retrieve_many(queries, 9)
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


def _spread(searcher, blocks: int, per_block: int = 3) -> None:
    """Passages whose vectors lie in that many blocks, oldest block first."""
    texts = searcher.conn.payloads.catalog._conn
    for block in range(blocks):
        if block:
            texts.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (block * DENSE_BLOCK_ROWS, 'text_atoms'))
            texts.commit()
        for n in range(per_block):
            angle = block + n / 7
            _put(searcher, f'{block}-{n}.md', f'passage {n} of block {block}', vector=(math.cos(angle), math.sin(angle), .1 * n))


def _vector_reads(monkeypatch) -> list[int]:
    """The texts whose vectors a search reads by itself, from here on."""
    read, original = [], index_vectors.load_rows
    monkeypatch.setattr(index_vectors, 'load_rows', lambda conn, atoms, dimension: read.extend(atoms) or original(conn, atoms, dimension))
    return read


def _room_for(searcher, monkeypatch, blocks: int) -> None:
    """A cache whose held share ends right after the codes and ``blocks`` sparse vector blocks."""
    searcher.preload_search_state()
    held = [(key[1], size) for key, (_, size) in search_cache.DENSE_CACHE._entries.items() if key[0] is searcher._dense_cache_owner]
    codes, [vectors] = sum(size for kind, size in held if kind == 'codes'), {size for kind, size in held if kind == 'rows'}
    full = DENSE_BLOCK_ROWS * index_vectors.row_block_bytes(3) + 256
    cache = search_cache.ByteCache(int((codes + (blocks - 1) * vectors + full) / search_preload.HELD_SHARE) + 1)
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', cache)


QUERIES = np.array([[1., 0., 0.], [.2, -.9, .3], [-.5, .4, .7]], dtype=np.float32)


@pytest.mark.parametrize('fitting', [1, 3, 5])
def test_the_newest_vectors_that_fit_are_held_and_change_no_result(native_text_searcher, monkeypatch, fitting):
    searcher = native_text_searcher
    _spread(searcher, 5)
    expected = searcher._dense_retrieve_many(QUERIES, 15)
    _room_for(searcher, monkeypatch, fitting)
    report = searcher.preload_search_state()
    newest = set(range(5 - fitting, 5))
    assert searcher._dense_cache_owner.held_blocks == newest
    assert report['row_blocks'] == fitting and report['rows_resident'] is (fitting == 5) and not report['stopped']
    read = _vector_reads(monkeypatch)
    assert searcher._dense_retrieve_many(QUERIES, 15) == expected
    assert {atom // DENSE_BLOCK_ROWS for atom in read} == set(range(5)) - newest
    assert search_cache.DENSE_CACHE.bytes <= search_cache.DENSE_CACHE.capacity


def test_deleted_passages_take_no_room_from_the_vectors_that_are_left(native_text_searcher, monkeypatch):
    """Ten blocks with three vectors each cost what they hold, not ten full blocks."""
    searcher = native_text_searcher
    _spread(searcher, 10)
    full = DENSE_BLOCK_ROWS * index_vectors.row_block_bytes(3) + 256
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', search_cache.ByteCache(4 * full))
    assert searcher.preload_search_state()['rows_resident']
    assert searcher._dense_cache_owner.held_blocks == set(range(10))


def test_an_edit_reads_one_block_again_and_the_held_ones_follow_the_growth(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _spread(searcher, 4)
    _room_for(searcher, monkeypatch, 2)
    searcher.preload_search_state()
    assert searcher._dense_cache_owner.held_blocks == {2, 3}
    _put(searcher, 'added.md', 'a new passage in the newest block', vector=(0., 1., 0.))
    before = searcher._dense_retrieve_many(QUERIES, 13)
    assert searcher.preload_search_state()['row_blocks'] == 1, 'only the changed block is read again'
    searcher.conn.payloads.catalog._conn.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (4 * DENSE_BLOCK_ROWS, 'text_atoms'))
    searcher.conn.payloads.catalog._conn.commit()
    assert searcher._dense_retrieve_many(QUERIES, 13) == before
    _put(searcher, 'later.md', 'the first passage of the next block', vector=(0., 0., 1.))
    searcher.preload_search_state()
    assert searcher._dense_cache_owner.held_blocks == {3, 4}


def test_no_vector_block_is_held_beside_codes_that_fill_the_room(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _spread(searcher, 2)
    expected = searcher._dense_retrieve_many(QUERIES, 6)
    full = DENSE_BLOCK_ROWS * index_vectors.row_block_bytes(3) + 256
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', search_cache.ByteCache(full))
    report = searcher.preload_search_state()
    assert report['codes_resident'] and report['row_blocks'] == 0 and not report['rows_resident']
    assert searcher._dense_cache_owner.held_blocks == frozenset()
    assert searcher._dense_retrieve_many(QUERIES, 6) == expected


@pytest.mark.parametrize('fits', [True, False])
def test_codes_are_counted_only_when_full_blocks_would_not_fit(native_text_searcher, monkeypatch, fits):
    """One full block of codes takes more than this cache holds; what the index really holds decides."""
    searcher = native_text_searcher
    _spread(searcher, 1)
    codes = 3 * index_vectors.code_row_bytes(3) + 256
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', search_cache.ByteCache(int(codes / search_preload.HELD_SHARE) + (1 if fits else -1)))
    report = searcher.preload_search_state()
    assert report['codes_resident'] is fits and report['code_blocks'] == int(fits)
    assert not report['rows_resident'] and not report['stopped']


def test_a_stopped_pass_says_so_and_a_later_one_warms_the_codes(native_text_searcher):
    searcher = native_text_searcher
    for i in range(6):
        _put(searcher, f'{i}.md', f'mask passage {i}', vector=np.array([0., 1., 0.], dtype=np.float32))
    stopped = searcher.preload_search_state(should_stop=lambda: True)
    assert stopped['stopped'] and stopped['code_blocks'] == 0
    with pytest.MonkeyPatch.context() as full:
        full.setattr(search_cache, 'DENSE_CACHE', search_cache.ByteCache(1))
        assert searcher.preload_search_state(should_stop=lambda: True)['stopped'], 'even when nothing would load'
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
