"""What the preload holds in memory, and that held vectors rank like vectors read one by one."""

import numpy as np
import pytest

from daecore.retrieval import (
    index_vectors,
    search_cache,
    search_preload,
)
from daecore.retrieval.selection import ChunkSelection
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
