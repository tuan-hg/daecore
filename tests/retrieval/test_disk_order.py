"""Vectors loaded in the order of the payload file are the same vectors, and a changed file never yields wrong ones."""
import numpy as np
import pytest

from daecore.retrieval import disk_order, index_vectors, search_cache
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.payloads import IndexPayloads
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS
from daecore.storage.index.vector_encoding import pack_embedding
from tests.retrieval.test_unique_text_ranking import _put


def _fill(searcher, blocks: int, per_block: int, *, scattered: bool = False, shared: int = 5) -> None:
    """Blocks of texts. One text in ``shared`` has the same vector, and scattered vectors lie in the file in any order."""
    texts, payloads = searcher.conn.payloads.catalog._conn, searcher.conn.payloads
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(blocks * per_block, 3)).astype(np.float32)
    vectors[::shared] = (1., 0., 0.)
    if scattered:
        payloads.root.put([pack_embedding(vector) for vector in rng.permutation(vectors)])
    for block in range(blocks):
        if block:
            texts.execute('UPDATE sqlite_sequence SET seq=? WHERE name=?', (block * DENSE_BLOCK_ROWS, 'text_atoms'))
            texts.commit()
        for n in range(per_block):
            _put(searcher, f'{block}-{n}.md', f'passage {n} of block {block}', vector=vectors[block * per_block + n])


def _held(searcher) -> dict[int, index_vectors.RowBlock]:
    return {key[2]: value for key, (value, _) in search_cache.DENSE_CACHE._entries.items()
            if key[0] is searcher._dense_cache_owner and key[1] == 'rows'}


def _require_stored_vectors(searcher, held) -> None:
    """Every held vector is the one that the index reads for that text by itself."""
    for block, loaded in held.items():
        atoms = [row[0] for row in searcher.conn.execute(
            'SELECT rowid FROM vec_chunks WHERE rowid/?=? ORDER BY rowid', (DENSE_BLOCK_ROWS, block))]
        stored = index_vectors.load_rows(searcher.conn, atoms, 3)
        assert np.flatnonzero(loaded.slots >= 0).tolist() == [atom - loaded.start for atom in atoms]
        for atom in atoms:
            slot = loaded.slots[atom - loaded.start]
            payload, text_hash = stored[atom]
            assert loaded.peaks[slot].tobytes() + loaded.values[slot].tobytes() == payload
            assert bytes(loaded.hashes[slot]).ljust(32, b'\0') == text_hash


def _reads(monkeypatch) -> dict[str, list]:
    """What the loader asks of the payload file, by kind of request."""
    seen = {'places': [], 'read_places': [], 'read_between': []}
    for name, asked in seen.items():
        original = getattr(IndexPayloads, name)

        def observe(self, *args, original=original, asked=asked, **options):
            asked.append(list(args[0]) if len(args) == 1 else args)
            return original(self, *args, **options)

        monkeypatch.setattr(IndexPayloads, name, observe)
    return seen


@pytest.mark.parametrize('scattered', [True, False])
@pytest.mark.parametrize('stretch', [1, 4, 7, 256])
def test_every_loaded_vector_is_the_stored_one(native_text_searcher, monkeypatch, scattered, stretch):
    searcher = native_text_searcher
    _fill(searcher, 4, 21, scattered=scattered)
    monkeypatch.setattr(disk_order, 'STRETCH', stretch)
    monkeypatch.setattr(disk_order, 'BATCH_ROWS', 5)
    report = searcher.preload_search_state()
    assert report['rows_resident'] and report['row_blocks'] == 4
    held = _held(searcher)
    assert set(held) == set(range(4))
    _require_stored_vectors(searcher, held)
    assert {loaded.nbytes for loaded in held.values()} == {index_vectors.packed_bytes(21, 3)}


def test_vectors_saved_together_are_read_in_one_go(native_text_searcher, monkeypatch):
    """Looking up every place reads the whole lookup table, which took most of the time in an index of a million passages."""
    searcher = native_text_searcher
    _fill(searcher, 2, 60, shared=120)
    monkeypatch.setattr(disk_order, 'STRETCH', 20)
    monkeypatch.setattr(disk_order, '_MOST_PLACES_PER_VECTOR', 50)  # Each passage is a file with keyword pages of its own.
    seen = _reads(monkeypatch)
    assert searcher.preload_search_state()['rows_resident']
    assert len(seen['read_between']) == 6
    assert seen['read_between'] == sorted(seen['read_between']), 'from the front of the file to its end'
    assert seen['places'] == [seen['places'][0]] and len(seen['places'][0]) == 7, 'one vector for each stretch'


def test_scattered_vectors_are_looked_up_and_read_by_place(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _fill(searcher, 2, 60, scattered=True)
    monkeypatch.setattr(disk_order, 'STRETCH', 10)
    monkeypatch.setattr(disk_order, '_MOST_PLACES_PER_VECTOR', 1)
    seen = _reads(monkeypatch)
    assert searcher.preload_search_state()['rows_resident']
    read = [place for window in seen['read_places'] for place in window]
    vectors = searcher.conn.execute('SELECT count(DISTINCT embedding_ref) FROM vec_chunks').fetchone()[0]
    assert read == sorted(read) and vectors - 20 < len(read) <= vectors, 'each once, front to back'


def _lone_vector(searcher, block: int) -> bytes:
    """A vector that only one text of the block has, and not the first or last one."""
    return bytes(searcher.conn.execute(
        'SELECT embedding_ref FROM vec_chunks WHERE rowid/?=? GROUP BY embedding_ref HAVING count(*)=1 '
        'ORDER BY min(rowid) LIMIT 1 OFFSET 1', (DENSE_BLOCK_ROWS, block)).fetchone()[0])


@pytest.mark.parametrize('fate', ['gone', 'its place given to another payload'])
def test_a_vector_lost_while_loading_leaves_its_block_out(native_text_searcher, monkeypatch, fate):
    """A clean-up can run between two steps. The search then reads that block's vectors by itself."""
    searcher = native_text_searcher
    _fill(searcher, 3, 8)
    queries = np.array([[1., 0., 0.], [.2, -.9, .3]], dtype=np.float32)
    expected = searcher._dense_retrieve_many(queries, 24)
    search_cache.DENSE_CACHE.discard(searcher._dense_cache_owner)
    lost = _lone_vector(searcher, 1)
    places, between = IndexPayloads.places, IndexPayloads.read_between

    def places_later(self, references):
        found = places(self, references)
        if found.pop(lost, None) and fate != 'gone':
            found[lost] = 1
        return found

    monkeypatch.setattr(IndexPayloads, 'places', places_later)
    monkeypatch.setattr(IndexPayloads, 'read_between', lambda self, *args, **options: {
        reference: payload for reference, payload in between(self, *args, **options).items() if reference != lost})
    report = searcher.preload_search_state()
    assert report['row_blocks'] == 2 and not report['rows_resident'] and not report['stopped']
    assert set(_held(searcher)) == searcher._dense_cache_owner.held_blocks == {0, 2}
    assert searcher._dense_retrieve_many(queries, 24) == expected


def test_a_corrupt_vector_is_reported_as_damage(native_text_searcher):
    searcher = native_text_searcher
    _fill(searcher, 1, 8)
    reference = _lone_vector(searcher, 0)
    store = searcher.conn.payloads.catalog._conn
    trigger = store.execute("SELECT sql FROM sqlite_master WHERE name='immutable_objects'").fetchone()[0]
    store.execute('DROP TRIGGER immutable_objects')
    store.execute('UPDATE objects SET data=zeroblob(length(data)) WHERE digest=?', (reference,))
    store.execute(trigger)
    store.commit()
    with pytest.raises(SchemaMismatchError, match='content identity'):
        searcher.preload_search_state()
    assert not searcher._dense_cache_owner.held_blocks


def test_no_read_view_outlasts_a_batch(native_text_searcher, monkeypatch):
    """A clean-up needs the payloads to itself, so a pass that kept one view from start to end would block it."""
    from daecore.retrieval import search_preload

    searcher = native_text_searcher
    _fill(searcher, 3, 4)
    monkeypatch.setattr(search_preload, 'PRELOAD_BATCH_BLOCKS', 1)
    open_views = []
    monkeypatch.setattr('time.sleep', lambda _seconds: open_views.append(searcher.conn.in_transaction))
    assert searcher.preload_search_state(pace_seconds=.001)['rows_resident']
    assert open_views == [False] * (1 + 3), 'one pause after each block of codes and of vectors'
