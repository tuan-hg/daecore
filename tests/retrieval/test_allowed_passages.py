"""The cached lists of texts a search may return equal a fresh read of the passages after every kind of write."""
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from daecore.retrieval import allowed_passages, dense, lexical
from daecore.retrieval.allowed_passages import Eligibility
from daecore.retrieval.search_cache import CacheOwner
from daecore.retrieval.selection import ChunkSelection, with_current_memories
from daecore.storage import native
from daecore.storage.index import connections
from tests.retrieval.test_unique_text_ranking import _put

WORKSPACES = ('a', 'b', 'c')


def _files(*workspaces):
    return ChunkSelection.corpus() & ChunkSelection.workspaces(workspaces)


SELECTIONS = {
    'one workspace': _files('a'),
    'two workspaces': _files('a', 'b'),
    'none of its own': _files('empty'),
    'with memory': _files('a', 'c') | ChunkSelection.memory(),
    'one file': _files('b') & ChunkSelection.source('docs') & ChunkSelection.file(('b',), 'b0.md'),
    'every workspace': ChunkSelection.corpus(),
}


def _blocks(conn) -> range:
    return range(int(conn.execute('SELECT COALESCE(max(atom_id), 0) FROM search_atoms').fetchone()[0]) // native.BLOCK_ROWS + 1)


def _fresh(conn, selection, block):
    return set(np.flatnonzero(Eligibility(conn, None, selection).mask(block)).tolist())


def _assert_exact(conn, owner, step=''):
    for name, selection in SELECTIONS.items():
        kept = Eligibility(conn, owner, selection, 0)
        for block in _blocks(conn):
            assert set(np.flatnonzero(kept.mask(block)).tolist()) == _fresh(conn, selection, block), (step, name, block)
        found, expected = (lexical.retrieve(lambda: conn, who, ['anchor'], selection, canonical_revision=0) for who in (owner, None))
        assert found == expected, (step, name)
        found, expected = (dense.retrieve(conn, who, [[1., .5, 0.]], 40, selection, canonical_revision=0) for who in (owner, None))
        assert found == expected, (step, name)


class _Writer:
    """Random writes of every kind that can change which texts a search may return."""

    def __init__(self, searcher, seed: int):
        self.searcher, self.conn, self.rng, self.made = searcher, searcher.conn, random.Random(seed), 0
        self.writes = [self.add, self.add, self.copy, self.retire, self.restore, self.move, self.redate,
                       self.delete, self.next_block, self.empty_a_block, self.open_an_older_index, self.replace_a_vector]

    def _passage(self):
        rows = self.conn.execute('SELECT rowid FROM chunks ORDER BY rowid').fetchall()
        return self.rng.choice(rows)[0] if rows else None

    def _update(self, assignment, *values):
        if (row := self._passage()) is not None:
            self.conn.execute(f'UPDATE chunks SET {assignment} WHERE rowid=?', (*values, row))

    def add(self, text=None):
        self.made += 1
        workspace = self.rng.choice(WORKSPACES)
        _put(self.searcher, f'{workspace}{self.made % 5}.md', text or f'anchor passage {self.made}', workspace=workspace,
             vector=(1., self.rng.random(), self.rng.random()), retired=self.rng.random() < .1, commit=False)

    def copy(self):
        if (row := self._passage()) is not None:
            key = self.conn.execute('SELECT content_ref_bytes FROM chunks WHERE rowid=?', (row,)).fetchone()[0]
            self.add(self.conn.payloads.read([key])[0].decode())

    def retire(self):
        self._update("invalid_at='2026-09-09'")

    def restore(self):
        self._update('invalid_at=NULL')

    def move(self):
        self._update('workspace_id=?', self.rng.choice(WORKSPACES))

    def redate(self):
        self._update('corpus_date=?', f'2026-0{self.rng.randint(1, 9)}-01')

    def delete(self):
        if (row := self._passage()) is not None:
            self.conn.execute('DELETE FROM chunks WHERE rowid=?', (row,))

    def next_block(self):
        texts = self.conn.payloads.catalog._conn
        block = self.rng.randint(0, 3)
        last = texts.execute("SELECT COALESCE(max(seq), 0) FROM sqlite_sequence WHERE name='text_atoms'").fetchone()[0]
        if last and last < block * native.BLOCK_ROWS:
            self.conn.commit()
            texts.execute("UPDATE sqlite_sequence SET seq=? WHERE name='text_atoms'", (block * native.BLOCK_ROWS,))
            texts.commit()

    def empty_a_block(self):
        block = self.rng.choice(_blocks(self.conn))
        self.conn.execute('DELETE FROM chunks WHERE id IN (SELECT id FROM search_occurrences WHERE atom_id/?=?)', (native.BLOCK_ROWS, block))

    def open_an_older_index(self):
        """An earlier version could leave a passage whose text has no vector. Today's writes cannot."""
        texts = [row[0] for row in self.conn.execute('SELECT rowid FROM vec_chunks')]
        if texts:
            self.conn.execute('DELETE FROM vec_chunks WHERE rowid=?', (self.rng.choice(texts),))
            self.conn.commit()
            self.searcher._dense_cache_owner = CacheOwner()

    def replace_a_vector(self):
        from daecore.storage.index.search_atoms import replace_chunk_vector
        from daecore.storage.index.vector_encoding import pack_embedding

        if (row := self._passage()) is not None:
            replace_chunk_vector(self.conn, row, pack_embedding([1., self.rng.random(), 0.]))


@pytest.mark.parametrize('seed', range(8))
def test_kept_lists_equal_a_fresh_read_after_any_write(native_text_searcher, seed):
    searcher = native_text_searcher
    writer = _Writer(searcher, seed)
    for step in range(60):
        write = writer.rng.choice(writer.writes)
        write()
        # A write another one undoes must leave nothing behind.
        searcher.conn.rollback() if writer.rng.random() < .1 else searcher.conn.commit()
        _assert_exact(searcher.conn, searcher._dense_cache_owner, f'seed {seed} step {step} {write.__name__}')


def test_an_edit_reads_only_the_lists_of_the_blocks_it_touched(native_text_searcher, monkeypatch):
    searcher, selection = native_text_searcher, _files('a')
    texts = searcher.conn.payloads.catalog._conn
    for block in range(3):
        texts.execute("UPDATE sqlite_sequence SET seq=? WHERE name='text_atoms'", (block * native.BLOCK_ROWS,))
        texts.commit()
        _put(searcher, f'{block}.md', f'anchor in block {block}')
    monkeypatch.setattr(allowed_passages, 'eligibility_mask', lambda *_: pytest.fail('read the passages of a whole block'))
    counted, original = [], allowed_passages.every_text_coded
    monkeypatch.setattr(allowed_passages, 'every_text_coded', lambda conn, block: counted.append(block) or original(conn, block))

    def search():
        counted.clear()
        found = lexical.retrieve(lambda: searcher.conn, searcher._dense_cache_owner, ['anchor'], selection, canonical_revision=0)[0]
        return sorted(atom for atom, *_ in found), list(counted)

    first, looked = search()
    assert len(first) == 3 and looked == [0, 1, 2]
    assert search() == (first, [])
    searcher.conn.execute("UPDATE chunks SET invalid_at='2026-09-09' WHERE source_path='1.md'")
    searcher.conn.commit()
    assert search() == ([first[0], first[2]], [1])
    searcher.conn.execute("UPDATE chunks SET corpus_date='2026-01-01' WHERE source_path='0.md'")
    searcher.conn.commit()
    assert search() == ([first[0], first[2]], []), 'a new date leaves the text allowed'


def test_a_block_with_a_text_without_a_code_is_read_from_its_passages(native_text_searcher):
    """The keyword search still finds such a text, and loses it with its passage."""
    searcher, selection = native_text_searcher, _files('a')
    _put(searcher, 'whole.md', 'anchor with a vector')
    bare = _put(searcher, 'bare.md', 'anchor without a vector')
    searcher.conn.execute('DELETE FROM vec_chunks WHERE rowid=(SELECT atom_id FROM search_occurrences WHERE id=(SELECT id FROM chunks WHERE rowid=?))', (bare,))
    searcher.conn.commit()

    def count():
        return len(lexical.retrieve(lambda: searcher.conn, searcher._dense_cache_owner, ['anchor'], selection, canonical_revision=0)[0])

    assert count() == 2
    searcher.conn.execute("UPDATE chunks SET invalid_at='2026-09-09' WHERE rowid=?", (bare,))
    searcher.conn.commit()
    assert count() == 1


@pytest.mark.parametrize(('selection', 'files'), [
    (_files('a', 'b'), 'live'), (_files('a') | ChunkSelection.memory(), 'live'), (ChunkSelection.memory() | _files('a'), 'live'),
    (_files('a') & ChunkSelection.source('docs'), 'some'), (ChunkSelection.workspaces(('a',)), 'every'),
    (ChunkSelection.workspaces(('a',)) | _files('b'), 'some'), (_files('a') | _files('b'), 'live'),
    (ChunkSelection.corpus() & ChunkSelection.file(('a',), 'x.md'), 'some'), (ChunkSelection(), 'some'),
    (with_current_memories(_files('a') | ChunkSelection.memory(), {}), 'live'),
    (_files('a') & ChunkSelection('c.atom_id=1'), 'some'), (_files('a') | (_files('b') & ChunkSelection.source('docs')), 'some'),
])
def test_only_whole_workspaces_count_as_all_live_passages(selection, files):
    assert selection.files == files


def test_searches_beside_a_writer_see_exactly_their_own_snapshot(native_text_searcher):
    """Readers share the kept lists while passages are withdrawn and come back; none sees another moment's list."""
    searcher, selection = native_text_searcher, _files('a')
    for n in range(12):
        _put(searcher, f'{n}.md', f'anchor passage {n}', vector=(1., n / 12, 0.))
    searcher.conn.commit()
    stop, path = Event(), searcher.db_path

    def write():
        rng = random.Random(5)
        conn = connections.open_db(path)
        try:
            for _ in range(150):
                state = "'2026-09-09'" if rng.random() < .5 else 'NULL'
                conn.execute(f"UPDATE chunks SET invalid_at={state} WHERE source_path=?", (f'{rng.randrange(12)}.md',))
                conn.commit()
        finally:
            conn.close()
            stop.set()

    def read():
        looked = 0
        while not stop.is_set() or not looked:
            with searcher.read_snapshot(frozen=True):
                kept, fresh = (Eligibility(searcher.conn, owner, selection, 0).mask(0)
                               for owner in (searcher._dense_cache_owner, None))
                assert (kept == fresh).all()
                looked += 1
        return looked

    with ThreadPoolExecutor(4) as pool:
        readers = [pool.submit(read) for _ in range(3)]
        pool.submit(write).result(60)
        assert all(reader.result(60) for reader in readers)
