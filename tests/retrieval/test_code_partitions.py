"""Sign codes follow every write: one partition per search scope, each under its own revision."""

import pytest

from daecore.retrieval import (
    allowed_passages,
    index_vectors,
    search_cache,
)
from daecore.retrieval.selection import ChunkSelection
from daecore.storage import native
from daecore.storage.index import errors, metadata, vector_encoding
from daecore.storage.index.search_atoms import (
    replace_chunk_vector,
    search_integrity_faults,
)
from tests.retrieval.test_unique_text_ranking import _put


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


def test_code_retirement_looks_a_text_up_across_scopes_without_a_partition_scan(native_text_searcher):
    conn = native_text_searcher.conn
    _put(native_text_searcher, 'a.md', 'indexed retirement')

    def plan(sql):
        return ' ; '.join(str(row[3]) for row in conn.execute('EXPLAIN QUERY PLAN ' + sql, ('x',)))

    assert 'USING INDEX search_scope_code_atom' in plan('DELETE FROM search_scope_codes WHERE atom_id=?')


def test_codes_without_an_accurate_vector_are_a_typed_index_fault(native_text_searcher):
    from daecore.storage.index.errors import SchemaMismatchError

    searcher = native_text_searcher
    _put(searcher, 'orphan.md', 'orphan vector code')
    searcher.conn.execute('DROP TRIGGER vector_revision_delete')
    searcher.conn.execute('DELETE FROM vec_chunks')
    searcher.conn.commit()
    with pytest.raises(SchemaMismatchError, match='without matching vectors'):
        searcher._dense_retrieve([1., 0., 0.], 1)
