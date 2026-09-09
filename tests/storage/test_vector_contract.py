"""Current vector storage is checked before projection or dense arithmetic."""
import pytest

from daecore import storage
from daecore.storage.chunk_projection import vector_schema_matches
from daecore.storage.search_atoms import init_vector_view


@pytest.mark.parametrize('readonly', [False, True])
def test_old_vector_storage_refuses_writes_but_keeps_upgrade_metadata_readable(tmp_path, readonly):
    path = tmp_path / 'index.db'
    key = b'x' * 32
    conn = storage.open_db(path, encryption_key=key)
    conn.execute('CREATE VIRTUAL TABLE vec_chunks USING fts5(embedding)')
    storage.set_meta(conn, 'schema_version', '21')
    conn.commit()
    conn.close()
    opener = storage.open_db_readonly if readonly else storage.open_db
    if readonly:
        from daecore.storage.search_atoms import chunk_vector_relation

        conn = opener(path, encryption_key=key)
        try:
            assert storage.get_meta(conn, 'schema_version') == '21'
            with pytest.raises(storage.SchemaMismatchError):
                chunk_vector_relation(conn)
        finally:
            conn.close()
    else:
        with pytest.raises(storage.SchemaMismatchError, match='re-embedded'):
            opener(path, encryption_key=key)


def test_missing_width_constraint_is_refused_by_both_read_guards(native_text_searcher):
    from tests._helpers.chunk_geometry import character_geometry, stamp_geometry_meta

    conn = native_text_searcher.conn
    stamp_geometry_meta(conn, character_geometry())
    conn.execute('DROP VIEW chunk_vectors')
    conn.execute('DROP TABLE vec_chunks')
    conn.execute('CREATE TABLE vec_chunks(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL)')
    init_vector_view(conn)
    assert not vector_schema_matches(conn, 3)
    with pytest.raises(storage.SchemaMismatchError, match='width constraint'):
        storage.verify_schema(conn, embed_dim=3)
    drift = storage.check_version_drift(conn, embed_dim=3)
    assert not drift.dense_usable and drift.bm25_usable
    assert 'width constraint' in drift.message


def test_ragged_vector_bytes_fail_with_a_typed_storage_error(native_text_searcher):
    from daecore.retrieval.dense import _load_block
    from tests.retrieval.test_unique_text_ranking import _put

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'valid width')
    _put(searcher, 'b.md', 'corrupt width')
    searcher.conn.execute('PRAGMA ignore_check_constraints=ON')
    searcher.conn.execute('UPDATE vec_chunks SET embedding=? WHERE rowid=(SELECT max(rowid) FROM vec_chunks)',
                          (b'bad',))
    with pytest.raises(storage.SchemaMismatchError, match='malformed vector'):
        _load_block(searcher.conn, 0)
