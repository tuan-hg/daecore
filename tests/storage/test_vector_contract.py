"""Current vector storage is checked before projection or dense arithmetic."""
import pytest

from daecore.retrieval.searcher import embedding_compatibility_evidence
from daecore.storage.index import connections, errors, metadata, profiles, vector_encoding
from daecore.storage.index.chunk_projection import vector_schema_matches


@pytest.mark.parametrize('peak', [float('nan'), float('inf'), -float('inf'), -1.0])
def test_packed_vector_reuse_rejects_invalid_peaks(peak):
    import struct

    for wrap in (bytes, bytearray, memoryview):
        with pytest.raises(ValueError, match='invalid peak'):
            vector_encoding.pack_embedding(wrap(struct.pack('<f', peak) + bytes(3)))


def test_packed_vector_reuse_preserves_its_bytes():
    for values in ([1., -0.0001, 0.5], [0., 0., 0.]):
        packed = vector_encoding.pack_embedding(values)
        assert vector_encoding.pack_embedding(packed) == packed


def test_batch_decoder_checks_the_callers_width_even_within_one_code_padding_group():
    packed = vector_encoding.pack_embedding([1.] * 768)
    assert vector_encoding.unpack_embeddings([packed], 768).shape == (1, 768)
    with pytest.raises(ValueError, match='dimensions differ'):
        vector_encoding.unpack_embeddings([packed], 720)


def test_missing_code_retirement_index_is_refused(native_text_searcher):
    from daecore.storage.index.search_atoms import code_schema_matches

    conn = native_text_searcher.conn
    assert code_schema_matches(conn, 3)
    conn.execute('DROP INDEX search_scope_code_atom')
    assert not code_schema_matches(conn, 3)
    assert not profiles.check_version_drift(
        conn, embed_dim=3, compatibility=embedding_compatibility_evidence(),
    ).is_ok


@pytest.mark.parametrize('readonly', [False, True])
def test_old_vector_storage_refuses_writes_but_keeps_upgrade_metadata_readable(tmp_path, readonly):
    path = tmp_path / 'index.db'
    key = b'x' * 32
    conn = connections.open_db(path, encryption_key=key)
    conn.execute('CREATE VIRTUAL TABLE vec_chunks USING fts5(embedding)')
    metadata.set_meta(conn, 'schema_version', '21')
    conn.commit()
    conn.close()
    opener = connections.open_db_readonly if readonly else connections.open_db
    if readonly:
        from daecore.storage.index.search_atoms import chunk_vector_relation

        conn = opener(path, encryption_key=key)
        try:
            assert metadata.get_meta(conn, 'schema_version') == '21'
            with pytest.raises(errors.SchemaMismatchError):
                chunk_vector_relation(conn)
        finally:
            conn.close()
    else:
        with pytest.raises(errors.SchemaMismatchError, match='re-embedded'):
            opener(path, encryption_key=key)


def test_missing_width_constraint_is_refused_by_both_read_guards(native_text_searcher):
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta

    conn = native_text_searcher.conn
    stamp_build_contract_meta(conn, character_geometry())
    dependents = conn.execute("SELECT sql FROM sqlite_master WHERE name='chunk_vectors' "
                              "OR type='trigger' AND tbl_name='vec_chunks' ORDER BY type DESC").fetchall()
    conn.execute('DROP VIEW chunk_vectors')
    conn.execute('DROP TABLE vec_chunks')
    conn.execute('CREATE TABLE vec_chunks(rowid INTEGER PRIMARY KEY, embedding_ref BLOB NOT NULL)')
    for (statement,) in dependents:
        conn.execute(statement)
    from daecore.storage.index.payloads import initialize_retention

    initialize_retention(conn)
    assert not vector_schema_matches(conn, 3)
    with pytest.raises(errors.SchemaMismatchError, match='width constraint'):
        profiles.verify_schema(conn, embed_dim=3)
    drift = profiles.check_version_drift(
        conn, embed_dim=3, compatibility=embedding_compatibility_evidence(),
    )
    assert not drift.is_ok
    assert 'width constraint' in drift.message


def test_ragged_vector_bytes_fail_with_a_typed_storage_error(native_text_searcher):
    from daecore.retrieval.dense import retrieve
    from daecore.retrieval.selection import ChunkSelection
    from tests.retrieval.test_unique_text_ranking import _put

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'valid width')
    _put(searcher, 'b.md', 'corrupt width')
    # A raw reference replacement bypasses vector validation. Preserve its
    # discovery code to exercise the accurate reader's geometry guard.
    searcher.conn.execute('UPDATE vec_chunks SET embedding_ref=? WHERE rowid=(SELECT max(rowid) FROM vec_chunks)',
                          (searcher.conn.payloads.stage(b'bad'),))
    searcher.conn.execute('INSERT OR REPLACE INTO vec_codes(rowid, code) VALUES ((SELECT max(rowid) FROM vec_chunks), ?)',
                          (bytes(8),))
    with pytest.raises(errors.SchemaMismatchError, match='malformed vector'):
        retrieve(searcher.conn, None, [[1., 0., 0.]], 2, ChunkSelection.corpus())
