from __future__ import annotations

import struct

import numpy as np
import pytest
from daecore_core import sqlcipher as dbapi

from daecore.storage.index import chunk_projection, connections, vector_encoding


def _chunk() -> dict:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses).
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = make_chunk(
        "bounded build storage",
        source="docs",
        source_path="docs/readme.md",
        section_path="Overview",
        type=None,
        title="Readme",
        workspace_id="ws-a",
    )
    return project_chunks([chunk], source_name="docs")[0]


def test_compact_vectors_keep_peak_sign_and_bound_rounding_error() -> None:
    vector = np.array([0.25, -0.5, 1.0], dtype=np.float32)

    packed = vector_encoding.pack_embedding(vector)
    assert len(packed) == 4 + len(vector)
    assert struct.unpack('<f', packed[:4]) == (1.0,)
    restored = vector_encoding.unpack_embedding(packed)
    assert restored.dtype == np.dtype('<f4')
    assert np.sign(restored).tolist() == np.sign(vector).tolist()
    assert restored == pytest.approx(vector, abs=1 / 127)
    assert vector_encoding.pack_embedding(vector.tolist()) == vector_encoding.pack_embedding(vector)


def test_pack_embedding_preserves_already_packed_bytes() -> None:
    packed = vector_encoding.pack_embedding([0.25, -0.5, 1.0])

    assert vector_encoding.pack_embedding(packed) == packed


def test_tiny_components_keep_the_discovery_bits_after_copying():
    from daecore.storage.index.vector_encoding import sign_codes

    vector = np.array([1., 0., 1.e-8, -1.e-8, -1.], dtype='<f4')
    packed = vector_encoding.pack_embedding(vector)
    restored = vector_encoding.unpack_embedding(vector_encoding.pack_embedding(packed))
    assert sign_codes(restored, len(vector)).tobytes() == sign_codes(vector, len(vector)).tobytes()


@pytest.mark.parametrize('vector', [[float('nan')], [float('inf')], [-float('inf')], [], [[1.]]])
def test_invalid_model_outputs_cannot_become_packed_vectors(vector):
    with pytest.raises(ValueError):
        vector_encoding.pack_embedding(vector)


def test_batch_decode_preserves_zero_and_non_finite_persisted_rows():
    corrupt = struct.pack('<f', float('nan')) + bytes(3)
    rows = vector_encoding.unpack_embeddings(iter([vector_encoding.pack_embedding([0., 0., 0.]), corrupt]), 3)
    assert rows.shape == (2, 3)
    assert rows[0].tolist() == [0., 0., 0.]
    assert not np.isfinite(rows[1]).any()


@pytest.mark.parametrize('invalid', [None, '[1, 2, 3]', b'', bytes(8), bytes(16)])
def test_vector_table_enforces_blob_shape_without_an_extension(invalid, tmp_path) -> None:
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    packed = vector_encoding.pack_embedding([0.25, -0.5, 1.0])
    reference = conn.payloads.stage(packed)
    conn.execute('INSERT INTO vec_chunks VALUES (1, ?)', (reference,))
    conn.commit()
    try:
        with pytest.raises(dbapi.IntegrityError):
            conn.execute('UPDATE vec_chunks SET embedding_ref=? WHERE rowid=1', (invalid,))
        conn.rollback()
        assert conn.execute('SELECT embedding_ref FROM vec_chunks WHERE rowid=1').fetchone()[0] == reference
    finally:
        conn.close()


def test_stage_chunk_and_vector_batch_preserve_existing_row_shape(tmp_path) -> None:
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    try:
        rowid = chunk_projection.stage_chunk(conn, chunk=_chunk(), now_epoch=100)
        conn.commit()

        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM lexical_documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 0

        packed = vector_encoding.pack_embedding([0.25, -0.5, 1.0])
        chunk_projection.insert_vector_batch(conn, [(rowid, packed)])

        vector_row = conn.execute(
            "SELECT embedding_ref FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()
        assert vector_row is not None
        assert conn.payloads.read([vector_row[0]]) == [packed]
    finally:
        conn.close()


def test_insert_chunk_uses_the_same_packed_vector_representation(tmp_path) -> None:
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    try:
        vector = [0.25, -0.5, 1.0]
        rowid = chunk_projection.insert_chunk(
            conn,
            chunk=_chunk(),
            embedding=vector,
            now_epoch=100,
        )

        stored = conn.execute(
            "SELECT embedding_ref FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        assert conn.payloads.read([stored]) == [vector_encoding.pack_embedding(vector)]
    finally:
        conn.close()


def test_single_vector_insert_accepts_already_packed_bytes(tmp_path) -> None:
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    try:
        rowid = chunk_projection.stage_chunk(conn, chunk=_chunk(), now_epoch=100)
        conn.commit()
        packed = vector_encoding.pack_embedding([0.25, -0.5, 1.0])

        chunk_projection.insert_vector_batch(conn, [(rowid, vector_encoding.pack_embedding(packed))])

        stored = conn.execute(
            "SELECT embedding_ref FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        assert conn.payloads.read([stored]) == [packed]
    finally:
        conn.close()
