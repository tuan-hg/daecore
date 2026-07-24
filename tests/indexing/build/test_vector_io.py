from __future__ import annotations

import sqlite3
import struct

import numpy as np
import sqlite_vec

from daecore import storage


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


def test_pack_float32_matches_existing_sqlite_vec_encoding() -> None:
    vector = np.array([0.25, -0.5, 1.0], dtype=np.float32)

    assert storage.pack_float32(vector) == sqlite_vec.serialize_float32(
        vector.tolist()
    )
    assert storage.pack_float32(vector.tolist()) == storage.pack_float32(vector)


def test_pack_float32_preserves_already_packed_bytes() -> None:
    packed = struct.pack("<3f", 0.25, -0.5, 1.0)

    assert storage.pack_float32(packed) == packed


def test_stage_chunk_and_vector_batch_preserve_existing_row_shape() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    storage.init_schema(conn, embed_dim=3)
    try:
        rowid = storage.stage_chunk(conn, chunk=_chunk(), now_epoch=100)

        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 0

        packed = storage.pack_float32([0.25, -0.5, 1.0])
        storage.insert_vector_batch(conn, [(rowid, packed)])

        vector_row = conn.execute(
            "SELECT embedding FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()
        assert vector_row is not None
        assert bytes(vector_row[0]) == packed
    finally:
        conn.close()


def test_insert_chunk_uses_the_same_packed_vector_representation() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    storage.init_schema(conn, embed_dim=3)
    try:
        vector = [0.25, -0.5, 1.0]
        rowid = storage.insert_chunk(
            conn,
            chunk=_chunk(),
            embedding=vector,
            now_epoch=100,
        )

        stored = conn.execute(
            "SELECT embedding FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        assert bytes(stored) == storage.pack_float32(vector)
    finally:
        conn.close()


def test_single_vector_insert_accepts_already_packed_bytes() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    storage.init_schema(conn, embed_dim=3)
    try:
        rowid = storage.stage_chunk(conn, chunk=_chunk(), now_epoch=100)
        packed = storage.pack_float32([0.25, -0.5, 1.0])

        storage.insert_chunk_vector(conn, rowid, packed)

        stored = conn.execute(
            "SELECT embedding FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        assert bytes(stored) == packed
    finally:
        conn.close()
